#!/usr/bin/env python3
"""
Analyze per-finger tactile activation with optimized config vs old data.
Runs the same pipeline as the visualization script and prints grouped stats.
"""
import argparse
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.tactile_sim.config import TactileSimConfig
from utils.tactile_sim.models import models

URDF_PATH = "urdf/leap_hand_right_tactile.urdf"
MESH_DIR = "urdf/"
HAND_PT_PATH = "_src/pts/leappts-4000.txt"
TAXEL_PATH = "_src/pts/leaptaxel-4000.txt"
FSR_PATH = "_src/pts/leapfsr-4000.txt"

OBJECT_CONFIGS = {
    "Ball": ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ball.xml",
             "_src/manipulation/xarm_leap_hand/xmls/meshes/ball.obj"),
    "Cube": ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml",
             "_src/manipulation/xarm_leap_hand/xmls/meshes/0.07cube.obj"),
}

LINK_MAP = {
    "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
    "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
    "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
    "thumb_fingertip": "th_ds", "thumb_dip": "th_px", "thumb_pip": "th_bs",
    "thumb_temp_base": "th_mp", "palm_lower": "palm",
}

FINGER_RANGES = [
    ("Index", 0, 8),
    ("Middle", 8, 16),
    ("Ring", 16, 24),
    ("Thumb", 24, 32),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", nargs="+", default=["Ball", "Cube"])
    parser.add_argument("--episodes", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--tactile-config", type=str,
                        default="utils/tactile_sim/tactile_sim_config/tactile_sim_optimized.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Load config
    cfg = TactileSimConfig.load(args.tactile_config) if Path(args.tactile_config).exists() else TactileSimConfig()
    print(f"Config: {args.tactile_config}")
    print(f"  contact_threshold={cfg.contact_threshold:.6f}")
    print(f"  force_threshold={cfg.force_threshold:.6f}")
    print(f"  rbf_alpha={cfg.rbf_alpha:.2f}")
    print()

    for obj_name in args.objects:
        xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]

        # Init MuJoCo + tactile model once per object
        print(f"Initializing {obj_name} ...")
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)

        hand_model = models(
            hand_file_path=URDF_PATH, hand_mesh_path=MESH_DIR,
            object_root_path=obj_mesh_path, device=args.device,
            tactile_config=cfg,
        )
        hand_model.setup_models(HAND_PT_PATH, TAXEL_PATH, FSR_PATH)
        hand_model.set_object(obj_mesh_path)

        cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
        cube_qpos_adr = model.jnt_qposadr[cube_joint_id]
        hand_root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")

        for ep in args.episodes:
            pkl_path = Path(f"dataset/{obj_name}/episode_{ep:03d}.pkl")
            if not pkl_path.exists():
                continue
            with open(pkl_path, "rb") as f:
                ep_data = pickle.load(f)
            T = len(ep_data)

            # Old data from pkl (use binary thresholded version, same as earlier analysis)
            old_tactile = np.array([s.get("tactile_taxel",
                                           s.get("tactile_taxel_continuous", np.zeros(32)))
                                    for s in ep_data])
            old_fsr = np.array([s.get("tactile_fsr", np.zeros(12)) for s in ep_data])

            # New data: re-simulate
            new_tactile_list = []
            new_fsr_list = []
            for step_data in ep_data:
                qpos = step_data["qpos"]
                cube_pos = step_data["cube_pos"]
                data.qpos[:22] = qpos
                data.qpos[cube_qpos_adr:cube_qpos_adr + 7] = cube_pos
                mujoco.mj_forward(model, data)

                h_pos = data.xpos[hand_root_id]
                h_quat = data.xquat[hand_root_id]
                h_vel = data.cvel[hand_root_id]
                hand_state = np.concatenate([h_pos, h_quat, h_vel[3:6], h_vel[0:3]])
                o_pos = data.xpos[cube_body_id]
                o_quat = data.xquat[cube_body_id]
                o_vel = data.cvel[cube_body_id]
                obj_state = np.concatenate([o_pos, o_quat, o_vel[3:6], o_vel[0:3]])

                hand_dof_pos = qpos[6:22]
                link_states = []
                for t_name in hand_model.ind2link.keys():
                    mj_name = LINK_MAP.get(t_name)
                    if mj_name:
                        lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
                        l_pos = data.xpos[lid]
                        l_quat = data.xquat[lid]
                        l_vel = data.cvel[lid]
                        link_states.append(np.concatenate([l_pos, l_quat, l_vel[3:6], l_vel[0:3]]))
                    else:
                        link_states.append(np.zeros(13))

                h_t = torch.tensor(hand_state, dtype=torch.float, device=args.device).unsqueeze(0)
                o_t = torch.tensor(obj_state, dtype=torch.float, device=args.device).unsqueeze(0)
                d_t = torch.tensor(hand_dof_pos, dtype=torch.float, device=args.device).unsqueeze(0)
                l_t = torch.tensor(np.stack(link_states), dtype=torch.float, device=args.device).unsqueeze(0)
                with torch.no_grad():
                    new_fsr, new_taxel_cont, new_taxel_sparse = hand_model.cal_tactile_info(h_t, o_t, d_t, l_t)
                # Use SPARSE (binary thresholded) output for fair comparison
                new_tactile_list.append(new_taxel_sparse.squeeze(0).cpu().numpy())
                new_fsr_list.append(new_fsr.squeeze(0).cpu().numpy())

            new_tactile = np.array(new_tactile_list)  # (T, 32)

            # ── Per-channel activation COUNT (each channel > 0 = 1 count) ──
            old_ch_counts = (old_tactile > 0).sum(axis=0)  # (32,)
            new_ch_counts = (new_tactile > 0).sum(axis=0)  # (32,)

            print(f"\n{'='*60}")
            print(f"  {obj_name} ep{ep:03d}  (T={T})")
            print(f"{'='*60}")
            print(f"{'Finger':<8} {'Ch':<5} {'Old cnt':<10} {'New cnt':<10} {'Old%':<8} {'New%':<8}")
            print("-" * 60)
            for fname, lo, hi in FINGER_RANGES:
                for ci in range(lo, hi):
                    oc = old_ch_counts[ci]
                    nc = new_ch_counts[ci]
                    op = oc / T * 100
                    np_ = nc / T * 100
                    print(f"{fname:<8} {ci:<5} {oc:<10} {nc:<10} {op:<8.1f} {np_:<8.1f}")
                # Finger total
                old_finger_total = old_ch_counts[lo:hi].sum()
                new_finger_total = new_ch_counts[lo:hi].sum()
                print(f"{'':>8} {'sum':<5} {old_finger_total:<10} {new_finger_total:<10}")
                print()

            # Overall
            old_total = old_ch_counts.sum()
            new_total = new_ch_counts.sum()
            print("-" * 60)
            print(f"{'TOTAL':<8} {'0-31':<5} {old_total:<10} {new_total:<10}")


if __name__ == '__main__':
    main()
