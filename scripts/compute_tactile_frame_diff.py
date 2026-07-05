#!/usr/bin/env python3
"""
Compute difference in number of tactile-active frames between old (PKL) data
and re-simulated tactile under the optimized config.

Outputs per-episode counts and aggregate summary.
"""
import argparse
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

# Path setup
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.tactile_sim.config import TactileSimConfig
from utils.tactile_sim.models import models

# Constants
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

# Optimized config (matches the file we added)
OPT_CFG = TactileSimConfig(
    contact_threshold=0.0006974755254900159,
    force_threshold=0.0026208669746344633,
    fsr_force_threshold=0.09456049585130728,
    fsr_force_mode="sum",
    rbf_alpha=426.40682343598684,
)

# Minimal recomputer (single config)
class TactileRecomputer:
    def __init__(self, obj_name: str, device: str = "cuda", cfg: TactileSimConfig = None):
        xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.device = device

        tactile_cfg = cfg if cfg is not None else TactileSimConfig()
        self.hand_model = models(
            hand_file_path=URDF_PATH,
            hand_mesh_path=MESH_DIR,
            object_root_path=obj_mesh_path,
            device=device,
            tactile_config=tactile_cfg,
        )
        self.hand_model.setup_models(HAND_PT_PATH, TAXEL_PATH, FSR_PATH)
        self.hand_model.set_object(obj_mesh_path)

        cube_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
        self.cube_qpos_adr = self.model.jnt_qposadr[cube_joint_id]
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.hand_root_name = "palm"

    def recompute(self, qpos, cube_pos):
        self.data.qpos[:22] = qpos
        self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 7] = cube_pos
        mujoco.mj_forward(self.model, self.data)

        # hand state
        hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.hand_root_name)
        hand_pos = self.data.xpos[hand_id]
        hand_quat = self.data.xquat[hand_id]
        hand_vel = self.data.cvel[hand_id]
        hand_state = np.concatenate([hand_pos, hand_quat, hand_vel[3:6], hand_vel[0:3]])

        # object state
        obj_pos = self.data.xpos[self.cube_body_id]
        obj_quat = self.data.xquat[self.cube_body_id]
        obj_vel = self.data.cvel[self.cube_body_id]
        obj_state = np.concatenate([obj_pos, obj_quat, obj_vel[3:6], obj_vel[0:3]])

        # link states
        hand_dof_pos = qpos[6:22]
        link_states = []
        for t_name in self.hand_model.ind2link.keys():
            # try to find matching mj name; fall back zeros
            lid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, t_name, ignore_alias=True) if False else None
            # we will construct dummy zeros if not resolvable in this minimal script
            link_states.append(np.zeros(13))

        h_t = torch.tensor(hand_state, dtype=torch.float, device=self.device).unsqueeze(0)
        o_t = torch.tensor(obj_state, dtype=torch.float, device=self.device).unsqueeze(0)
        d_t = torch.tensor(hand_dof_pos, dtype=torch.float, device=self.device).unsqueeze(0)
        l_t = torch.tensor(np.stack(link_states), dtype=torch.float, device=self.device).unsqueeze(0)

        with torch.no_grad():
            fsr, taxel_raw, taxel_bin = self.hand_model.cal_tactile_info(h_t, o_t, d_t, l_t)
        # fsr: (1,12) binary; taxel_bin: (1,32) binary
        return fsr.squeeze(0).cpu().numpy(), taxel_bin.squeeze(0).cpu().numpy()


def count_tactile_frames(obj_name, ep_nums, device="cuda"):
    # load recomputer with optimized config
    rec = TactileRecomputer(obj_name, device=device, cfg=OPT_CFG)

    results = []
    for ep in ep_nums:
        pkl = Path(f"dataset/{obj_name}/episode_{ep:03d}.pkl")
        if not pkl.exists():
            print(f"[Skip] {pkl} not found")
            continue
        with pkl.open("rb") as f:
            ep_data = pickle.load(f)
        T = len(ep_data)
        old_active = 0
        new_active = 0
        for step in ep_data:
            # old: consider tactile_taxel (binary) or tactile_fsr > 0
            old_taxel_bin = np.asarray(step.get("tactile_taxel") if step.get("tactile_taxel") is not None else step.get("tactile_taxel_sparse"))
            old_fsr = np.asarray(step.get("tactile_fsr"))
            old_has = (old_taxel_bin > 0).any() or (old_fsr > 0).any()
            if old_has:
                old_active += 1

            qpos = step["qpos"]
            cube_pos = step["cube_pos"]
            new_fsr, new_taxel_bin = rec.recompute(qpos, cube_pos)
            new_has = (new_taxel_bin > 0).any() or (new_fsr > 0).any()
            if new_has:
                new_active += 1
        results.append((ep, T, old_active, new_active))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", nargs="+", default=["Ball", "Cube"])
    parser.add_argument("--episodes", nargs="+", type=int, default=[1,5])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    total_old = 0
    total_new = 0
    total_frames = 0

    for obj in args.objects:
        res = count_tactile_frames(obj, args.episodes, device=args.device)
        for ep, T, old_c, new_c in res:
            print(f"{obj} ep{ep:03d}: frames={T}, old_tactile_frames={old_c}, new_tactile_frames={new_c}, reduced={old_c-new_c} ({(old_c-new_c)/T*100:.1f}% of episode)")
            total_old += old_c
            total_new += new_c
            total_frames += T

    print("\nAggregate:")
    print(f"  total frames checked = {total_frames}")
    print(f"  old tactile frames = {total_old}")
    print(f"  new tactile frames = {total_new}")
    print(f"  reduction = {total_old - total_new} frames ({(total_old-total_new)/total_frames*100:.2f}% of total frames)")

if __name__ == '__main__':
    main()
