#!/usr/bin/env python3
"""
Single-point policy evaluation: one checkpoint × one object × one position.

Records trajectory (.npz) and optionally renders a video (.mp4).

Usage:
  cd /home/user/Code/FullTacSys
  python -u xiyan_tac_sim/eval_policy.py \
    --ckpt ckpt/pretrain_dp_v2/checkpoints/040000 \
    --object cube \
    --offset-x 0.0 --offset-y 0.0 \
    --out-dir results/eval_policy \
    --steps 300
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
from dm_control import mujoco as dm_mujoco

# --- Path setup ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = str(SCRIPT_DIR.parent)
WORKSPACE_ROOT = str(SCRIPT_DIR.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

LEROBOT_SRC = os.path.join(PROJECT_ROOT, "lerobot", "src")
if LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from utils.tactile_sim.models import models

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from fksolver import LeapHandFKSolver, LINK_MAP

from lerobot.policies.pretrain_diffusion.modeling_pretrain_diffusion import PretrainDiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig


# =========================================================================
# Object configurations
# =========================================================================
OBJECT_CONFIGS = {
    "cube": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/0.07cube.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "ball": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ball.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/ball.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "egg": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_egg.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/egg.obj",
        "default_obj_pos": [0.5, 0.0, 0.067],
    },
    "H": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_H.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/H.stl",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
}

# =========================================================================
# Constants
# =========================================================================
ACT_LIMITS = np.array([
    [-6.28319, 6.28319], [-2.059, 2.0944], [-3.927, 0.19198],
    [-6.28319, 6.28319], [-1.69297, 3.14159], [-6.28319, 6.28319],
    [-0.314, 2.23], [-1.047, 1.047], [-0.506, 1.885], [-0.366, 2.042],
    [-0.314, 2.23], [-1.047, 1.047], [-0.506, 1.885], [-0.366, 2.042],
    [-0.314, 2.23], [-1.047, 1.047], [-0.506, 1.885], [-0.366, 2.042],
    [-0.349, 2.094], [-0.349, 2.094], [-0.47, 2.443], [-1.34, 1.88],
])
LOWERS = ACT_LIMITS[:, 0]
UPPERS = ACT_LIMITS[:, 1]
ACTION_SCALE = np.array([0.05] * 6 + [0.1] * 16)
EMA_ALPHA = 0.5
N_SUBSTEPS = 5


# =========================================================================
# Helpers
# =========================================================================
def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_fk_sensor_configs(hand_pt_path, taxel_path, fsr_path):
    with open(hand_pt_path, "r") as f:
        hand_pts = json.loads(f.read())
    with open(taxel_path, "r") as f:
        taxel_ranges = json.loads(f.read())
    with open(fsr_path, "r") as f:
        fsr_clusters = json.loads(f.read())

    configs = []
    TAXEL_ORDER = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
    for link in TAXEL_ORDER:
        if link not in taxel_ranges:
            continue
        start_idx, end_idx = int(taxel_ranges[link][0]), int(taxel_ranges[link][1])
        link_surface_pts = np.array(hand_pts[link])
        for i in range(start_idx, end_idx):
            pt_data = link_surface_pts[i]
            local_pos = pt_data[0:3]
            local_normal = pt_data[3:6] if len(pt_data) >= 6 else local_pos / (np.linalg.norm(local_pos) + 1e-6)
            configs.append({"body_name": LINK_MAP.get(link, link), "local_pos": local_pos,
                            "local_normal": local_normal, "type": "taxel"})

    FSR_ORDER = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3",
                 "thumb_fingertip", "thumb_dip", "palm_lower"]
    for link in FSR_ORDER:
        if link not in fsr_clusters:
            continue
        for cluster_indices in fsr_clusters[link]:
            mean_pt_data = np.mean(np.array(hand_pts[link])[cluster_indices], axis=0)
            local_pos = mean_pt_data[0:3]
            local_normal = mean_pt_data[3:6] if len(mean_pt_data) >= 6 else local_pos / (np.linalg.norm(local_pos) + 1e-6)
            local_normal = local_normal / (np.linalg.norm(local_normal) + 1e-6)
            configs.append({"body_name": LINK_MAP.get(link, link), "local_pos": local_pos,
                            "local_normal": local_normal, "type": "fsr"})
    return configs


def load_policy(policy_path, device):
    cfg_path = Path(policy_path) / "config.json"
    if not cfg_path.exists():
        cfg_path = Path(policy_path) / "pretrained_model" / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Cannot find config.json in {policy_path}")

    pt_config = PreTrainedConfig.from_pretrained(cfg_path.parent)
    encoder_rel = pt_config.pretrained_encoder_ckpt_path
    encoder_abs = Path(PROJECT_ROOT) / "lerobot" / encoder_rel
    if encoder_abs.exists():
        pt_config.pretrained_encoder_ckpt_path = str(encoder_abs)
    else:
        pt_config.resolve_pretrained_encoder_ckpt_path = lambda: None

    policy = PretrainDiffusionPolicy.from_pretrained(cfg_path.parent, config=pt_config)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, cfg_path.parent)
    return policy, preprocessor, postprocessor


def _has_camera(model, cam_name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) >= 0


def find_cube_qpos_addr(model, body_name="cube"):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body '{body_name}' not found")
    jnt_start = model.body_jntadr[body_id]
    if jnt_start < 0:
        raise ValueError(f"Body '{body_name}' has no joints")
    qpos_addr = model.jnt_qposadr[jnt_start]
    return qpos_addr, body_id


# =========================================================================
# Tactile simulation
# =========================================================================
class TactileOnlineSim:
    def __init__(self, model, data, hand_urdf, hand_mesh_dir, obj_mesh_path,
                 pts_dir="_src/pts", device="cuda"):
        self.model = model
        self.data = data
        self.device = device
        self.hand_model = models(
            hand_file_path=hand_urdf,
            hand_mesh_path=hand_mesh_dir,
            object_root_path=obj_mesh_path,
            device=device,
        )
        base_pts_dir = Path(pts_dir)
        if not base_pts_dir.exists():
            raise FileNotFoundError(f"Tactile pts directory not found: {base_pts_dir}")
        self.hand_model.setup_models(
            str(base_pts_dir / "leappts-4000.txt"),
            str(base_pts_dir / "leaptaxel-4000.txt"),
            str(base_pts_dir / "leapfsr-4000.txt"),
        )
        self.hand_model.set_object(obj_mesh_path)
        self.HAND_ROOT_NAME = "palm"
        self.OBJECT_BODY_NAME = "cube"
        self.hand_dof_indices = range(6, 6 + 16)
        self.LINK_MAP = {
            "palm_lower": "palm", "fingertip": "if_ds", "dip": "if_md",
            "pip": "if_px", "mcp_joint": "if_bs",
            "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px",
            "mcp_joint_2": "mf_bs",
            "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px",
            "mcp_joint_3": "rf_bs",
            "thumb_temp_base": "th_mp", "thumb_pip": "th_bs",
            "thumb_dip": "th_px", "thumb_fingertip": "th_ds",
        }

    def get_tactile_observation(self):
        hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.HAND_ROOT_NAME)
        obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.OBJECT_BODY_NAME)
        h_pos = self.data.xpos[hand_id]
        h_rot = self.data.xquat[hand_id]
        h_vel = self.data.cvel[hand_id]
        h_s = np.concatenate([h_pos, h_rot, h_vel[3:6], h_vel[0:3]])
        o_pos = self.data.xpos[obj_id]
        o_rot = self.data.xquat[obj_id]
        o_vel = self.data.cvel[obj_id]
        o_s = np.concatenate([o_pos, o_rot, o_vel[3:6], o_vel[0:3]])
        d_p = self.data.qpos[self.hand_dof_indices]
        link_states = []
        for t_name in self.hand_model.ind2link.keys():
            mj_name = self.LINK_MAP.get(t_name)
            if not mj_name:
                continue
            lid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
            l_pos = self.data.xpos[lid]
            l_rot = self.data.xquat[lid]
            l_vel = self.data.cvel[lid]
            link_states.append(np.concatenate([l_pos, l_rot, l_vel[3:6], l_vel[0:3]]))
        t_h_s = torch.tensor(h_s, dtype=torch.float, device=self.device).unsqueeze(0)
        t_o_s = torch.tensor(o_s, dtype=torch.float, device=self.device).unsqueeze(0)
        t_d_p = torch.tensor(d_p, dtype=torch.float, device=self.device).unsqueeze(0)
        t_l_s = torch.tensor(np.stack(link_states), dtype=torch.float, device=self.device).unsqueeze(0)
        fsr, taxel = self.hand_model.cal_tactile_info(t_h_s, t_o_s, t_d_p, t_l_s)
        t_tac = taxel.squeeze(0)
        t_fsr = fsr.squeeze(0)
        tac_structured = torch.cat([t_tac[0:8], t_tac[8:16], t_tac[16:24], t_tac[24:32]])
        fsr_structured = torch.cat([t_fsr[0:2], t_fsr[2:4], t_fsr[4:6], t_fsr[6:8]])
        palm_structured = t_fsr[8:12]
        return tac_structured, fsr_structured, palm_structured, t_tac, t_fsr


# =========================================================================
# Trial runner
# =========================================================================
def run_trial(
    model, data, physics, tac_sim, fk_solver,
    policy, preprocessor, postprocessor,
    device, steps, cube_qpos_addr, obj_body_id,
    video_path=None, fps=30,
    viewer=None, tac_vis=None,
    print_tac_interval=0,
):
    """Run one trial. Saves NPZ records and optionally records video.

    Returns (records_dict, z_displacement).
    """
    if hasattr(tac_sim.hand_model, "init"):
        tac_sim.hand_model.init = False

    current_motor_target = data.ctrl[:22].copy()

    writer = None
    dual_cam = False
    if video_path is not None:
        dual_cam = _has_camera(model, "left_cam") and _has_camera(model, "right_cam")
        if dual_cam:
            frame_w, frame_h = 1280, 480
        else:
            frame_w, frame_h = 640, 480
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (frame_w, frame_h),
        )

    records = {
        "qpos": [], "qvel": [], "tactile_44": [],
        "sparse_pc": [], "cube_pose": [],
    }

    with torch.inference_mode():
        for step in range(steps):
            tac_struct, fsr_struct, palm_struct, raw_taxel, raw_fsr = tac_sim.get_tactile_observation()

            qpos_np = data.qpos[:22].copy()
            force_np = torch.cat([raw_taxel, raw_fsr]).cpu().numpy()
            sparse_pc_np = fk_solver.compute_tactile_4d(qpos_np, force_np).squeeze(0).numpy()
            sparse_pc_gpu = torch.from_numpy(sparse_pc_np).float().to(device)

            records["qpos"].append(data.qpos[:22].copy())
            records["qvel"].append(data.qvel[:22].copy())
            records["tactile_44"].append(torch.cat([raw_taxel, raw_fsr]).cpu().numpy().copy())
            records["sparse_pc"].append(sparse_pc_np.copy())
            records["cube_pose"].append(data.qpos[cube_qpos_addr:cube_qpos_addr + 7].copy())
            # print(f" step {step+1}/{steps} tactile: {tac_struct.cpu().numpy()}")
            obs = {
                "observation.state": torch.from_numpy(data.qpos[:22]).float().to(device).unsqueeze(0),
                "observation.state_velocity": torch.from_numpy(data.qvel[:22]).float().to(device).unsqueeze(0),
                "observation.tactile": tac_struct.unsqueeze(0),
                "observation.fsr": torch.cat([fsr_struct, palm_struct]).unsqueeze(0),
                "observation.sparse_pc": sparse_pc_gpu.unsqueeze(0),
            }
            action = policy.select_action(preprocessor(obs))
            action = postprocessor(action)
            action_np = action.squeeze(0).cpu().numpy()

            raw_target = np.clip(current_motor_target + action_np * ACTION_SCALE, LOWERS, UPPERS)
            current_motor_target = EMA_ALPHA * raw_target + (1 - EMA_ALPHA) * current_motor_target
            data.ctrl[:22] = current_motor_target

            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(model, data)

            # --- Real-time MuJoCo viewer ---
            if viewer is not None and viewer.is_running():
                viewer.sync()

            # --- Real-time tactile visualization ---
            if tac_vis is not None:
                tac_grid = tac_struct.cpu().numpy().reshape(4, 8) * 200.0  # (4,8) 0→0 / 1→200
                fsr_all = torch.cat([fsr_struct, palm_struct]).cpu().numpy() * 200.0  # (12,)
                tac_vis.update_hand_layout(tac_grid, fsr_all)

            if writer is not None:
                physics.data.qpos[:] = data.qpos[:]
                physics.data.qvel[:] = data.qvel[:]
                physics.forward()
                try:
                    if dual_cam:
                        img_l = physics.render(height=480, width=640, camera_id="left_cam")
                        img_r = physics.render(height=480, width=640, camera_id="right_cam")
                        frame = np.hstack([
                            cv2.cvtColor(img_l, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(img_r, cv2.COLOR_RGB2BGR),
                        ])
                    else:
                        img = physics.render(height=480, width=640, camera_id="side")
                        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    writer.write(frame)
                except Exception:
                    pass

            if (step + 1) % 50 == 0 or step == steps - 1:
                z_now = data.qpos[cube_qpos_addr + 2]
                print(f"  step {step+1:4d}/{steps}  obj_z={z_now:.4f}m", flush=True)

            if print_tac_interval > 0 and (step % print_tac_interval == 0):
                tac_np  = raw_taxel.cpu().numpy()   # (32,) 0/1 taxels
                fsr_np  = raw_fsr.cpu().numpy()     # (12,) 0/1 FSRs
                n_tac   = int(tac_np.sum())
                n_fsr   = int(fsr_np.sum())
                print(
                    f"  [TAC] step={step:4d} "
                    f"taxel_sum={n_tac:2d}/32  fsr_sum={n_fsr:2d}/12\n"
                    f"         taxel: {tac_np.astype(int)}\n"
                    f"         fsr  : {fsr_np.astype(int)}",
                    flush=True,
                )

    if writer is not None:
        writer.release()

    for k in records:
        records[k] = np.array(records[k])

    cube_z_init = records["cube_pose"][0, 2]
    cube_z_final = records["cube_pose"][-1, 2]
    z_disp = float(cube_z_final - cube_z_init)
    return records, z_disp


# =========================================================================
# Main
# =========================================================================
def get_args():
    p = argparse.ArgumentParser(
        description="Single-point policy evaluation: one checkpoint × one object × one position")
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to checkpoint directory (containing pretrained_model/ or config.json)")
    p.add_argument("--object", type=str, default="cube",
                   choices=list(OBJECT_CONFIGS.keys()),
                   help="Object type to evaluate")
    p.add_argument("--offset-x", type=float, default=0.0,
                   help="Object x-axis offset from default position (meters)")
    p.add_argument("--offset-y", type=float, default=0.0,
                   help="Object y-axis offset from default position (meters)")
    p.add_argument("--out-dir", type=str, default="results/eval_policy",
                   help="Output directory for .npz and .mp4")
    p.add_argument("--urdf", type=str, default="urdf/leap_hand_right_tactile.urdf")
    p.add_argument("--mesh-dir", type=str, default="urdf/")
    p.add_argument("--pts-dir", type=str, default="_src/pts")
    p.add_argument("--steps", type=int, default=300,
                   help="Simulation steps")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-video", action="store_true",
                   help="Skip video rendering")
    p.add_argument("--print-tac", type=int, default=0, metavar="N",
                   help="Print raw taxel/FSR values every N steps (0=disabled)")
    p.add_argument("--vis", action="store_true",
                   help="Enable real-time visualization (MuJoCo viewer + tactile GridVisualizer)")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = get_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    _set_seed(args.seed)

    obj_name = args.object
    obj_cfg = OBJECT_CONFIGS[obj_name]
    xml_path = obj_cfg["xml"]
    obj_mesh_path = obj_cfg["obj_mesh"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve checkpoint path: support both bare dir and dir/pretrained_model
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[Eval] Object:     {obj_name}")
    print(f"[Eval] Checkpoint: {ckpt_path}")
    print(f"[Eval] Offset:     x={args.offset_x*100:+.1f}cm  y={args.offset_y*100:+.1f}cm")
    print(f"[Eval] Steps:      {args.steps}")
    print(f"[Eval] Output:     {out_dir}")

    # Load MuJoCo model and dm_control physics
    print(f"\n[Load] MuJoCo scene: {xml_path}")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    physics = dm_mujoco.Physics.from_xml_path(xml_path)

    # Load tactile sim
    print(f"[Load] Tactile sim with mesh: {obj_mesh_path}")
    pts_dir = Path(args.pts_dir)
    tac_sim = TactileOnlineSim(
        model, data, args.urdf, args.mesh_dir, obj_mesh_path,
        pts_dir=args.pts_dir, device=args.device,
    )

    # Load FK solver and sensor configs
    sensor_configs = load_fk_sensor_configs(
        str(pts_dir / "leappts-4000.txt"),
        str(pts_dir / "leaptaxel-4000.txt"),
        str(pts_dir / "leapfsr-4000.txt"),
    )
    fk_solver = LeapHandFKSolver(xml_path, sensor_configs)
    print(f"[FK]   {fk_solver.num_sensors} sensors")

    # Load policy
    print(f"[Load] Policy from: {ckpt_path}")
    policy, preprocessor, postprocessor = load_policy(str(ckpt_path), args.device)

    # Find object qpos address
    cube_qpos_addr, obj_body_id = find_cube_qpos_addr(model)

    # Reset to keyframe and determine base object position
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    kf_x = data.qpos[cube_qpos_addr]
    kf_y = data.qpos[cube_qpos_addr + 1]
    kf_z = data.qpos[cube_qpos_addr + 2]
    if abs(kf_x) < 0.01 and abs(kf_y) < 0.01 and kf_z < 0.01:
        base_x, base_y, base_z = obj_cfg["default_obj_pos"]
        print(f"[Warn] Keyframe obj pos ({kf_x:.3f},{kf_y:.3f},{kf_z:.3f}) invalid, "
              f"using default ({base_x},{base_y},{base_z})")
        reset_quat = True
    else:
        base_x, base_y, base_z = kf_x, kf_y, kf_z
        reset_quat = False

    # Set object position with offset
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[cube_qpos_addr]     = base_x + args.offset_x
    data.qpos[cube_qpos_addr + 1] = base_y + args.offset_y
    data.qpos[cube_qpos_addr + 2] = base_z
    if reset_quat:
        data.qpos[cube_qpos_addr + 3] = 1.0  # w
        data.qpos[cube_qpos_addr + 4] = 0.0
        data.qpos[cube_qpos_addr + 5] = 0.0
        data.qpos[cube_qpos_addr + 6] = 0.0
    mujoco.mj_forward(model, data)

    cube_init = data.qpos[cube_qpos_addr:cube_qpos_addr + 7].copy()
    print(f"[Init] Object pos: ({cube_init[0]:.4f}, {cube_init[1]:.4f}, {cube_init[2]:.4f})")

    # Output paths
    tag = f"{obj_name}_{ckpt_path.name}_ox{args.offset_x*100:+.1f}_oy{args.offset_y*100:+.1f}"
    tag = tag.replace(" ", "").replace("+", "p").replace("-", "m").replace(".", "d")
    npz_path = out_dir / f"{tag}.npz"
    video_path = None if args.no_video else out_dir / f"{tag}.mp4"

    # --- Optional real-time visualization ---
    viewer = None
    tac_vis = None
    if args.vis:
        import mujoco.viewer as _mjviewer
        from MultiTacLeap.utils.real_robot_utils.sensor_utils.GridVis import GridVisualizer
        viewer = _mjviewer.launch_passive(model, data)
        tac_vis = GridVisualizer()
        print("[Vis]  MuJoCo passive viewer launched")
        print("[Vis]  Tactile GridVisualizer ready")

    # Run
    policy.reset()
    print(f"\n[Run]  Starting evaluation ...")
    t0 = time.time()

    try:
        records, z_disp = run_trial(
            model, data, physics, tac_sim, fk_solver,
            policy, preprocessor, postprocessor,
            args.device, args.steps, cube_qpos_addr, obj_body_id,
            video_path=video_path, fps=args.fps,
            viewer=viewer, tac_vis=tac_vis,
            print_tac_interval=args.print_tac,
        )
    finally:
        if viewer is not None:
            viewer.close()

    elapsed = time.time() - t0
    cube_final = data.qpos[cube_qpos_addr:cube_qpos_addr + 7].copy()

    # Save NPZ
    np.savez_compressed(
        str(npz_path),
        qpos=records["qpos"],
        qvel=records["qvel"],
        tactile_44=records["tactile_44"],
        sparse_pc=records["sparse_pc"],
        cube_pose=records["cube_pose"],
        cube_init=cube_init,
        cube_final=cube_final,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
    )

    # Save summary JSON
    summary = {
        "object": obj_name,
        "checkpoint": str(ckpt_path),
        "offset_x_m": args.offset_x,
        "offset_y_m": args.offset_y,
        "steps": args.steps,
        "seed": args.seed,
        "z_displacement": z_disp,
        "cube_init": cube_init.tolist(),
        "cube_final": cube_final.tolist(),
        "npz_file": npz_path.name,
        "video_file": video_path.name if video_path is not None else None,
        "elapsed_s": round(elapsed, 2),
    }
    summary_path = out_dir / f"{tag}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Done] z_displacement = {z_disp:+.4f} m  ({elapsed:.1f}s)")
    print(f"[Save] {npz_path}")
    if video_path is not None:
        print(f"[Save] {video_path}")
    print(f"[Save] {summary_path}")


if __name__ == "__main__":
    main()
    os._exit(0)
