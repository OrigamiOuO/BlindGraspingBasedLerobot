#!/usr/bin/env python3
"""
Generalization evaluation with full 6-DoF pose grid sweep (position + orientation).

In addition to the N×N XY position grid from ckpt_batch_eval.py, this script
also sweeps object initial orientations over two configurable rotation axes,
producing a 4-D trial grid:  pos_x × pos_y × rot_axis1 × rot_axis2.

Orientation parameterisation (MuJoCo convention [w, x, y, z]):
  q_final = q_rot1(θ1) ⊗ q_rot2(θ2) ⊗ q_base
where q_base is the default orientation stored in the keyframe, and
q_rot1 / q_rot2 are rotations around two world-frame axes (default: Z and X).

Directory layout:
  <out-root>/
    <object>/
      <ckpt_name>/
        trial_00000.npz
        trial_00000_gx0_gy0_r10_r20.mp4
        summary.json
        ...

Usage:
  # Standard eval (100 DDIM steps — ~20 s/trial)
  cd /home/user/Code/FullTacSys
  python -u xiyan_tac_sim/ckpt_batch_eval_pose.py \\
    --ckpt-root ckpt/dp_pretrain_10obj/checkpoints \\
    --out-root results/pose_eval \\
    --objects cube ball egg H \\
    --rot1-axis z --rot1-range-deg 90 --rot1-step-deg 45 \\
    --rot2-axis x --rot2-range-deg 60 --rot2-step-deg 30 \\
    --steps 300

  # Fast eval (10 DDIM steps — ~2-3 s/trial, 10× speedup)
  python -u xiyan_tac_sim/ckpt_batch_eval_pose.py \\
    --ckpt-root ckpt/dp_pretrain_10obj/checkpoints \\
    --out-root results/pose_eval_fast \\
    --objects cube ball \\
    --inference-steps 10 --amp \\
    --steps 300

  # Fast eval: 10 steps + FP16 (fastest) or 20 steps (better quality)

  # Evaluate a single specific checkpoint
  python -u xiyan_tac_sim/ckpt_batch_eval_pose.py \\
    --ckpt-root ckpt/dp_pretrain_10obj/checkpoints \\
    --ckpt-name step_5000 \\
    --out-root results/pose_eval/single \\
    --objects cube ball \\
    --steps 300

  # Run multiple jobs via config file (YAML or JSON)
  python -u xiyan_tac_sim/ckpt_batch_eval_pose.py \\
    --config-file scripts/pose_eval_jobs.yaml

Config file format (YAML example):
  # A list of jobs, each job can override any CLI argument.
  # Keys use underscores (e.g. ckpt_root, grid_size).
  jobs:
    - name: "dp_pretrain_10obj — cube & ball, rotation grid"
      ckpt_root: ckpt/dp_pretrain_10obj/checkpoints
      ckpt_name: step_5000            # optional, omit to test all
      out_root: results/pose_eval/config_demo
      objects: [cube, ball]
      grid_size: 0.04
      grid_step: 0.01
      rot1_axis: z
      rot1_range_deg: 90
      rot1_step_deg: 45
      rot2_axis: x
      rot2_range_deg: 60
      rot2_step_deg: 30
      steps: 300
      render_mode: multi
      seed: 42

    - name: "act_pretrain_10obj — single object, no video"
      ckpt_root: ckpt/act_pretrain_10obj/checkpoints
      out_root: results/pose_eval/act_no_video
      objects: [egg]
      steps: 200
      render_mode: none
      policy_type: pretrain_act

  For JSON format, use the same structure with double quotes.
  Each job is an object; the top level can be a list or a {"jobs": [...]} dict.
"""

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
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

from utils.tactile_sim.models import models  # noqa: E402
from utils.tactile_sim.config import TactileSimConfig  # noqa: E402

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from fksolver import LeapHandFKSolver, LINK_MAP  # noqa: E402

from lerobot.policies.pretrain_diffusion.modeling_pretrain_diffusion import PretrainDiffusionPolicy   # noqa: E402
from lerobot.policies.pretrain_diffusion.configuration_pretrain_diffusion import PretrainDiffusionConfig  # noqa: E402
from lerobot.policies.pretrain_act.modeling_pretrain_act import PretrainACTPolicy  # noqa: E402
from lerobot.policies.pretrain_act.configuration_pretrain_act import PretrainACTConfig  # noqa: E402
from lerobot.policies.pretrain_mlp.modeling_pretrain_mlp import PretrainMLPPolicy  # noqa: E402
from lerobot.policies.pretrain_mlp.configuration_pretrain_mlp import PretrainMLPConfig  # noqa: E402
from lerobot.policies.diffusion_baseline.modeling_diffusion_baseline import DiffusionBaselinePolicy  # noqa: E402
from lerobot.policies.diffusion_baseline_v2.modeling_diffusion_baseline_v2 import DiffusionBaselineV2Policy  # noqa: E402
from lerobot.policies.diffusion_baseline_v2.configuration_diffusion_baseline_v2 import DiffusionBaselineV2Config  # noqa: E402
from lerobot.policies.diffusion_baseline_v3.modeling_diffusion_baseline_v3 import DiffusionBaselineV3Policy  # noqa: E402
from lerobot.policies.diffusion_baseline_v3.configuration_diffusion_baseline_v3 import DiffusionBaselineV3Config  # noqa: E402
from lerobot.policies.raw_tactile_diffusion.modeling_raw_tactile_diffusion import RawTactileDiffusionPolicy  # noqa: E402
from lerobot.policies.raw_tactile_diffusion.configuration_raw_tactile_diffusion import RawTactileDiffusionConfig  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402


# ===========================================================================
# Object configurations  (identical to ckpt_batch_eval.py)
# ===========================================================================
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
    "bigegg": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_bigegg.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/bigegg.obj",
        "default_obj_pos": [0.5, 0.0, 0.10],
    },
    "cross": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cross.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/cross.obj",
        "default_obj_pos": [0.5, 0.0, 0.03],
    },
    "cubeball": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cubeball.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/cubeball.obj",
        "default_obj_pos": [0.5, 0.0, 0.045],
    },
    "hollowcube": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_hollowcube.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/hollow_cube.obj",
        "default_obj_pos": [0.5, 0.0, 0.1],
    },
    "hour": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_hour.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/hourglass.obj",
        "default_obj_pos": [0.5, 0.0, 0.05],
    },
    "box": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_box.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/box.obj",
        "default_obj_pos": [0.5, 0.0, 0.035],
    },
    "#": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_#.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/hash_shape.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "C": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_C.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/c_shape.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "cylinder": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cylinder.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/lying_cylinder.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "E": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_E.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/e_shape.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "fork": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_fork.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/fork.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "ring": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ring.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/vertical_ring.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "snowman": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_snowman.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/snowman.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "T": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_T.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/t_shape.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "tetrahedral": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_tetrahedral.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/tetra_spheres.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
    "triple": {
        "xml": "_src/manipulation/xarm_leap_hand/xmls/scene_mjx_triple.xml",
        "obj_mesh": "_src/manipulation/xarm_leap_hand/xmls/meshes/triple_spheres.obj",
        "default_obj_pos": [0.5, 0.0, 0.075],
    },
}


# ===========================================================================
# Quaternion utilities  (MuJoCo convention: [w, x, y, z])
# ===========================================================================

def quat_from_axis_angle(axis: str, angle_rad: float) -> np.ndarray:
    """Create a unit quaternion [w, x, y, z] for a rotation around a principal axis.

    Args:
        axis:      'x', 'y', or 'z'
        angle_rad: rotation angle in radians (right-hand rule)
    Returns:
        np.ndarray of shape (4,): [w, x, y, z]
    """
    c = float(np.cos(angle_rad / 2.0))
    s = float(np.sin(angle_rad / 2.0))
    axis = axis.lower()
    if axis == 'x':
        return np.array([c, s, 0.0, 0.0], dtype=np.float64)
    elif axis == 'y':
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)
    elif axis == 'z':
        return np.array([c, 0.0, 0.0, s], dtype=np.float64)
    else:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got '{axis}'")


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2  (applies q2 first, then q1 in world frame).

    Both inputs and output use [w, x, y, z] convention.
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-10 else np.array([1.0, 0.0, 0.0, 0.0])


def compute_pose_quat(q_base: np.ndarray,
                      axis1: str, angle1_deg: float,
                      axis2: str, angle2_deg: float) -> np.ndarray:
    """Apply two incremental world-frame rotations to a base quaternion.

    q_final = q_rot1(axis1, θ1) ⊗ q_rot2(axis2, θ2) ⊗ q_base

    Meaning: starting from q_base, first rotate around axis2 by θ2, then
    rotate the result around axis1 by θ1 — both in the world frame.
    """
    q_r1 = quat_from_axis_angle(axis1, np.deg2rad(angle1_deg))
    q_r2 = quat_from_axis_angle(axis2, np.deg2rad(angle2_deg))
    q_delta = quat_multiply(q_r1, q_r2)
    q_final = quat_multiply(q_delta, q_base)
    return quat_normalize(q_final)


# ===========================================================================
# Generic helpers  (unchanged from ckpt_batch_eval.py)
# ===========================================================================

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
            local_normal = (pt_data[3:6] if len(pt_data) >= 6
                            else local_pos / (np.linalg.norm(local_pos) + 1e-6))
            configs.append({"body_name": LINK_MAP.get(link, link),
                            "local_pos": local_pos, "local_normal": local_normal,
                            "type": "taxel"})

    FSR_ORDER = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3",
                 "thumb_fingertip", "thumb_dip", "palm_lower"]
    for link in FSR_ORDER:
        if link not in fsr_clusters:
            continue
        for cluster_indices in fsr_clusters[link]:
            mean_pt_data = np.mean(np.array(hand_pts[link])[cluster_indices], axis=0)
            local_pos = mean_pt_data[0:3]
            local_normal = (mean_pt_data[3:6] if len(mean_pt_data) >= 6
                            else local_pos / (np.linalg.norm(local_pos) + 1e-6))
            local_normal = local_normal / (np.linalg.norm(local_normal) + 1e-6)
            configs.append({"body_name": LINK_MAP.get(link, link),
                            "local_pos": local_pos, "local_normal": local_normal,
                            "type": "fsr"})
    return configs


def load_policy(policy_path, device, policy_type="pretrain_diffusion",
                inference_steps=None, amp=False):
    cfg_path = Path(policy_path) / "config.json"
    if not cfg_path.exists():
        cfg_path = Path(policy_path) / "pretrained_model" / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Cannot find config.json in {policy_path}")

    pt_config = PreTrainedConfig.from_pretrained(cfg_path.parent)

    if isinstance(pt_config, PretrainDiffusionConfig):
        actual_type = "pretrain_diffusion"
    elif isinstance(pt_config, PretrainACTConfig):
        actual_type = "pretrain_act"
    elif isinstance(pt_config, PretrainMLPConfig):
        actual_type = "pretrain_mlp"
    elif isinstance(pt_config, RawTactileDiffusionConfig):
        actual_type = "raw_tactile_diffusion"
    elif isinstance(pt_config, DiffusionBaselineV2Config):
        actual_type = "diffusion_baseline_v2"
    elif isinstance(pt_config, DiffusionBaselineV3Config):
        actual_type = "diffusion_baseline_v3"
    else:
        actual_type = "diffusion_baseline"

    if actual_type != policy_type:
        print(f"  [Warning] Requested policy_type='{policy_type}' but checkpoint "
              f"config is '{actual_type}'; using '{actual_type}'")

    if actual_type in ("pretrain_diffusion", "pretrain_act", "pretrain_mlp"):
        encoder_rel = pt_config.pretrained_encoder_ckpt_path
        encoder_abs = Path(PROJECT_ROOT) / "lerobot" / encoder_rel
        if encoder_abs.exists():
            pt_config.pretrained_encoder_ckpt_path = str(encoder_abs)
        else:
            pt_config.resolve_pretrained_encoder_ckpt_path = lambda: None
        if actual_type == "pretrain_diffusion":
            policy = PretrainDiffusionPolicy.from_pretrained(cfg_path.parent, config=pt_config)
        elif actual_type == "pretrain_act":
            policy = PretrainACTPolicy.from_pretrained(cfg_path.parent, config=pt_config)
        elif actual_type == "pretrain_mlp":
            policy = PretrainMLPPolicy.from_pretrained(cfg_path.parent, config=pt_config)
        else:
            policy = PretrainMLPPolicy.from_pretrained(cfg_path.parent, config=pt_config)
    elif actual_type == "raw_tactile_diffusion":
        policy = RawTactileDiffusionPolicy.from_pretrained(cfg_path.parent, config=pt_config)
    elif actual_type == "diffusion_baseline_v2":
        policy = DiffusionBaselineV2Policy.from_pretrained(cfg_path.parent, config=pt_config)
    elif actual_type == "diffusion_baseline_v3":
        policy = DiffusionBaselineV3Policy.from_pretrained(cfg_path.parent, config=pt_config)
    else:
        policy = DiffusionBaselinePolicy.from_pretrained(cfg_path.parent, config=pt_config)

    policy.to(device).eval()

    # --- Speed optimizations ---
    if inference_steps is not None and actual_type in ("pretrain_diffusion", "diffusion_baseline", "diffusion_baseline_v2", "diffusion_baseline_v3", "raw_tactile_diffusion"):
        model = policy.diffusion
        old_steps = model.num_inference_steps
        model.num_inference_steps = inference_steps
        print(f"  [Speed] Inference steps: {old_steps} → {inference_steps}")

    if amp and device == "cuda":
        policy = policy.to(dtype=torch.float16)
        print(f"  [Speed] FP16 (AMP) enabled for policy inference")

    preprocessor, postprocessor = make_pre_post_processors(policy.config, cfg_path.parent)
    return policy, preprocessor, postprocessor, actual_type


class TactileOnlineSim:
    def __init__(self, model, data, hand_urdf, hand_mesh_dir, obj_mesh_path,
                 pts_dir="_src/pts", device="cuda",
                 tactile_config: TactileSimConfig | None = None):
        self.model = model
        self.data = data
        self.device = device
        self.hand_model = models(
            hand_file_path=hand_urdf,
            hand_mesh_path=hand_mesh_dir,
            object_root_path=obj_mesh_path,
            device=device,
            tactile_config=tactile_config,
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
        fsr, taxel, taxel_sparse = self.hand_model.cal_tactile_info(t_h_s, t_o_s, t_d_p, t_l_s)
        t_tac = taxel.squeeze(0)               # continuous, for recording only
        t_tac_sparse = taxel_sparse.squeeze(0) # binary, for policy input
        t_fsr = fsr.squeeze(0)
        tac_structured = torch.cat([t_tac_sparse[0:8], t_tac_sparse[8:16], t_tac_sparse[16:24], t_tac_sparse[24:32]])
        fsr_structured = torch.cat([t_fsr[0:2], t_fsr[2:4], t_fsr[4:6], t_fsr[6:8]])
        palm_structured = t_fsr[8:12]
        return tac_structured, fsr_structured, palm_structured, t_tac, t_fsr, t_tac_sparse


# ===========================================================================
# Constants  (unchanged)
# ===========================================================================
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


def find_cube_qpos_addr(model, body_name="cube"):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body '{body_name}' not found")
    jnt_start = model.body_jntadr[body_id]
    if jnt_start < 0:
        raise ValueError(f"Body '{body_name}' has no joints")
    qpos_addr = model.jnt_qposadr[jnt_start]
    return qpos_addr, body_id


def find_checkpoint_dirs(root: Path, ckpt_name: str | None = None):
    """Find checkpoint directories under *root*.

    If *ckpt_name* is given, only return the directory matching that name.
    Otherwise, return all subdirectories that contain a ``pretrained_model``
    folder.
    """
    if ckpt_name is not None:
        target = root / ckpt_name
        if target.is_dir() and (target / "pretrained_model").is_dir():
            return [target]
        else:
            print(f"  [Warning] Specific checkpoint '{ckpt_name}' not found "
                  f"or missing pretrained_model under {root}")
            return []

    dirs = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "pretrained_model").is_dir():
            dirs.append(child)
    return dirs


def _has_camera(model, cam_name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) >= 0


# ===========================================================================
# Camera & rendering utilities
# ===========================================================================

def _make_free_camera(lookat, distance, azimuth, elevation):
    """Create a MuJoCo free camera.

    MuJoCo free-camera conventions (identical to the interactive viewer):
      azimuth   – horizontal rotation in degrees, CCW from the -Y axis when
                  viewed from above.
                    0°  → camera is on the +Y side, looking toward -Y
                   90°  → camera is on the -X side, looking toward +X
                  180°  → camera is on the -Y side, looking toward +Y
                  270°  → camera is on the +X side, looking toward -X
      elevation – vertical angle in degrees; negative = looking downward.
    """
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat, dtype=np.float64)
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _setup_renderers(model, args):
    """Create renderers + camera specs based on --render-mode.

    Modes
    -----
    none   – no video recorded.
    single – one free-camera panel positioned via --cam-* CLI args.
    named  – one panel per named camera present in the XML
             (left_cam / right_cam / side, in that priority order).
    multi  – 3-panel composite (default):
               left_cam (or side)  |  right_cam (or side)  |  top-down free cam
             The top-down panel reuses --cam-lookat/azimuth but locks
             elevation to -65° and distance to 72 % of --cam-distance,
             giving a bird's-eye view of the object rotation.

    Returns
    -------
    renderers : list[mujoco.Renderer]
    cameras   : list[str | MjvCamera]   parallel to renderers
    render_wh : (total_width, height)   for cv2.VideoWriter
    """
    h, w = args.render_height, args.render_width
    mode = args.render_mode

    if mode == "none":
        return [], [], (0, 0)

    def _mk():
        return mujoco.Renderer(model, height=h, width=w)

    user_cam = _make_free_camera(
        lookat=args.cam_lookat,
        distance=args.cam_distance,
        azimuth=args.cam_azimuth,
        elevation=args.cam_elevation,
    )

    if mode == "single":
        cams = [user_cam]

    elif mode == "named":
        cams = [
            name for name in ("left_cam", "right_cam", "side")
            if _has_camera(model, name)
        ] or ["side"]

    elif mode == "multi":
        # Panel 1 – left_cam (front-left view of fingers)
        p1 = "left_cam" if _has_camera(model, "left_cam") else "side"
        # Panel 2 – right_cam (front-right view, shows thumb)
        p2 = "right_cam" if _has_camera(model, "right_cam") else "side"
        # Panel 3 – top-down free camera (shows object orientation clearly)
        top_cam = _make_free_camera(
            lookat=args.cam_lookat,
            distance=args.cam_distance * 0.72,
            azimuth=args.cam_azimuth,
            elevation=-65.0,
        )
        cams = [p1, p2, top_cam]

    else:
        raise ValueError(f"Unknown render_mode: {mode!r}")

    renderers = [_mk() for _ in cams]
    tactile_h = args.tactile_panel_height if getattr(args, 'render_tactile', False) else 0
    return renderers, cams, (w * len(cams), h + tactile_h)


# ===========================================================================
# Tactile visualization panel
# ===========================================================================

def render_tactile_panel(tac_np, fsr_np, palm_np, panel_w, panel_h=160, tac_threshold=0.0005):
    """Render a 44-channel tactile map as a BGR image of shape (panel_h, panel_w, 3).

    Sensor layout (columns: Index | Middle | Ring | Thumb)
    -------------------------------------------------------
    Row 1-2  Fingertip taxels  – 8 per finger arranged as 4 × 2 dots
             tac_np[fi*8 : fi*8+8]  (continuous or binary values)
    Row 3    Finger FSR        – 2 squares per finger
             fsr_np[fi*2 : fi*2+2]
    Row 4    Palm FSR          – 1 wide rectangle per finger group
             palm_np[fi]
    """
    img = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    img[:] = (25, 25, 25)                        # dark background

    FINGERS      = ["Index", "Middle", "Ring", "Thumb"]
    COL_ACTIVE   = (50, 220, 80)                 # green  – contact
    COL_INACTIVE = (55, 55, 55)                  # dark   – no contact
    COL_LABEL    = (180, 180, 180)
    COL_SEP      = (70, 70, 70)

    col_w  = panel_w // 4
    r_tax  = max(3, min(panel_h // 18, col_w // 10))
    r_fsr  = max(4, min(panel_h // 14, col_w //  8))

    y_lbl  = max(12, int(panel_h * 0.09))
    y_t1   = int(panel_h * 0.27)
    y_t2   = int(panel_h * 0.47)
    y_fsr  = int(panel_h * 0.67)
    y_palm = int(panel_h * 0.87)

    # Top separator line
    cv2.line(img, (0, 0), (panel_w, 0), COL_SEP, 2)

    # Left-side row labels
    for label, y in [("Taxel", y_t1), ("FSR", y_fsr), ("Palm", y_palm)]:
        cv2.putText(img, label, (3, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (110, 110, 110), 1, cv2.LINE_AA)

    for fi in range(4):
        cx      = col_w * fi + col_w // 2
        spacing = max(r_tax * 3, col_w // 5)
        xs      = [cx + int((j - 1.5) * spacing) for j in range(4)]

        # Vertical column separator
        if fi > 0:
            cv2.line(img, (col_w * fi, 0), (col_w * fi, panel_h), COL_SEP, 1)

        # Finger label
        lbl_x = cx - (len(FINGERS[fi]) * 4)
        cv2.putText(img, FINGERS[fi], (lbl_x, y_lbl),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, COL_LABEL, 1, cv2.LINE_AA)

        # Fingertip taxels (8 per finger, 2 rows × 4)
        base = fi * 8
        for row, y_t in enumerate([y_t1, y_t2]):
            for ci, x_t in enumerate(xs):
                active = float(tac_np[base + row * 4 + ci]) > tac_threshold
                cv2.circle(img, (x_t, y_t), r_tax,
                           COL_ACTIVE if active else COL_INACTIVE, -1)

        # Finger FSR (2 per finger)
        fsr_base = fi * 2
        for k, x_f in enumerate([cx - col_w // 7, cx + col_w // 7]):
            active = float(fsr_np[fsr_base + k]) > 0.5
            cv2.rectangle(img,
                          (x_f - r_fsr, y_fsr - r_fsr),
                          (x_f + r_fsr, y_fsr + r_fsr),
                          COL_ACTIVE if active else COL_INACTIVE, -1)

        # Palm FSR (1 wide bar per finger group)
        active = float(palm_np[fi]) > 0.5
        pw = r_fsr * 2
        cv2.rectangle(img,
                      (cx - pw, y_palm - r_fsr),
                      (cx + pw, y_palm + r_fsr),
                      COL_ACTIVE if active else COL_INACTIVE, -1)

    return img


# ===========================================================================
# Trial runner  (unchanged from ckpt_batch_eval.py)
# ===========================================================================
def run_trial(
    model, data, tac_sim, fk_solver,
    policy, preprocessor, postprocessor,
    device, steps, cube_qpos_addr, obj_body_id,
    video_path=None, fps=30, policy_type="pretrain_diffusion",
    renderers=None, cameras=None, render_wh=(640, 480),
    render_tactile=False, tactile_panel_h=160,
    tactile_mode="binary", tactile_threshold=0.0005,
):
    """Run one trial. Returns (records_dict, z_displacement).

    renderers  – list[mujoco.Renderer] from _setup_renderers(); None → no video.
    cameras    – list[str | MjvCamera] parallel to renderers.
    render_wh  – (total_width, height) for the VideoWriter frame.
    """
    if hasattr(tac_sim.hand_model, "init"):
        tac_sim.hand_model.init = False

    current_motor_target = data.ctrl[:22].copy()

    writer = None
    if video_path is not None and renderers:
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, render_wh,
        )

    records = {
        "qpos": [], "qvel": [], "tactile_44": [],
        "sparse_pc": [], "cube_pose": [],
    }

    with torch.inference_mode():
        for step in range(steps):
            tac_struct, fsr_struct, palm_struct, raw_taxel, raw_fsr, raw_taxel_sparse = \
                tac_sim.get_tactile_observation()

            records["qpos"].append(data.qpos[:22].copy())
            records["qvel"].append(data.qvel[:22].copy())
            records["tactile_44"].append(
                torch.cat([raw_taxel, raw_fsr]).cpu().numpy().copy()  # continuous, for logging
            )
            records["cube_pose"].append(data.qpos[cube_qpos_addr:cube_qpos_addr + 7].copy())

            if tactile_mode == "binary":
                tac_input = (raw_taxel > tactile_threshold).float()
            else:
                tac_input = raw_taxel
            tac_struct = torch.cat([
                tac_input[0:8], tac_input[8:16], tac_input[16:24], tac_input[24:32]
            ])

            if policy_type in ("pretrain_diffusion", "pretrain_act", "pretrain_mlp", "diffusion_baseline_v2", "diffusion_baseline_v3"):
                qpos_np = data.qpos[:22].copy()
                # FK uses binary force signal to match training distribution
                if tactile_mode == "binary":
                    force_np = torch.cat([tac_input, raw_fsr]).cpu().numpy()
                else:
                    force_np = torch.cat([(raw_taxel > tactile_threshold).float(), raw_fsr]).cpu().numpy()
                sparse_pc_np = fk_solver.compute_tactile_4d(qpos_np, force_np).squeeze(0).numpy()
                sparse_pc_gpu = torch.from_numpy(sparse_pc_np).float().to(device)
                records["sparse_pc"].append(sparse_pc_np.copy())
                obs = {
                    "observation.state": torch.from_numpy(data.qpos[:22]).float().to(device).unsqueeze(0),
                    "observation.state_velocity": torch.from_numpy(data.qvel[:22]).float().to(device).unsqueeze(0),
                    "observation.tactile": tac_struct.unsqueeze(0),
                    "observation.fsr": torch.cat([fsr_struct, palm_struct]).unsqueeze(0),
                    "observation.sparse_pc": sparse_pc_gpu.unsqueeze(0),
                }
            else:
                obs = {
                    "observation.state": torch.from_numpy(data.qpos[:22]).float().to(device).unsqueeze(0),
                    "observation.state_velocity": torch.from_numpy(data.qvel[:22]).float().to(device).unsqueeze(0),
                    "observation.tactile": tac_struct.unsqueeze(0),
                    "observation.fsr": torch.cat([fsr_struct, palm_struct]).unsqueeze(0),
                }

            action = policy.select_action(preprocessor(obs))
            action = postprocessor(action)
            action_np = action.squeeze(0).cpu().numpy()

            raw_target = np.clip(
                current_motor_target + action_np * ACTION_SCALE, LOWERS, UPPERS
            )
            current_motor_target = EMA_ALPHA * raw_target + (1 - EMA_ALPHA) * current_motor_target
            data.ctrl[:22] = current_motor_target

            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(model, data)

            if writer is not None and renderers:
                try:
                    panels = []
                    for renderer, cam in zip(renderers, cameras):
                        renderer.update_scene(data, camera=cam)
                        rgb = renderer.render()
                        panels.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    frame = panels[0] if len(panels) == 1 else np.hstack(panels)
                    if render_tactile:
                        tac_panel = render_tactile_panel(
                            tac_input.cpu().numpy(),
                            fsr_struct.cpu().numpy(),
                            palm_struct.cpu().numpy(),
                            frame.shape[1], tactile_panel_h,
                            tac_threshold=tactile_threshold,
                        )
                        frame = np.vstack([frame, tac_panel])
                    writer.write(frame)
                except Exception:
                    pass

    if writer is not None:
        writer.release()

    for k in records:
        records[k] = np.array(records[k])

    cube_z_init = records["cube_pose"][0, 2]
    cube_z_final = records["cube_pose"][-1, 2]
    z_disp = float(cube_z_final - cube_z_init)
    return records, z_disp


# ===========================================================================
# Per-object × per-checkpoint evaluation  (extended with orientation grid)
# ===========================================================================
def run_object_ckpt(
    obj_name, obj_cfg, ckpt_dir, out_dir, args,
    model, data, tac_sim, fk_solver,
):
    """Evaluate one checkpoint × one object over a 4-D grid:
       pos_x × pos_y × rot_axis1(θ1) × rot_axis2(θ2).
    """
    renderers, cameras, render_wh = _setup_renderers(model, args)
    policy_path = str(ckpt_dir / "pretrained_model")
    policy, preprocessor, postprocessor, actual_policy_type = \
        load_policy(policy_path, args.device, args.policy_type,
                    inference_steps=args.inference_steps, amp=args.amp)

    cube_qpos_addr, obj_body_id = find_cube_qpos_addr(model)

    # Reset to keyframe to obtain base pose
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    kf_x = data.qpos[cube_qpos_addr]
    kf_y = data.qpos[cube_qpos_addr + 1]
    kf_z = data.qpos[cube_qpos_addr + 2]

    if abs(kf_x) < 0.01 and abs(kf_y) < 0.01 and kf_z < 0.01:
        base_x, base_y, base_z = obj_cfg["default_obj_pos"]
        print(f"    [Warn] Keyframe obj pos ({kf_x:.3f},{kf_y:.3f},{kf_z:.3f}) invalid, "
              f"using default ({base_x},{base_y},{base_z})")
        # Use identity quaternion as base if the keyframe is invalid
        q_base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        base_x = kf_x
        base_y = kf_y
        base_z = kf_z
        # Read the base quaternion [w, x, y, z] from keyframe
        q_base = data.qpos[cube_qpos_addr + 3: cube_qpos_addr + 7].copy().astype(np.float64)
        q_base = quat_normalize(q_base)

    # -----------------------------------------------------------------------
    # Build grids
    # -----------------------------------------------------------------------
    grid_half = args.grid_size / 2.0
    xs = np.arange(-grid_half, grid_half + args.grid_step / 2.0, args.grid_step)
    ys = np.arange(-grid_half, grid_half + args.grid_step / 2.0, args.grid_step)

    rot1_half = args.rot1_range_deg / 2.0
    rot1_angles = np.arange(
        -rot1_half, rot1_half + args.rot1_step_deg / 2.0, args.rot1_step_deg
    )

    rot2_half = args.rot2_range_deg / 2.0
    rot2_angles = np.arange(
        -rot2_half, rot2_half + args.rot2_step_deg / 2.0, args.rot2_step_deg
    )

    nx, ny = len(xs), len(ys)
    nr1, nr2 = len(rot1_angles), len(rot2_angles)

    # Compute total trial count
    n_base = 1 if args.include_no_rot else 0
    n_rand = args.num_random_samples if args.random_rot else 0
    n_grid = nr1 * nr2 if not args.random_rot else 0
    n_rot = n_base + n_rand + n_grid
    total_trials = nx * ny * n_rot

    parts = []
    if n_base:
        parts.append("base (no rotation)")
    if n_rand:
        parts.append(f"random ×{n_rand} (rot1 {args.rot1_axis} ±{rot1_half:.1f}°, "
                     f"rot2 {args.rot2_axis} ±{rot2_half:.1f}°)")
    if n_grid:
        parts.append(f"grid rot1({args.rot1_axis}) {nr1}×rot2({args.rot2_axis}) {nr2} "
                     f"[{rot1_angles[0]:.1f}°..{rot1_angles[-1]:.1f}° / "
                     f"{rot2_angles[0]:.1f}°..{rot2_angles[-1]:.1f}°]")
    print(f"    [Grid] pos {nx}×{ny}, rot: {' + '.join(parts)}  → {total_trials} trials total")

    results = []
    trial_idx = 0

    for ix, dx in enumerate(xs):
        for iy, dy in enumerate(ys):

            # --- Build the rotation sample(s) for this position ---
            rot_samples = []  # list of (tag, ir1, angle1, ir2, angle2)

            # 1) Base pose (no rotation) — always use identity relative rotation
            if args.include_no_rot:
                rot_samples.append(("base", -1, 0.0, -1, 0.0))

            # 2) Random rotation samples (deterministic per position)
            if args.random_rot:
                # NOTE: Use hashlib.md5 instead of built-in hash() because
                # Python's hash() is salted with a random per-process seed
                # (PYTHONHASHSEED randomization), making it non-deterministic
                # across different runs. This ensures the same object name
                # always produces the same seed regardless of process.
                import hashlib
                obj_hash = int(hashlib.md5(obj_name.encode()).hexdigest(), 16) % (2**31)
                for s in range(args.num_random_samples):
                    sample_seed = (
                        args.rot_seed ^ obj_hash
                        ^ (ix * 100003) ^ iy
                        ^ (s * 777743)
                    ) & 0xFFFFFFFF
                    pos_rng = np.random.default_rng(sample_seed)
                    angle1 = float(pos_rng.uniform(-rot1_half, rot1_half))
                    angle2 = float(pos_rng.uniform(-rot2_half, rot2_half))
                    rot_samples.append(("rand", s, angle1, s, angle2))

            # 3) Grid sweep (original behaviour)
            if not args.random_rot:
                for ir1, a1 in enumerate(rot1_angles):
                    for ir2, a2 in enumerate(rot2_angles):
                        rot_samples.append(("grid", ir1, a1, ir2, a2))

            for rot_tag, ir1, angle1, ir2, angle2 in rot_samples:

                    trial_tag = f"trial_{trial_idx:05d}"
                    if rot_tag == "base":
                        video_path = out_dir / f"{trial_tag}_gx{ix}_gy{iy}_base.mp4"
                    elif rot_tag == "rand":
                        video_path = out_dir / f"{trial_tag}_gx{ix}_gy{iy}_rand{ir1}.mp4"
                    else:  # grid
                        video_path = out_dir / f"{trial_tag}_gx{ix}_gy{iy}_r1{ir1}_r2{ir2}.mp4"
                    npz_path = out_dir / f"{trial_tag}.npz"

                    if rot_tag == "base":
                        print(
                            f"      [{trial_idx+1}/{total_trials}] "
                            f"pos({dx*100:+.1f},{dy*100:+.1f})cm  base (no rotation)",
                            end="", flush=True,
                        )
                    else:
                        print(
                            f"      [{trial_idx+1}/{total_trials}] "
                            f"pos({dx*100:+.1f},{dy*100:+.1f})cm  "
                            f"{args.rot1_axis}={angle1:+.1f}°  "
                            f"{args.rot2_axis}={angle2:+.1f}°",
                            end="", flush=True,
                        )
                    t0 = time.time()

                    # ---- Compute final quaternion ----
                    if rot_tag == "base":
                        q_final = q_base.copy()
                    else:
                        q_final = compute_pose_quat(
                            q_base, args.rot1_axis, angle1, args.rot2_axis, angle2
                        )

                    # ---- Resume: skip if result already exists ----
                    skip_this = False
                    if args.resume and npz_path.exists():
                        try:
                            loaded = np.load(str(npz_path), allow_pickle=False)
                            cube_init = loaded["cube_init"]
                            cube_final = loaded["cube_final"]
                            z_disp = float(cube_final[2] - cube_init[2])
                            elapsed = time.time() - t0
                            print(f"  z={z_disp:+.4f}m  (skipped, existing) [{elapsed:.1f}s]")
                            skip_this = True
                        except Exception:
                            print(f"  FAILED to load {npz_path}, will re-run")

                    if not skip_this:
                        # ---- Reset and apply pose ----
                        mujoco.mj_resetDataKeyframe(model, data, 0)
                        data.qpos[cube_qpos_addr + 0] = base_x + dx
                        data.qpos[cube_qpos_addr + 1] = base_y + dy
                        data.qpos[cube_qpos_addr + 2] = base_z
                        # Write quaternion: [w, x, y, z]
                        data.qpos[cube_qpos_addr + 3] = q_final[0]
                        data.qpos[cube_qpos_addr + 4] = q_final[1]
                        data.qpos[cube_qpos_addr + 5] = q_final[2]
                        data.qpos[cube_qpos_addr + 6] = q_final[3]
                        mujoco.mj_forward(model, data)

                        policy.reset()
                        _set_seed(args.seed + trial_idx)

                        cube_init = data.qpos[cube_qpos_addr: cube_qpos_addr + 7].copy()

                        records, z_disp = run_trial(
                            model, data, tac_sim, fk_solver,
                            policy, preprocessor, postprocessor,
                            args.device, args.steps, cube_qpos_addr, obj_body_id,
                            video_path=video_path, fps=args.fps,
                            policy_type=actual_policy_type,
                            renderers=renderers, cameras=cameras,
                            render_wh=render_wh,
                            render_tactile=args.render_tactile,
                            tactile_panel_h=args.tactile_panel_height,
                            tactile_mode=args.tactile_mode,
                            tactile_threshold=args.tactile_threshold,
                        )

                        cube_final = data.qpos[cube_qpos_addr: cube_qpos_addr + 7].copy()

                        # ---- Save NPZ ----
                        save_kwargs = dict(
                            qpos=records["qpos"],
                            qvel=records["qvel"],
                            tactile_44=records["tactile_44"],
                            cube_pose=records["cube_pose"],
                        )
                        if len(records["sparse_pc"]) > 0:
                            save_kwargs["sparse_pc"] = records["sparse_pc"]
                        np.savez_compressed(
                            str(npz_path),
                            **save_kwargs,
                            cube_init=cube_init,
                            cube_final=cube_final,
                            grid_ix=ix, grid_iy=iy,
                            rot1_idx=ir1, rot2_idx=ir2,
                            offset_x=dx, offset_y=dy,
                            rot1_axis=args.rot1_axis,
                            rot1_angle_deg=angle1,
                            rot2_axis=args.rot2_axis,
                            rot2_angle_deg=angle2,
                            q_init=q_final,
                            random_rot=args.random_rot,
                        )

                        elapsed = time.time() - t0
                        print(f"  z={z_disp:+.4f}m  [{elapsed:.1f}s]")

                    vid_tag = (
                        f"{trial_tag}_gx{ix}_gy{iy}_base.mp4" if rot_tag == "base"
                        else f"{trial_tag}_gx{ix}_gy{iy}_rand{ir1}.mp4" if rot_tag == "rand"
                        else f"{trial_tag}_gx{ix}_gy{iy}_r1{ir1}_r2{ir2}.mp4"
                    )
                    results.append({
                        "trial_idx": trial_idx,
                        "grid_ix": ix, "grid_iy": iy,
                        "rot1_idx": ir1, "rot2_idx": ir2,
                        "random_rot": args.random_rot,
                        "include_no_rot": args.include_no_rot,
                        "rot_tag": rot_tag,
                        "offset_x_m": round(float(dx), 6),
                        "offset_y_m": round(float(dy), 6),
                        "rot1_axis": args.rot1_axis,
                        "rot1_angle_deg": round(float(angle1), 4),
                        "rot2_axis": args.rot2_axis,
                        "rot2_angle_deg": round(float(angle2), 4),
                        "q_init": q_final.tolist(),
                        "cube_init": cube_init.tolist(),
                        "cube_final": cube_final.tolist(),
                        "z_displacement": z_disp,
                        "npz_file": f"{trial_tag}.npz",
                        "video_file": vid_tag,
                    })
                    trial_idx += 1

    summary = {
        "object": obj_name,
        "checkpoint": str(ckpt_dir),
        "grid_size_m": args.grid_size,
        "grid_step_m": args.grid_step,
        "nx": nx, "ny": ny,
        "random_rot": args.random_rot,
        "include_no_rot": args.include_no_rot,
        "num_random_samples": args.num_random_samples if args.random_rot else 0,
        "rot1_axis": args.rot1_axis,
        "rot1_range_deg": args.rot1_range_deg,
        "rot1_step_deg": args.rot1_step_deg if not args.random_rot else None,
        "nr1": nr1 if not args.random_rot else args.num_random_samples,
        "rot2_axis": args.rot2_axis,
        "rot2_range_deg": args.rot2_range_deg,
        "rot2_step_deg": args.rot2_step_deg if not args.random_rot else None,
        "nr2": nr2 if not args.random_rot else 1,
        "total_trials": len(results),
        "steps_per_trial": args.steps,
        "seed": args.seed,
        "trials": results,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"    [Summary] {summary_path}")

    # Release renderer resources for this checkpoint.
    for r in renderers:
        del r


# ===========================================================================
# Main
# ===========================================================================
def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pose-grid eval: objects × checkpoints × (pos_xy + rot_2axis)")

    # --- Checkpoint / output ---
    p.add_argument("--ckpt-root", type=str,
                   default="ckpt/dp_pretrain_10obj/checkpoints")
    p.add_argument("--ckpt-name", type=str, default=None,
                   help=("Name of a single checkpoint subdirectory under --ckpt-root "
                         "to evaluate (e.g. 'step_5000'). When omitted (default), all "
                         "checkpoint directories under --ckpt-root are evaluated."))
    p.add_argument("--out-root", type=str,
                   default="results/pose_eval")
    p.add_argument("--objects", type=str, nargs="+",
                   default=["cube", "ball", "egg", "H"])

    # --- Sensor / model assets ---
    p.add_argument("--urdf", type=str, default="urdf/leap_hand_right_tactile.urdf")
    p.add_argument("--mesh-dir", type=str, default="urdf/")
    p.add_argument("--pts-dir", type=str, default="_src/pts")
    p.add_argument("--device", type=str, default="cuda")

    # --- XY position grid ---
    p.add_argument("--grid-size", type=float, default=0.04,
                   help="Total XY grid span in metres (default 4 cm → ±2 cm)")
    p.add_argument("--grid-step", type=float, default=0.01,
                   help="XY step in metres (default 1 cm)")

    # --- Orientation sampling mode ---
    p.add_argument("--random-rot", action="store_true",
                   help=("When set, sample ONE random rotation per position instead of "
                         "sweeping the full rot1×rot2 grid.  "
                         "Angles are drawn uniformly from "
                         "[-rot1-range-deg/2, rot1-range-deg/2] and "
                         "[-rot2-range-deg/2, rot2-range-deg/2]. "
                         "Number of random samples per position can be increased "
                         "with --num-random-samples."))
    p.add_argument("--num-random-samples", type=int, default=1,
                   help=("Number of random rotation samples per position "
                         "when --random-rot is set (default 1)."))
    p.add_argument("--include-no-rot", action="store_true",
                   help=("When set, also run a base-pose (no rotation) trial at "
                         "each position, IN ADDITION to the random/grid rotation "
                         "trials. Useful for measuring rotation sensitivity."))

    # --- Orientation grid: axis 1 (default: Z — yaw) ---
    p.add_argument("--rot1-axis", type=str, default="z", choices=["x", "y", "z"],
                   help="First rotation axis (default: z)")
    p.add_argument("--rot1-range-deg", type=float, default=90.0,
                   help="Total angular range for rot1 in degrees (default 90 → ±45°)")
    p.add_argument("--rot1-step-deg", type=float, default=45.0,
                   help="Angular step for rot1 in degrees (default 45°)")

    # --- Orientation grid: axis 2 (default: X — roll/tilt) ---
    p.add_argument("--rot2-axis", type=str, default="x", choices=["x", "y", "z"],
                   help="Second rotation axis (default: x)")
    p.add_argument("--rot2-range-deg", type=float, default=60.0,
                   help="Total angular range for rot2 in degrees (default 60 → ±30°)")
    p.add_argument("--rot2-step-deg", type=float, default=30.0,
                   help="Angular step for rot2 in degrees (default 30°)")

    # --- Video / camera ---
    p.add_argument("--render-tactile", action="store_true",
                   help=("Append a tactile-sensor state panel below each video frame. "
                         "Panel shows 32 fingertip taxels (4×2 per finger, IF/MF/RF/TH), "
                         "8 finger FSRs (2 per finger), and 4 palm FSRs. "
                         "Uses the binary (sparse) taxel signal for display."))
    p.add_argument("--tactile-mode", type=str, default="binary",
                   choices=["continuous", "binary"],
                   help=("Tactile input mode for the policy: continuous raw taxel values, "
                         "or binary (0/1) thresholded values."))
    p.add_argument("--tactile-threshold", type=float, default=0.0005,
                   help=("Threshold applied to continuous taxel values when using "
                         "binary tactile mode (default 0.0005)."))
    p.add_argument("--tactile-panel-height", type=int, default=160,
                   help="Height of the tactile visualization panel in pixels (default 160)")
    p.add_argument("--render-mode", type=str, default="multi",
                   choices=["none", "single", "named", "multi"],
                   help=("Video layout: "
                         "none=no video, "
                         "single=one free-cam panel (use --cam-* to position it), "
                         "named=one panel per named XML camera, "
                         "multi=left_cam|right_cam|top-down 3-panel composite (default)"))
    p.add_argument("--render-height", type=int, default=480,
                   help="Per-panel render height in pixels (default 480)")
    p.add_argument("--render-width", type=int, default=640,
                   help="Per-panel render width in pixels (default 640)")
    p.add_argument("--cam-lookat", type=float, nargs=3, default=[0.5, 0.0, 0.15],
                   metavar=("X", "Y", "Z"),
                   help="Free-camera look-at point in world coords (default: 0.5 0.0 0.15)")
    p.add_argument("--cam-azimuth", type=float, default=120.0,
                   help=("Free-camera azimuth in degrees, CCW from -Y axis viewed from "
                         "above (default 120 ≈ right-front view)"))
    p.add_argument("--cam-elevation", type=float, default=-25.0,
                   help=("Free-camera elevation in degrees; "
                         "negative = looking downward (default -25)"))
    p.add_argument("--cam-distance", type=float, default=0.90,
                   help="Free-camera distance from look-at point in metres (default 0.90)")

    # --- Simulation ---
    p.add_argument("--steps", type=int, default=300,
                   help="Simulation steps per trial")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--rot-seed", type=int, default=0,
                   help=("Seed used exclusively for random rotation sampling "
                         "(--random-rot mode). Independent of --seed so that "
                         "the same rotation grid is reproduced across all checkpoints "
                         "and runs as long as this value is unchanged. "
                         "Default: 0."))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip checkpoint/object combos where summary.json already exists")
    p.add_argument("--resume", action="store_true",
                   help=("Resume mode: skip individual trials whose .npz file already exists. "
                         "When set, existing trial results are read from disk instead of "
                         "re-running the simulation. Useful after an interrupted run."))
    p.add_argument("--policy-type", type=str, default="pretrain_diffusion",
                   choices=["pretrain_diffusion", "pretrain_act", "pretrain_mlp", "diffusion_baseline", "diffusion_baseline_v2", "raw_tactile_diffusion"])

    # --- Diffusion inference speed ---
    p.add_argument("--inference-steps", type=int, default=None,
                   help=("Override DDIM/DDPM inference steps (default: use checkpoint config). "
                         "Lower values (e.g., 10-20) give 5-10× speedup with minor quality loss. "
                         "Affects both pretrain_diffusion and diffusion_baseline policies."))
    p.add_argument("--amp", action="store_true",
                   help=("Enable automatic mixed precision (FP16) for policy inference. "
                         "Typical 1.5-2× speedup on compatible GPUs. "
                         "The MuJoCo sim and tactile model remain in FP32."))

    # --- Tactile simulation config ---
    p.add_argument("--tactile-config", type=str, default=None,
                   help=("Path to a tactile simulation config file (JSON/YAML). "
                         "See configs/tactile_sim_default.json for an example. "
                         "When omitted, built-in defaults are used."))

    # --- Multi-job config ---
    p.add_argument("--config-file", type=str, default=None,
                   help=("Path to a YAML/JSON config file defining multiple eval jobs to run "
                         "sequentially. Each job is a dict of argument overrides. "
                         "Merge priority (low→high): parser defaults < CLI args < per-job config. "
                         "See file header for a complete example."))
    return p


def get_args():
    return get_parser().parse_args()


def _load_config(config_path: str) -> list[dict]:
    """Load a config file (YAML or JSON) and return a list of job dicts.

    The file top-level can be:
      - A list of job dicts:            [{job1}, {job2}, ...]
      - A dict with a ``"jobs"`` key:   {"jobs": [{job1}, {job2}, ...]}

    Each job dict may contain any CLI argument name (use underscores,
    e.g. ``ckpt_root``, ``grid_size``, ``rot1_axis``).  A special
    ``"name"`` key (optional) is used only for logging.

    Merge priority (low → high):
      1. Parser default values
      2. Actual CLI arguments (``--ckpt-root`` on command line etc.)
      3. Per-job overrides from the config file

    See the module-level docstring for a full YAML example.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for .yaml config files. "
                              "Install it with: pip install pyyaml")
        with open(path) as f:
            raw = yaml.safe_load(f)
    else:
        with open(path) as f:
            raw = json.load(f)

    if isinstance(raw, list):
        return raw
    elif isinstance(raw, dict) and "jobs" in raw:
        return raw["jobs"]
    else:
        raise ValueError(
            f"Config file must be a list of jobs or a dict with a 'jobs' key. "
            f"Got type {type(raw).__name__}.")


def run_main(args):
    """Run a single eval job (one set of CLI args)."""
    ckpt_root = Path(args.ckpt_root)
    out_root = Path(args.out_root)

    ckpt_dirs = find_checkpoint_dirs(ckpt_root, ckpt_name=args.ckpt_name)
    if not ckpt_dirs:
        if args.ckpt_name is not None:
            print(f"[Error] Checkpoint '{args.ckpt_name}' not found under {ckpt_root}")
        else:
            print(f"[Error] No checkpoint dirs under {ckpt_root}")
        return

    ckpt_names = [d.name for d in ckpt_dirs]

    # Compute grid sizes for the info banner
    rot1_half = args.rot1_range_deg / 2.0
    rot1_n = len(np.arange(-rot1_half, rot1_half + args.rot1_step_deg / 2.0, args.rot1_step_deg))
    rot2_half = args.rot2_range_deg / 2.0
    rot2_n = len(np.arange(-rot2_half, rot2_half + args.rot2_step_deg / 2.0, args.rot2_step_deg))
    pos_half = args.grid_size / 2.0
    pos_nx = len(np.arange(-pos_half, pos_half + args.grid_step / 2.0, args.grid_step))

    print(f"[Batch] Checkpoints : {ckpt_names}")
    print(f"[Batch] Objects     : {args.objects}")
    print(f"[Batch] Pos grid    : {pos_nx}×{pos_nx} "
          f"(size={args.grid_size*100:.1f}cm, step={args.grid_step*100:.1f}cm)")
    if args.random_rot:
        print(f"[Batch] Rot mode    : RANDOM-PER-POS "
              f"(rot1 {args.rot1_axis} ±{rot1_half:.1f}°, "
              f"rot2 {args.rot2_axis} ±{rot2_half:.1f}°)")
        if args.include_no_rot:
            print(f"[Batch] Incl. base  : YES (no-rotation trial at each position)")
        print(f"[Batch] Trials/ckpt : {pos_nx**2 * (getattr(args, 'num_random_samples', 1) + (1 if args.include_no_rot else 0))} "
              f"({getattr(args, 'num_random_samples', 1)} random{' + 1 base' if args.include_no_rot else ''} per position)")
    else:
        print(f"[Batch] Rot1 ({args.rot1_axis}-axis) : {rot1_n} steps  "
              f"(range=±{rot1_half:.1f}°, step={args.rot1_step_deg:.1f}°)")
        print(f"[Batch] Rot2 ({args.rot2_axis}-axis) : {rot2_n} steps  "
              f"(range=±{rot2_half:.1f}°, step={args.rot2_step_deg:.1f}°)")
        if args.include_no_rot:
            print(f"[Batch] Incl. base  : YES (no-rotation trial at each position)")
        n_grid_trials = pos_nx**2 * rot1_n * rot2_n
        n_base_trials = pos_nx**2 if args.include_no_rot else 0
        print(f"[Batch] Trials/ckpt : {n_grid_trials + n_base_trials}"
              + (f" ({rot1_n * rot2_n} grid + 1 base per position)" if args.include_no_rot else ""))
    print(f"[Batch] Steps/trial : {args.steps}")

    pts_dir = Path(args.pts_dir)
    sensor_configs = load_fk_sensor_configs(
        str(pts_dir / "leappts-4000.txt"),
        str(pts_dir / "leaptaxel-4000.txt"),
        str(pts_dir / "leapfsr-4000.txt"),
    )

    for obj_name in args.objects:
        if obj_name not in OBJECT_CONFIGS:
            print(f"[Error] Unknown object: {obj_name}")
            continue

        obj_cfg = OBJECT_CONFIGS[obj_name]
        xml_path = obj_cfg["xml"]
        obj_mesh_path = obj_cfg["obj_mesh"]

        print(f"\n{'#' * 70}")
        print(f"# Object: {obj_name}  (xml={xml_path})")
        print(f"{'#' * 70}")

        print(f"  [Load] MuJoCo scene: {xml_path}")
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)

        # Load tactile config if provided via CLI
        tactile_cfg = None
        if args.tactile_config is not None:
            tactile_cfg = TactileSimConfig.load(args.tactile_config)
            print(f"  [Config] Loaded tactile sim config: {args.tactile_config}")

        print(f"  [Load] Tactile sim with mesh: {obj_mesh_path}")
        tac_sim = TactileOnlineSim(
            model, data, args.urdf, args.mesh_dir, obj_mesh_path,
            pts_dir=args.pts_dir, device=args.device,
            tactile_config=tactile_cfg,
        )

        fk_solver = LeapHandFKSolver(xml_path, sensor_configs)
        print(f"  [FK] {fk_solver.num_sensors} sensors")

        for ckpt_dir in ckpt_dirs:
            out_dir = out_root / obj_name / ckpt_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            if args.skip_existing and (out_dir / "summary.json").exists():
                print(f"  [Skip] {obj_name}/{ckpt_dir.name}")
                continue

            print(f"\n  === {obj_name} / {ckpt_dir.name} ===")
            try:
                run_object_ckpt(
                    obj_name, obj_cfg, ckpt_dir, out_dir, args,
                    model, data, tac_sim, fk_solver,
                )
            except Exception as e:
                print(f"  [Error] {obj_name}/{ckpt_dir.name}: {e}")
                traceback.print_exc()

    print(f"\n[Batch] All done.")


def main():
    """Entry point: either run a single job from CLI args, or multiple jobs from a config file."""
    args = get_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    if args.config_file is not None:
        config = _load_config(args.config_file)
        parser = get_parser()

        for job in config:
            job_name = job.get("name", "unnamed")
            print(f"\n{'=' * 70}")
            print(f"# Job: {job_name}")
            print(f"{'=' * 70}\n")

            # Merge priority (low → high):
            #   1. parser default values
            #   2. CLI arguments (so --ckpt-root on command line takes effect)
            #   3. per-job overrides from config file
            merged = {a.dest: a.default for a in parser._actions
                      if a.dest != "config_file"}
            for k, v in vars(args).items():
                if k != "config_file":
                    merged[k] = v
            for k, v in job.items():
                if k == "name":
                    continue
                merged[k.replace("-", "_")] = v
            job_args = argparse.Namespace(**merged)

            try:
                run_main(job_args)
            except Exception as e:
                print(f"  [Job Error] {job_name}: {e}")
                traceback.print_exc()
    else:
        run_main(args)


if __name__ == "__main__":
    _set_seed(42)
    main()
    os._exit(0)
