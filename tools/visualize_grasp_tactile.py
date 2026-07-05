#!/usr/bin/env python3
"""
Replay a grasping episode from pkl with MuJoCo rendering + tactile panel,
showing both the stored (old) and re-simulated tactile signals side-by-side.

Usage
-----
  # Replay a single episode with default config
  python vibe_scripts/visualize_grasp_tactile.py \\
      --object Ball --episode 1

  # Use a custom tactile config for re-simulation comparison
  python vibe_scripts/visualize_grasp_tactile.py \\
      --object Cube --episode 5 \\
      --tactile-config utils/tactile_sim/tactile_sim_config/tactile_sim_optimized.json

  # Replay multiple objects/episodes
  python vibe_scripts/visualize_grasp_tactile.py \\
      --objects Ball Cube --episodes 1 5

  # Adjust camera / rendering
  python vibe_scripts/visualize_grasp_tactile.py \\
      --object Ball --episode 1 \\
      --cam-azimuth 90 --cam-elevation -30 --cam-distance 0.7

Output: ``vibe_scripts/output/<Object>_ep<NNN>_tactile.mp4``
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

# ── Path setup ──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.tactile_sim.config import TactileSimConfig
from utils.tactile_sim.models import models

# ===========================================================================
# Constants
# ===========================================================================
URDF_PATH = "urdf/leap_hand_right_tactile.urdf"
MESH_DIR = "urdf/"
HAND_PT_PATH = "_src/pts/leappts-4000.txt"
TAXEL_PATH = "_src/pts/leaptaxel-4000.txt"
FSR_PATH = "_src/pts/leapfsr-4000.txt"

# Object XML / mesh mapping  (dataset dir name → scene info)
OBJECT_CONFIGS = {
    "Ball":        ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ball.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/ball.obj"),
    "Cube":        ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/0.07cube.obj"),
    "Egg":         ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_egg.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/egg.obj"),
    "H":           ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_H.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/H.stl"),
    "Box":         ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_box.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/box.obj"),
    "Hour":        ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_hour.xml",
                    "_src/manipulation/xarm_leap_hand/xmls/meshes/hourglass.obj"),
}

LINK_MAP = {
    "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
    "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
    "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
    "thumb_fingertip": "th_ds", "thumb_dip": "th_px", "thumb_pip": "th_bs",
    "thumb_temp_base": "th_mp", "palm_lower": "palm",
}

FINGER_LABELS = ["Index", "Middle", "Ring", "Thumb"]
FINGER_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
TAXEL_PER_FINGER = 8


# ===========================================================================
# Camera helpers (from ckpt_batch_eval_pose.py)
# ===========================================================================
def _has_camera(model, cam_name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) >= 0


def _make_free_camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat, dtype=np.float64)
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


# ===========================================================================
# Tactile panel (adapted from ckpt_batch_eval_pose.py)
# ===========================================================================
def render_tactile_panel_side_by_side(
    old_taxel, old_fsr,
    new_taxel, new_fsr,
    panel_w, panel_h=200,
    tac_threshold=0.0005,
    frame_idx=0, total_frames=0,
):
    """Render two tactile panels side-by-side (old | new) as BGR image.

    Parameters
    ----------
    old_taxel : (32,) np.ndarray  – continuous taxel values from pkl
    old_fsr   : (12,) np.ndarray  – FSR values from pkl
    new_taxel : (32,) np.ndarray  – re-simulated continuous taxel
    new_fsr   : (12,) np.ndarray  – re-simulated FSR
    panel_w   : int               – total width of the composite panel
    panel_h   : int               – height
    tac_threshold : float
    frame_idx, total_frames : int  – frame counter overlay

    Returns
    -------
    img : (panel_h, panel_w, 3) np.uint8  BGR image
    """
    half_w = panel_w // 2
    left = _render_tactile_half(old_taxel, old_fsr, half_w, panel_h,
                                tac_threshold, "STORED (old)")
    right = _render_tactile_half(new_taxel, new_fsr, half_w, panel_h,
                                 tac_threshold, "RE-SIM (new)")

    # Simple side-by-side (no extra sep pixel to avoid width mismatch)
    img = np.hstack([left, right])

    # Overlay frame counter at top-left
    if total_frames > 0:
        label = f"Frame {frame_idx+1}/{total_frames}"
        cv2.putText(img, label, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    return img


def _render_tactile_half(taxel, fsr, w, h, thresh, title):
    """Render half-width tactile panel."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (25, 25, 25)

    COL_ACTIVE = (50, 220, 80)
    COL_INACTIVE = (55, 55, 55)
    COL_LABEL = (150, 150, 150)
    COL_SEP = (70, 70, 70)

    col_w = w // 4
    r_tax = max(3, min(h // 18, col_w // 10))
    r_fsr = max(4, min(h // 14, col_w // 8))

    y_lbl = max(12, int(h * 0.08))
    y_t1 = int(h * 0.24)
    y_t2 = int(h * 0.40)
    y_fsr = int(h * 0.58)
    y_palm = int(h * 0.76)

    # Title and separator
    cv2.putText(img, title, (8, y_lbl - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(img, (0, y_lbl + 4), (w, y_lbl + 4), COL_SEP, 1)

    # Row labels
    for label, yy in [("Taxel", y_t1), ("FSR", y_fsr), ("Palm", y_palm)]:
        cv2.putText(img, label, (3, yy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (110, 110, 110), 1, cv2.LINE_AA)

    # Draw four columns (fingers)
    for fi in range(4):
        cx = col_w * fi + col_w // 2
        spacing = max(r_tax * 3, col_w // 5)
        xs = [cx + int((j - 1.5) * spacing) for j in range(4)]

        if fi > 0:
            cv2.line(img, (col_w * fi, 0), (col_w * fi, h), COL_SEP, 1)

        # Finger label
        lbl_x = cx - (len(FINGER_LABELS[fi]) * 4)
        cv2.putText(img, FINGER_LABELS[fi], (lbl_x, int(h * 0.14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, COL_LABEL, 1, cv2.LINE_AA)

        # Fingertip taxels (8 per finger, 2 rows × 4)
        base = fi * 8
        for row, y_t in enumerate([y_t1, y_t2]):
            for ci, x_t in enumerate(xs):
                active = float(taxel[base + row * 4 + ci]) > thresh
                cv2.circle(img, (x_t, y_t), r_tax,
                           COL_ACTIVE if active else COL_INACTIVE, -1)

        # Finger FSR (2 per finger)
        fsr_base = fi * 2
        for k, x_f in enumerate([cx - col_w // 7, cx + col_w // 7]):
            active = float(fsr[fsr_base + k]) > 0.5
            cv2.rectangle(img,
                          (x_f - r_fsr, y_fsr - r_fsr),
                          (x_f + r_fsr, y_fsr + r_fsr),
                          COL_ACTIVE if active else COL_INACTIVE, -1)

        # Palm FSR (1 wide bar per finger group) — fsr[8:12]
        active = float(fsr[8 + fi]) > 0.5
        pw = r_fsr * 2
        cv2.rectangle(img,
                      (cx - pw, y_palm - r_fsr),
                      (cx + pw, y_palm + r_fsr),
                      COL_ACTIVE if active else COL_INACTIVE, -1)

    # Bottom threshold indicator
    cv2.putText(img, f"thr={thresh:.5f}", (w - 110, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (100, 100, 100), 1, cv2.LINE_AA)
    return img


# ===========================================================================
# Main visualization
# ===========================================================================
def visualize_episode(
    obj_name, ep_num, device, tactile_config_path,
    output_dir,
    # Camera options
    cam_lookat=(0.5, 0.0, 0.15),
    cam_azimuth=110.0, cam_elevation=-25.0, cam_distance=0.85,
    render_height=480, render_width=640,
    fps=20,
):
    # ── Resolve paths ──────────────────────────────────────────────────
    if obj_name not in OBJECT_CONFIGS:
        objs_avail = list(OBJECT_CONFIGS.keys())
        print(f"[Error] Unknown object '{obj_name}'. Available: {objs_avail}")
        return

    xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]
    pkl_path = Path(f"dataset/{obj_name}/episode_{ep_num:03d}.pkl")
    if not pkl_path.exists():
        print(f"[Error] {pkl_path} not found")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{obj_name}_ep{ep_num:03d}_tactile.mp4"

    # ── Load config ────────────────────────────────────────────────────
    tactile_cfg = None
    if tactile_config_path:
        cfg_path = Path(tactile_config_path)
        if cfg_path.exists():
            tactile_cfg = TactileSimConfig.load(str(cfg_path))
            print(f"  [Config] Loaded: {tactile_config_path}")
        else:
            print(f"  [Warning] Config not found: {tactile_config_path}, using defaults")

    # ── Load pkl data ──────────────────────────────────────────────────
    with open(pkl_path, "rb") as f:
        ep_data = pickle.load(f)
    T = len(ep_data)
    print(f"  [Data] {obj_name} ep{ep_num:03d}: {T} frames")

    # Extract old tactile from pkl
    old_tactile = np.array([s.get("tactile_taxel_continuous",
                                   s.get("tactile_taxel", np.zeros(32)))
                            for s in ep_data])  # (T, 32)
    old_fsr = np.array([s.get("tactile_fsr", np.zeros(12))
                        for s in ep_data])  # (T, 12)

    # ── Init MuJoCo + tactile model ────────────────────────────────────
    print(f"  [MuJoCo] Loading scene: {xml_path}")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    print(f"  [Tactile] Initializing model ...")
    hand_model = models(
        hand_file_path=URDF_PATH,
        hand_mesh_path=MESH_DIR,
        object_root_path=obj_mesh_path,
        device=device,
        tactile_config=tactile_cfg,
    )
    hand_model.setup_models(HAND_PT_PATH, TAXEL_PATH, FSR_PATH)
    hand_model.set_object(obj_mesh_path)

    # Get MuJoCo body/joint IDs
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = model.jnt_qposadr[cube_joint_id]
    hand_root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")

    # ── Set up renderers ───────────────────────────────────────────────
    print(f"  [Render] Setting up cameras ...")
    render_h, render_w = render_height, render_width
    # Panel 1 – left_cam (front-left view)
    p1_cam = "left_cam" if _has_camera(model, "left_cam") else "side"
    # Panel 2 – right_cam (front-right, shows thumb)
    p2_cam = "right_cam" if _has_camera(model, "right_cam") else "side"
    # Panel 3 – top-down free camera
    top_cam = _make_free_camera(
        lookat=cam_lookat, distance=cam_distance * 0.72,
        azimuth=cam_azimuth, elevation=-65.0,
    )

    renderers = [
        mujoco.Renderer(model, height=render_h, width=render_w),
        mujoco.Renderer(model, height=render_h, width=render_w),
        mujoco.Renderer(model, height=render_h, width=render_w),
    ]
    cameras = [p1_cam, p2_cam, top_cam]

    # Composite frame dimensions
    scene_w = render_w * 3  # 3 panels side by side
    tactile_h = 200
    total_h = render_h + tactile_h

    # ── Video writer ───────────────────────────────────────────────────
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (scene_w, total_h),
    )
    print(f"  [Video] Writing to: {video_path}")

    # ── Replay loop ────────────────────────────────────────────────────
    t0 = time.time()
    for fi, step_data in enumerate(ep_data):
        qpos = step_data["qpos"]
        cube_pos = step_data["cube_pos"]

        # Set MuJoCo state
        data.qpos[:22] = qpos
        data.qpos[cube_qpos_adr:cube_qpos_adr + 7] = cube_pos
        mujoco.mj_forward(model, data)

        # Build hand state vector
        h_pos = data.xpos[hand_root_id]
        h_quat = data.xquat[hand_root_id]
        h_vel = data.cvel[hand_root_id]
        hand_state = np.concatenate([h_pos, h_quat, h_vel[3:6], h_vel[0:3]])

        # Build object state vector
        o_pos = data.xpos[cube_body_id]
        o_quat = data.xquat[cube_body_id]
        o_vel = data.cvel[cube_body_id]
        obj_state = np.concatenate([o_pos, o_quat, o_vel[3:6], o_vel[0:3]])

        # Link states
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

        # Recompute tactile
        h_t = torch.tensor(hand_state, dtype=torch.float, device=device).unsqueeze(0)
        o_t = torch.tensor(obj_state, dtype=torch.float, device=device).unsqueeze(0)
        d_t = torch.tensor(hand_dof_pos, dtype=torch.float, device=device).unsqueeze(0)
        l_t = torch.tensor(np.stack(link_states), dtype=torch.float, device=device).unsqueeze(0)

        with torch.no_grad():
            new_fsr, new_taxel_cont, new_taxel_bin = hand_model.cal_tactile_info(h_t, o_t, d_t, l_t)
        new_fsr = new_fsr.squeeze(0).cpu().numpy()
        new_taxel = new_taxel_cont.squeeze(0).cpu().numpy()

        # ── Render scene ───────────────────────────────────────────────
        scene_panels = []
        for renderer, cam_spec in zip(renderers, cameras):
            renderer.update_scene(data, camera=cam_spec)
            rgb = renderer.render()
            scene_panels.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        scene_frame = np.hstack(scene_panels)  # (render_h, scene_w, 3)

        # ── Render tactile panel ──────────────────────────────────────
        old_tac = old_tactile[fi]
        old_f = old_fsr[fi]
        # Use default TactileSimConfig threshold for the "stored" panel display
        tac_panel = render_tactile_panel_side_by_side(
            old_tac, old_f,
            new_taxel, new_fsr,
            scene_w, tactile_h,
            tac_threshold=tactile_cfg.force_threshold if tactile_cfg else 0.0005,
            frame_idx=fi, total_frames=T,
        )

        # ── Composite ─────────────────────────────────────────────────
        frame = np.vstack([scene_frame, tac_panel])

        # Add info overlay on scene
        timestamp = step_data.get("timestamp", fi * 0.05)
        cv2.putText(frame, f"t={timestamp:.2f}s", (scene_w - 120, render_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        writer.write(frame)

        if (fi + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"    frame {fi+1}/{T}  [{elapsed:.1f}s]", flush=True)

    writer.release()
    total = time.time() - t0
    print(f"  [Done] {video_path}  ({total:.1f}s total, {T / total:.1f} fps)")


# ===========================================================================
# CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Visualize grasping episode with tactile accuracy check")
    parser.add_argument("--objects", nargs="+", default=None,
                        help="Object(s) to visualize (e.g. Ball Cube)")
    parser.add_argument("--object", type=str, default=None,
                        help="Single object (alternative to --objects)")
    parser.add_argument("--episodes", type=int, nargs="+", default=[1],
                        help="Episode numbers")
    parser.add_argument("--episode", type=int, default=None,
                        help="Single episode (alternative to --episodes)")
    parser.add_argument("--tactile-config", type=str, default=None,
                        help="Path to tactile sim config for re-simulation")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str,
                        default="vibe_scripts/output")
    # Camera options
    parser.add_argument("--cam-lookat", type=float, nargs=3,
                        default=[0.5, 0.0, 0.15])
    parser.add_argument("--cam-azimuth", type=float, default=110.0)
    parser.add_argument("--cam-elevation", type=float, default=-25.0)
    parser.add_argument("--cam-distance", type=float, default=0.85)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--fps", type=int, default=20)

    args = parser.parse_args()

    # Resolve objects/episodes lists
    objects = args.objects if args.objects else (
        [args.object] if args.object else ["Ball", "Cube"]
    )
    episodes = args.episodes if args.episodes else (
        [args.episode] if args.episode is not None else [1]
    )

    print(f"CUDA: {torch.cuda.is_available()}, device={args.device}")
    print(f"Objects: {objects}, Episodes: {episodes}")

    for obj_name in objects:
        for ep_num in episodes:
            print(f"\n{'=' * 60}")
            print(f"[{obj_name}] episode {ep_num}")
            print(f"{'=' * 60}")
            visualize_episode(
                obj_name, ep_num,
                device=args.device,
                tactile_config_path=args.tactile_config,
                output_dir=args.output_dir,
                cam_lookat=args.cam_lookat,
                cam_azimuth=args.cam_azimuth,
                cam_elevation=args.cam_elevation,
                cam_distance=args.cam_distance,
                render_height=args.render_height,
                render_width=args.render_width,
                fps=args.fps,
            )


if __name__ == "__main__":
    main()
