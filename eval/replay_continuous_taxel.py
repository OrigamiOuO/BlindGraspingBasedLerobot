import argparse
import json
import time
import collections
import pickle
import os
import traceback
import numpy as np
import sys
from pathlib import Path
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R
import torch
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
import random

# ================= 配置区域 =================
# --- 触觉点位配置路径 ---
HAND_PT_PATH = "_src/pts/leappts-4000.txt"
TAXEL_PATH = "_src/pts/leaptaxel-4000.txt"
FSR_PATH = "_src/pts/leapfsr-4000.txt"

# --- 传感器映射法则 ---
LINK_MAP = {
    "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
    "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
    "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
    "thumb_fingertip": "th_ds", "thumb_dip": "th_px", "thumb_pip": "th_bs", "thumb_temp_base": "th_mp",
    "palm_lower": "palm",
}

# Tactile Sim Paths (shared)
URDF_PATH = "urdf/leap_hand_right_tactile.urdf"
MESH_DIR = "urdf/"

# Per-object configuration: data_dir_name -> (xml_path, obj_mesh_path)
OBJECT_CONFIGS = {
    # "Cube":             ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/0.07cube.obj"),
    # "Ball":             ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ball.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/ball.obj"),
    # "Egg":              ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_egg.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/egg.obj"),
    # "H":                ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_H.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/H.stl"),
    # "BigEgg":           ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_bigegg.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/bigegg.obj"),
    # "Cross":            ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cross.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/cross.obj"),
    # "CubeBall":         ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cubeball.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/cubeball.obj"),
    # "CubeBall_Continuous": ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cubeball.xml",
    #                          "_src/manipulation/xarm_leap_hand/xmls/meshes/cubeball.obj"),
    # "Hollow_Cube":      ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_hollowcube.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/hollow_cube.obj"),
    # "Hour":             ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_hour.xml",
    #                      "_src/manipulation/xarm_leap_hand/xmls/meshes/hourglass.obj"),
    "Box":              ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_box.xml",
                         "_src/manipulation/xarm_leap_hand/xmls/meshes/box.obj"),
}

# Default single-object output (used when --object is specified)
ORIGINAL_DATA_DIR = "origin_data/Multimodal/H"
NEW_DATA_DIR = "dataset/H"

# ================= SimRobotEnv for Replay =================
class SimRobotEnvReplay:
    def __init__(self, xml_path, obj_mesh_path, device="cuda"):
        print(f"[System] Init Simulation from {xml_path}...")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.device = device

        self.hand_model = models(
            hand_file_path=URDF_PATH,
            hand_mesh_path=MESH_DIR,
            object_root_path=obj_mesh_path,
            device=self.device
        )
        self.hand_model.setup_models("_src/pts/leappts-4000.txt", "_src/pts/leaptaxel-4000.txt", "_src/pts/leapfsr-4000.txt")
        self.hand_model.set_object(obj_mesh_path)

        try:
            import trimesh
            obj_mesh = trimesh.load(obj_mesh_path)
            self.base_obj_pc = trimesh.sample.sample_surface(obj_mesh, 1024)[0]
        except Exception as e:
            print(f"[Warning] Failed to load object mesh for PC generation: {e}")
            self.base_obj_pc = np.zeros((1024, 3))

        self.HAND_ROOT_NAME = "palm"
        self.OBJECT_BODY_NAME = "cube"
        self.hand_dof_indices = range(6, 6 + 16)
        self.LINK_MAP = {
            "palm_lower": "palm", "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
            "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
            "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
            "thumb_temp_base":"th_mp", "thumb_pip":"th_bs", "thumb_dip":"th_px", "thumb_fingertip":"th_ds",
        }

        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
        self.cube_qpos_adr = self.model.jnt_qposadr[self.cube_joint_id]

        self.sensor_adrs = []
        for name in ['if_touch_sensor', 'mf_touch_sensor', 'rf_touch_sensor', 'th_touch_sensor']:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            self.sensor_adrs.append(self.model.sensor_adr[sid] if sid != -1 else -1)

        self.tactile_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in
            ["palm_collision_7", "palm_collision_8", "th_px_collision_1", "th_ds_collision_1", "th_tip",
             "if_px_collision", "if_md_collision_1", "if_tip", "mf_px_collision", "mf_md_collision_1", "mf_tip",
             "rf_px_collision", "rf_md_collision_1", "rf_tip"]
        ]

        self.fingertip_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in
            ["th_tip", "if_tip", "mf_tip", "rf_tip"]
        ]

        self.ctrl_dt = 0.05; self.sim_dt = 0.01; self.n_substeps = int(self.ctrl_dt / self.sim_dt)
        self.ema_alpha = 0.5; self.action_scale = np.array([0.05]*6 + [0.1]*16)
        self.lowers = np.array([
            -6.28319, -2.059, -3.927, -6.28319, -1.69297, -6.28319,
            -0.314, -1.047, -0.506, -0.366,
            -0.314, -1.047, -0.506, -0.366,
            -0.314, -1.047, -0.506, -0.366,
            -0.349, -0.349, -0.47, -1.34,
        ])
        self.uppers = np.array([
            6.28319, 2.0944, 0.19198, 6.28319, 3.14159, 6.28319,
            2.23, 1.047, 1.885, 2.042,
            2.23, 1.047, 1.885, 2.042,
            2.23, 1.047, 1.885, 2.042,
            2.094, 2.094, 2.443, 1.88,
        ])

        self.history_len = 5
        self.sensor_history = collections.deque(maxlen=self.history_len)
        self.geom_history = collections.deque(maxlen=self.history_len)
        self.error_history = collections.deque(maxlen=self.history_len)

        self.reset(randomize=False)
        self.sensor_configs = self._load_strict_configs()

    def compute_tactile_sim(self, hand_state, obj_state, dof_pos, link_states):
        h_t = torch.tensor(hand_state, dtype=torch.float, device=self.device, requires_grad=True).unsqueeze(0)
        o_t = torch.tensor(obj_state, dtype=torch.float, device=self.device, requires_grad=True).unsqueeze(0)
        d_t = torch.tensor(dof_pos, dtype=torch.float, device=self.device, requires_grad=True).unsqueeze(0)
        l_t = torch.tensor(np.stack(link_states), dtype=torch.float, device=self.device, requires_grad=True).unsqueeze(0)

        fsr, taxel, taxel_sparse = self.hand_model.cal_tactile_info(h_t, o_t, d_t, l_t)

        return fsr.squeeze(0).detach().cpu().numpy(), taxel.squeeze(0).detach().cpu().numpy(), taxel_sparse.squeeze(0).detach().cpu().numpy(), None

    def get_current_obj_pc(self, obj_pos, obj_quat):
        obj_quat_scipy = [obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]
        rot_matrix = R.from_quat(obj_quat_scipy).as_matrix()
        curr_obj_pc = np.dot(self.base_obj_pc, rot_matrix.T) + obj_pos
        return curr_obj_pc.astype(np.float32)

    def compute_sparse_pc(self, taxel_data, fsr_data, hand_pos, hand_quat, obj_pos, obj_quat):
        """利用当前帧的 hand 和 obj 位姿，直接求解 44 个点的空间坐标"""
        frame_sparse_pc = np.zeros((44, 4), dtype=np.float32)
        real_forces = np.concatenate([taxel_data, fsr_data])

        hand_quat_scipy = [hand_quat[1], hand_quat[2], hand_quat[3], hand_quat[0]]
        hand_rot_matrix = R.from_quat(hand_quat_scipy).as_matrix()

        for j, cfg in enumerate(self.sensor_configs):
            b_name = cfg["body_name"]
            if b_name not in self.LINK_MAP.values():
                continue
            link_name = [k for k, v in self.LINK_MAP.items() if v == b_name][0]
            # 这里需要 link_states，但为了简化，我们假设 link_states 已经提供
            # 实际上，在 replay 时，我们需要从 step_data 中提取 link_states
            # 但为了简化，我们可以跳过或使用近似
            # 这里暂时用 hand_pos 作为近似
            pos = hand_pos + hand_rot_matrix @ cfg["local_pos"]

            if cfg["type"] == "fsr":
                normal = -(hand_rot_matrix @ cfg["local_normal"])
                pos = pos + normal * 0.0015

            frame_sparse_pc[j, 0:3] = pos
            frame_sparse_pc[j, 3] = real_forces[j]

        return frame_sparse_pc

    def _load_strict_configs(self):
        with open(HAND_PT_PATH, 'r') as f: hand_pts = json.loads(f.read())
        with open(TAXEL_PATH, 'r') as f: taxel_ranges = json.loads(f.read())
        with open(FSR_PATH, 'r') as f: fsr_clusters = json.loads(f.read())

        configs = []
        TAXEL_ORDER = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
        for link in TAXEL_ORDER:
            if link not in taxel_ranges: continue
            start_idx, end_idx = int(taxel_ranges[link][0]), int(taxel_ranges[link][1])
            link_surface_pts = np.array(hand_pts[link])
            for i in range(start_idx, end_idx):
                pt_data = link_surface_pts[i]
                local_pos = pt_data[0:3]
                local_normal = pt_data[3:6] if len(pt_data) >= 6 else local_pos / (np.linalg.norm(local_pos) + 1e-6)
                configs.append({"body_name": LINK_MAP.get(link, link), "local_pos": local_pos, "local_normal": local_normal, "type": "taxel"})

        FSR_ORDER = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3", "thumb_fingertip", "thumb_dip", "palm_lower"]
        for link in FSR_ORDER:
            if link not in fsr_clusters: continue
            for cluster_indices in fsr_clusters[link]:
                mean_pt_data = np.mean(np.array(hand_pts[link])[cluster_indices], axis=0)
                local_pos = mean_pt_data[0:3]
                local_normal = mean_pt_data[3:6] if len(mean_pt_data) >= 6 else local_pos / (np.linalg.norm(local_pos) + 1e-6)
                local_normal = local_normal / (np.linalg.norm(local_normal) + 1e-6)
                configs.append({"body_name": LINK_MAP.get(link, link), "local_pos": local_pos, "local_normal": local_normal, "type": "fsr"})
        return configs

    def reset(self, randomize=False):
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id != -1: mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else: mujoco.mj_resetData(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)
        self.current_motor_target = self.data.ctrl[:22].copy()
        self.last_action = np.zeros(22)
        self.sensor_history.clear(); self.geom_history.clear(); self.error_history.clear()
        for _ in range(self.history_len):
            self.sensor_history.append(np.zeros(4)); self.geom_history.append(np.zeros(14)); self.error_history.append(np.zeros(22))

def process_object(obj_name, xml_path, obj_mesh_path, original_dir, new_dir):
    """处理单个物体类型的所有 episode。"""
    if not os.path.exists(original_dir):
        print(f"[Skip] {obj_name}: source dir not found ({original_dir})")
        return

    episode_files = sorted(
        [f for f in os.listdir(original_dir) if f.startswith("episode_") and f.endswith(".pkl")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )
    if not episode_files:
        print(f"[Skip] {obj_name}: no episode pkl files in {original_dir}")
        return

    os.makedirs(new_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"[Object] {obj_name}  ({len(episode_files)} episodes)")
    print(f"  src : {original_dir}")
    print(f"  dst : {new_dir}")

    env = SimRobotEnvReplay(xml_path, obj_mesh_path, device="cuda")

    for ep_file in episode_files:
        out_path = os.path.join(new_dir, ep_file)
        if os.path.exists(out_path):
            print(f"  [Skip] {ep_file} already exists")
            continue

        ep_path = os.path.join(original_dir, ep_file)
        with open(ep_path, "rb") as f:
            episode_data = pickle.load(f)

        new_episode_data = []
        print(f"  Replaying {ep_file} ({len(episode_data)} steps)...", end="", flush=True)
        t0 = time.time()

        for step_data in episode_data:
            qpos = step_data["qpos"]
            cube_pos = step_data["cube_pos"]
            hand_dof_pos = qpos[6:22]

            hand_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, env.HAND_ROOT_NAME)
            env.data.qpos[:22] = qpos
            env.data.qpos[env.cube_qpos_adr:env.cube_qpos_adr + 7] = cube_pos
            mujoco.mj_forward(env.model, env.data)

            hand_pos = env.data.xpos[hand_id]
            hand_quat = env.data.xquat[hand_id]
            hand_vel = env.data.cvel[hand_id]
            hand_state = np.concatenate([hand_pos, hand_quat, hand_vel[3:6], hand_vel[0:3]])

            obj_pos = env.data.xpos[env.cube_body_id]
            obj_quat = env.data.xquat[env.cube_body_id]
            obj_vel = env.data.cvel[env.cube_body_id]
            obj_state = np.concatenate([obj_pos, obj_quat, obj_vel[3:6], obj_vel[0:3]])

            link_states = []
            for t_name in env.hand_model.ind2link.keys():
                mj_name = env.LINK_MAP.get(t_name)
                if not mj_name:
                    link_states.append(np.zeros(13))
                    continue
                lid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
                link_states.append(np.concatenate([env.data.xpos[lid], env.data.xquat[lid],
                                                   env.data.cvel[lid][3:6], env.data.cvel[lid][0:3]]))

            fsr_data, taxel_data, taxel_sparse, _ = env.compute_tactile_sim(
                hand_state, obj_state, hand_dof_pos, link_states)

            # 只保留轻量字段，丢弃大型点云(hand_pc/obj_pc占原始96%存储)
            new_step_data = {k: v for k, v in step_data.items()
                             if k not in ("hand_pc", "obj_pc")}
            new_step_data["tactile_fsr"] = fsr_data.copy()
            new_step_data["tactile_taxel_continuous"] = taxel_data.copy()
            new_step_data["tactile_taxel_sparse"] = taxel_sparse.copy()
            new_episode_data.append(new_step_data)

        with open(out_path, "wb") as f:
            pickle.dump(new_episode_data, f)
        print(f"  done [{time.time()-t0:.1f}s]  -> {out_path}")

    print(f"[Done] {obj_name}")


def main():
    parser = argparse.ArgumentParser(description="Replay tactile sim for all or selected objects")
    parser.add_argument("--src-root", type=str, default="origin_data/Multimodal",
                        help="Root dir containing per-object source dirs (default: origin_data/Multimodal)")
    parser.add_argument("--dst-root", type=str, default="dataset",
                        help="Root dir for output dirs (default: dataset)")
    parser.add_argument("--objects", type=str, nargs="+", default=None,
                        help="Object names to process (default: all in OBJECT_CONFIGS). "
                             "E.g. --objects Cube Ball H")
    # Legacy single-dir mode
    parser.add_argument("--original_dir", type=str, default=None,
                        help="(Legacy) single source dir; overrides --src-root/--objects")
    parser.add_argument("--new_dir", type=str, default=None,
                        help="(Legacy) single output dir; overrides --dst-root")
    args = parser.parse_args()

    # Legacy single-dir mode
    if args.original_dir is not None:
        # Infer object type from last path component
        obj_name = Path(args.original_dir).name
        if obj_name not in OBJECT_CONFIGS:
            parser.error(f"Cannot determine object type from '{obj_name}'. "
                         f"Known: {list(OBJECT_CONFIGS.keys())}")
        xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]
        new_dir = args.new_dir or os.path.join(args.dst_root, obj_name)
        process_object(obj_name, xml_path, obj_mesh_path, args.original_dir, new_dir)
        return

    # Batch mode
    objects_to_run = args.objects if args.objects else list(OBJECT_CONFIGS.keys())
    for obj_name in objects_to_run:
        if obj_name not in OBJECT_CONFIGS:
            print(f"[Warning] Unknown object '{obj_name}', skipping")
            continue
        xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]
        original_dir = os.path.join(args.src_root, obj_name)
        new_dir = os.path.join(args.dst_root, obj_name)
        try:
            process_object(obj_name, xml_path, obj_mesh_path, original_dir, new_dir)
        except Exception as e:
            print(f"[Error] {obj_name}: {e}")
            traceback.print_exc()

    print("\n[All done]")


if __name__ == "__main__":
    main()