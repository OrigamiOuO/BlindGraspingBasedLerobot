import os
import json
import pickle
import torch
import numpy as np
import mujoco
from pathlib import Path
from tqdm import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ================= 1. 核心路径与物理配置区域 =================
# 原始 pkl 数据存放目录
RAW_DATA_DIR = Path("dataset") 

# 目标 LeRobot 数据集配置
REPO_ID = "WoodRoof/Blind_Grasping_LeRobot_Multimodal_10"
ROOT_PATH = Path(f"/data/LeRobotDatasets/{REPO_ID}")
FPS = 20
ROBOT_TYPE = "xarm6_leap"

# 🚨 请确保这里的 MuJoCo XML 和点位坐标文件路径正确
# 默认使用相对路径，指向项目内的 XML 文件
import fulltac_sys
_PKG_ROOT = Path(fulltac_sys.__file__).parent
XML_PATH = str(_PKG_ROOT / "env/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml")
HAND_PT_PATH = str(_PKG_ROOT / "env/pts/leappts-4000.txt")
TAXEL_PATH = str(_PKG_ROOT / "env/pts/leaptaxel-4000.txt")
FSR_PATH = str(_PKG_ROOT / "env/pts/leapfsr-4000.txt")

# 传感器映射法则
LINK_MAP = {
    "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
    "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
    "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
    "thumb_fingertip": "th_ds", "thumb_dip": "th_px", "thumb_pip": "th_bs", "thumb_temp_base": "th_mp",
    "palm_lower": "palm",
}

# ================= 2. LeRobot 特征规范 (新增 sparse_pc) =================
FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (22,),
        "names": ["state"],
    },
    "action": {
        "dtype": "float32",
        "shape": (22,),
        "names": ["action"],
    },
    "observation.state_velocity": {
        "dtype": "float32",
        "shape": (22,),
        "names": ["state_velocity"],
    },
    # "cube_pos": {
    #     "dtype": "float32",
    #     "shape": (7,),
    #     "names": ["cube_pos_x", "cube_pos_y", "cube_pos_z", "cube_quat_w", "cube_quat_x", "cube_quat_y", "cube_quat_z"],
    # },
    "observation.tactile": {
        "dtype": "float32",
        "shape": (32,), 
        "names": [f"taxel_{i}" for i in range(32)],
    },
    "observation.fsr": {
        "dtype": "float32",
        "shape": (12,), 
        "names": [f"fsr_{i}" for i in range(12)],
    },
    # "observation.hand_pc": {
    #     "dtype": "float32",
    #     "shape": (1355, 7), 
    #     "names": ["x", "y", "z", "fx", "fy", "fz", "f_magnitude"],
    # },
    "observation.sparse_pc": {
        "dtype": "float32",
        "shape": (44, 4), 
        "names": ["x", "y", "z", "force"],
    },
}

# ================= 3. 物理传感器配置提取 =================
def load_strict_configs():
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

# ================= 4. 转换主干 =================
def transfer():
    # 1. 唤醒物理引擎
    print("⚙️ 正在初始化 MuJoCo 物理引擎与传感器配置...")
    sensor_configs = load_strict_configs()
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    for cfg in sensor_configs:
        cfg["body_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["body_name"])

    # 2. 初始化/清理目标目录
    if ROOT_PATH.exists():
        import shutil
        print(f"🧹 清理旧数据集: {ROOT_PATH}")
        shutil.rmtree(ROOT_PATH)

    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        root=ROOT_PATH,
        robot_type=ROBOT_TYPE,
        features=FEATURES,
        use_videos=False,
    )

    # 3. 获取所有 pkl 文件
    pkl_files = sorted(
        [f for f in RAW_DATA_DIR.rglob("*.pkl")], 
        # 🌟 排序双保险：先按父文件夹名字排 (比如 Ball, Cube)，再按 pkl 的数字编号排
        key=lambda x: (x.parent.name, int(x.stem.split('_')[-1]) if '_' in x.stem else x.stem)
    )
    
    if not pkl_files:
        print(f"❌ 错误: 在 {RAW_DATA_DIR} 未找到任何 .pkl 文件")
        return

    print(f"🚀 开始转换 {len(pkl_files)} 个 episodes...")

    # 4. 循环处理
    for pkl_path in tqdm(pkl_files, desc="Transferring"):
        try:
            with open(pkl_path, "rb") as f:
                episode_data = pickle.load(f)
                
            last_valid_action = None
                
            for i, step_data in enumerate(episode_data):
                # 处理 Action 缺失问题
                if "action" in step_data:
                    current_action = step_data["action"]
                    last_valid_action = current_action.copy()
                else:
                    if last_valid_action is None:
                        # 万一第一帧就没 action，兜底填 0
                        last_valid_action = np.zeros(22, dtype=np.float32)
                    current_action = last_valid_action
                    print(f"\n[Warning] 文件 {pkl_path.name} 第 {i} 帧缺失 Action，已补全。")
                
                # 构建 LeRobot 帧
                frame = {
                    "observation.state": torch.from_numpy(step_data["qpos"]).float(),
                    "action": torch.from_numpy(current_action).float(),
                    "observation.state_velocity": torch.from_numpy(step_data["qvel"]).float(),
                    "observation.tactile": torch.from_numpy(step_data["tactile_taxel_continuous"]).float(),
                    "observation.fsr": torch.from_numpy(step_data["tactile_fsr"]).float(),
                    # "cube_pos": torch.from_numpy(step_data["cube_pos"]).float(),
                    # "observation.hand_pc": torch.from_numpy(step_data["hand_pc"]).float(),
                    "observation.sparse_pc": torch.from_numpy(step_data["sparse_pc"]).float(), 
                    "task": "blind_grasping",
                }
                
                dataset.add_frame(frame)
            
            # 完成一集后保存
            dataset.save_episode()
            
        except Exception as e:
            print(f"处理文件 {pkl_path.name} 时出错: {e}")
            import traceback
            traceback.print_exc()
            dataset.clear_episode_buffer() 

    print(f"\n✅ 转换完成！")
    print(f"📁 数据集位于: {dataset.root}")
    print(f"🎞️ 总计帧数: {dataset.num_frames}")
    print(f"📦 总计 Episode 数: {dataset.num_episodes}")

if __name__ == "__main__":
    transfer()