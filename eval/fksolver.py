import json
import torch
import numpy as np
import mujoco

# ================= 传感器映射法则 (固化配置) =================
LINK_MAP = {
    "fingertip": "if_ds", "dip": "if_md", "pip": "if_px", "mcp_joint": "if_bs",
    "fingertip_2": "mf_ds", "dip_2": "mf_md", "pip_2": "mf_px", "mcp_joint_2": "mf_bs",
    "fingertip_3": "rf_ds", "dip_3": "rf_md", "pip_3": "rf_px", "mcp_joint_3": "rf_bs",
    "thumb_fingertip": "th_ds", "thumb_dip": "th_px", "thumb_pip": "th_bs", "thumb_temp_base": "th_mp",
    "palm_lower": "palm",
}

# ================= 1. 底层 FK 求解器 (只负责物理计算) =================
class LeapHandFKSolver:
    def __init__(self, xml_path, sensor_configs):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.sensor_configs = sensor_configs
        self.num_sensors = len(sensor_configs)
        
        for cfg in self.sensor_configs:
            cfg["body_id"] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cfg["body_name"])

    def compute_tactile_4d(self, qpos_numpy, force_numpy):
        self.data.qpos[:22] = qpos_numpy[:22]
        mujoco.mj_kinematics(self.model, self.data)
        
        frame_sparse_pc = np.zeros((self.num_sensors, 4), dtype=np.float32)
        
        for j, cfg in enumerate(self.sensor_configs):
            b_id = cfg["body_id"]
            if b_id == -1: 
                continue
            pos = self.data.xpos[b_id] + self.data.xmat[b_id].reshape(3, 3) @ cfg["local_pos"]
            
            if cfg["type"] == "fsr":
                normal = -(self.data.xmat[b_id].reshape(3, 3) @ cfg["local_normal"])
                pos = pos + normal * 0.0015
                
            frame_sparse_pc[j, 0:3] = pos
            frame_sparse_pc[j, 3] = force_numpy[j]
            
        return torch.tensor(frame_sparse_pc, dtype=torch.float32).unsqueeze(0) # [1, 44, 4]


# ================= 2. 顶层环境观测管理器 (负责与网络交互) =================
class TactileObservationManager:
    """
    IL 评估专用观测管理器。
    负责：文件读取、FK计算、数据清洗、时序窗口维护。
    """
    def __init__(self, xml_path, hand_pt_path, taxel_path, fsr_path, max_seq_len=16, device="cuda"):
        print("🚀 初始化 Tactile Observation Manager...")
        self.max_seq_len = max_seq_len
        self.device = device
        self.history_buffer = []
        
        # 1. 内部加载严格的物理配置
        sensor_configs = self._load_strict_configs(hand_pt_path, taxel_path, fsr_path)
        
        # 2. 实例化物理求解引擎
        self.fk_solver = LeapHandFKSolver(xml_path, sensor_configs)

    def _load_strict_configs(self, hand_pt_path, taxel_path, fsr_path):
        with open(hand_pt_path, 'r') as f: hand_pts = json.loads(f.read())
        with open(taxel_path, 'r') as f: taxel_ranges = json.loads(f.read())
        with open(fsr_path, 'r') as f: fsr_clusters = json.loads(f.read())
        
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

    def reset(self):
        """
        🚨 极其重要：在每个新的 Episode 开始时必须调用，用于清空历史记忆！
        """
        self.history_buffer = []

    def step(self, current_qpos, current_force):
        """
        输入单帧的 numpy 原始数据，直接输出网络可用的完美 Tensor
        """
        # 1. FK 求解得到 [1, 44, 4]
        tactile_4d = self.fk_solver.compute_tactile_4d(current_qpos, current_force)
        
        # 2. 执行预处理防爆甲 (Log 压缩)
        tactile_4d[..., 3] = torch.log1p(tactile_4d[..., 3].abs())
        tactile_4d = torch.clamp(tactile_4d, min=-10.0, max=10.0)
        
        # 🌟 3. 极其关键的维度修补：增加时间维度，变成 [1, 1, 44, 4]
        tactile_4d = tactile_4d.unsqueeze(1)
        
        # 4. 更新滑动窗口 (保持最近的 max_seq_len 帧)
        self.history_buffer.append(tactile_4d)
        if len(self.history_buffer) > self.max_seq_len:
            self.history_buffer.pop(0)
            
        # 5. 沿时间维度拼接，输出形状为 [1, T, 44, 4] (T <= 16)
        network_input = torch.cat(self.history_buffer, dim=1).to(self.device)
        
        return network_input
    


if __name__ == "__main__":
    # --- 1. 评估前的准备 ---
    obs_manager = TactileObservationManager(
        xml_path="scene_mjx.xml",
        hand_pt_path="./pts/leappts-4000.txt",
        taxel_path="./pts/leaptaxel-4000.txt",
        fsr_path="./pts/leapfsr-4000.txt",
        max_seq_len=16,
        device="cuda"
    )

    # --- 2. 闭环 Rollout 循环 ---
    for episode in range(NUM_EPISODES):
        obs = env.reset()
        obs_manager.reset()  # 🚨 每一局开始前清空记忆！
        
        for step in range(MAX_STEPS):
            current_qpos = obs["qpos"][:22] 
            current_force = obs["tactile"]  
            
            # [1, T, 44, 4] 张量
            network_input = obs_manager.step(current_qpos, current_force)
            
            # 丢给策略网络
            with torch.no_grad():
                action = policy(network_input)
                
            obs = env.step(action.cpu().numpy())