# FullTacSys: 基于触觉感知的盲抓取系统

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)

基于 **触觉感知（Tactile Sensing）** 的 **盲抓取（Blind Grasping）** 机器人学习系统，使用 **Leap Hand 灵巧手 + xArm6 机械臂** 与 MuJoCo 物理仿真。本仓库提供：

- 🦾 **MuJoCo MJX 仿真环境**：涵盖灵巧操作与运动控制任务（基于 [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) 扩展）
- 🖐️ **触觉仿真引擎**：基于 RBF 插值的 FSR（力敏电阻）与 Taxel（触觉单元）计算
- 📊 **数据处理与评估脚本**：支持 LeRobot 格式数据集构建与批量策略评估
- 🧪 **策略评估工具**：批量 checkpoint 测试与结果可视化

---

## 📁 项目结构

```
opensource_code/
├── fulltac_sys/                   # 核心 Python 包
│   ├── __init__.py                #   包元信息（版本 1.0.0）
│   ├── env/                       #   MuJoCo MJX 环境
│   │   ├── gait.py                #     步态相位与摆腿高度工具
│   │   ├── mjx_env.py             #     MJX 环境基类
│   │   ├── registry.py            #     环境注册与加载
│   │   ├── reward.py              #     奖励容差函数（JAX 实现）
│   │   ├── wrapper.py             #     Brax 训练封装
│   │   ├── wrapper_torch.py       #     Torch / RSL-RL 桥接
│   │   ├── dm_control_suite/      #     经典 DM Control 任务
│   │   ├── locomotion/            #     运动控制任务（Go1, Spot, H1, G1 等）
│   │   ├── manipulation/          #     操作控制任务（ALOHA, Panda, Leap Hand, xArm）
│   │   └── pts/                   #     触觉传感器点位配置
│   └── tactile_sim/               #   触觉仿真引擎
│       ├── rbf.py                 #     RBF 核函数（触觉插值）
│       ├── mapper.py              #     RBF 重导出（向后兼容）
│       ├── hand_model_lite_leap_fsr.py  #  Leap Hand FSR 模型
│       ├── object_model_new.py    #     物体网格模型
│       ├── models.py / models_copy.py   #  组合触觉模型
│       ├── rot6d.py               #     6D 旋转表示
│       ├── shadow_hand.py         #     Shadow Hand 模型
│       ├── config.py              #     配置加载器
│       ├── config/                #     触觉仿真 JSON 配置
│       └── urdf/                  #     仿真用 URDF 模型与网格
├── configs/                       # 全局触觉配置文件
├── scripts/                       # 数据处理与可视化脚本
├── eval/                          # 策略评估脚本
├── tools/                         # 工具与分析脚本
├── urdf/                          # 机器人 URDF 模型与碰撞/视觉网格
├── lerobot_transfer.py            # 原始 pkl → LeRobot 数据集转换
├── models_copy.py                 # 高层触觉模型封装
├── paper_architectures.tex        # 论文架构图（LaTeX）
├── requirements.txt               # Python 依赖
├── setup.py                       # 包安装脚本
├── tests/                         # 冒烟测试
│   ├── test_imports.py            #   导入验证
│   ├── test_configs.py            #   配置文件校验
│   ├── test_gait.py               #   步态模块测试
│   ├── test_reward.py             #   奖励函数测试
│   └── test_tactile_sim.py        #   触觉仿真测试
└── README.md / README_CN.md       # 文档（英文/中文）
```

---

## 🚀 安装

### 环境要求

- Python >= 3.9
- CUDA 兼容 GPU（推荐，训练/评估需要）
- [MuJoCo](https://mujoco.org/) >= 3.0

### 方式一：作为 Python 包安装

```bash
# 克隆仓库
git clone https://github.com/your-org/FullTacSys.git
cd FullTacSys

# 安装 fulltac_sys 包
pip install -e .

# 安装 LeRobot 支持（可选）
pip install -e ".[lerobot]"

# 安装开发依赖（可选）
pip install -e ".[dev]"
```

### 方式二：手动配置环境

```bash
# 创建 conda 环境
conda create -n fulltac python=3.10
conda activate fulltac

# 安装 PyTorch（根据 CUDA 版本调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装 LeRobot（用于数据集与训练）
git clone https://github.com/huggingface/lerobot.git
pip install -e lerobot/

# 安装 FullTacSys 依赖
pip install -r requirements.txt
```

---

## 🧪 快速测试

安装完成后，运行冒烟测试验证：

```bash
# 运行所有测试
cd tests && python run_all.py

# 或单独运行
python tests/test_imports.py      # 导入验证
python tests/test_configs.py      # 配置文件校验
python tests/test_gait.py         # 步态模块测试
python tests/test_reward.py       # 奖励函数测试
python tests/test_tactile_sim.py  # 触觉仿真测试
```

---

## 📖 使用说明

### 1. 加载 MuJoCo 环境

```python
from fulltac_sys.env import registry
from fulltac_sys.env.manipulation.xarm_leap_hand.pick_lift import PickLift

# 注册并加载环境
env = registry.load("PickLift")
config = registry.get_default_config("PickLift")
```

### 2. 触觉仿真

```python
from fulltac_sys.tactile_sim.rbf import RBF
import torch

# 初始化 RBF 核
rbf = RBF(sigma=1.0, alpha=1000)

# 计算距离对应的核权重
distances = torch.tensor([0.0, 0.5, 1.0, 2.0])
weights = rbf.kernal(distances)
```

### 3. 高层触觉模型

```python
from models_copy import models

# 初始化触觉模型
hand_model = models(
    hand_file_path="path/to/leap_hand_tactile.xml",
    hand_mesh_path="path/to/meshes/",
    object_root_path="path/to/meshes/",
    device="cuda"
)
hand_model.setup_models("pts/leappts-4000.txt", "pts/leapfsr-4000.txt", "pts/leaptaxel-4000.txt")
hand_model.set_object("dex_cube.obj")

# 仿真中获取触觉读数
fsr_vec, taxel_vec = hand_model.cal_tactile_info(hand_state, object_state, all_link_states)
```

### 4. 运行策略评估

```bash
# 单策略评估
python eval/eval_policy.py --config eval/eval_config.yaml

# 批量 checkpoint 评估
python eval/ckpt_batch_eval_pose.py

# 结果热力图可视化
python scripts/eval_results_heatmap.py --results-dir results --height-thresh 0.05
```

### 5. 数据转换

将原始 pkl episode 转换为 LeRobot 格式：

```bash
python lerobot_transfer.py
```

---

## 📦 依赖说明

本项目基于以下开源项目构建：

| 依赖 | 说明 | 安装方式 |
|---|---|---|
| [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) | MJX 环境框架 | 已 fork 至 `fulltac_sys/env` |
| [LeRobot](https://github.com/huggingface/lerobot) | 机器人学习框架 | `pip install -e lerobot/` |
| [PointNet++](https://github.com/yanx27/Pointnet_Pointnet2_pytorch) | 点云处理 | 单独安装 |
| [MuJoCo](https://mujoco.org/) | 物理仿真引擎 | `pip install mujoco` |
| [Brax](https://github.com/google/brax) | JAX 物理与强化学习 | `pip install brax` |
| [dm_control](https://github.com/google-deepmind/dm_control) | DeepMind 控制套件 | `pip install dm_control` |

---

## 📄 许可证

本项目使用 Apache License 2.0 许可证。详见 [LICENSE](LICENSE) 文件。

`fulltac_sys/env/` 中的环境代码源自 Google DeepMind 的 [mujoco_playground](https://github.com/google-deepmind/mujoco_playground)，同样采用 Apache 2.0 许可证。

---

## 📝 引用

如果您在研究中使用了本代码，请引用：

```bibtex
@software{fulltacsys2025,
  author = {FullTacSys Team},
  title = {FullTacSys: Blind Grasping with Tactile Sensing},
  year = {2025},
  url = {https://github.com/your-org/FullTacSys}
}
```

---

## 🤝 贡献指南

欢迎贡献！请通过 Issue 和 Pull Request 参与。

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 运行测试 (`cd tests && python run_all.py`)
4. 提交更改
5. 推送到分支并发起 Pull Request
