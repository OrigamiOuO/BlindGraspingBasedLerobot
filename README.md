# FullTacSys: Blind Grasping with Tactile Sensing

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)

A robot learning system for **blind grasping with tactile sensing**, using **Leap Hand + xArm6** with MuJoCo simulation. This repository provides:

- 🦾 **MuJoCo MJX environments** for dexterous manipulation and locomotion (forked from [mujoco_playground](https://github.com/google-deepmind/mujoco_playground))
- 🖐️ **Tactile simulation engine** for FSR (Force Sensing Resistor) and taxel computation via RBF interpolation
- 📊 **Data processing & evaluation scripts** for LeRobot-format datasets
- 🧪 **Policy evaluation** with batch checkpoint testing and result visualization

---

## 📁 Repository Structure

```
opensource_code/
├── fulltac_sys/                   # Core Python package
│   ├── __init__.py                #   Package metadata (version 1.0.0)
│   ├── env/                       #   MuJoCo MJX environments
│   │   ├── gait.py                #     Gait phase & swing height utilities
│   │   ├── mjx_env.py             #     MJX environment base class
│   │   ├── registry.py            #     Environment registry / loader
│   │   ├── reward.py              #     Reward tolerance functions (JAX)
│   │   ├── wrapper.py             #     Brax training wrappers
│   │   ├── wrapper_torch.py       #     Torch / RSL-RL bridge
│   │   ├── dm_control_suite/      #     Classic DM Control tasks
│   │   ├── locomotion/            #     Locomotion tasks (Go1, Spot, H1, G1, etc.)
│   │   ├── manipulation/          #     Manipulation tasks (ALOHA, Panda, Leap Hand, xArm)
│   │   └── pts/                   #     Tactile sensor point configurations
│   └── tactile_sim/               #   Tactile simulation engine
│       ├── rbf.py                 #     RBF kernel for tactile interpolation
│       ├── mapper.py              #     RBF re-export (backward compat)
│       ├── hand_model_lite_leap_fsr.py  #  Leap Hand FSR model
│       ├── object_model_new.py    #     Object mesh model
│       ├── models.py / models_copy.py   #  Combined tactile models
│       ├── rot6d.py               #     6D rotation representation
│       ├── shadow_hand.py         #     Shadow Hand model
│       ├── config.py              #     Configuration loader
│       ├── config/                #     Tactile sim JSON configs
│       └── urdf/                  #     URDF models & meshes for sim
├── configs/                       # Global tactile configuration files
├── scripts/                       # Data processing & visualization scripts
├── eval/                          # Policy evaluation scripts
├── tools/                         # Utility & analysis tools
├── urdf/                          # Robot URDF models & collision/visual meshes
├── lerobot_transfer.py            # Raw pkl → LeRobot dataset converter
├── models_copy.py                 # High-level tactile model wrapper
├── paper_architectures.tex        # Paper architecture diagrams (LaTeX)
├── requirements.txt               # Python dependencies
├── setup.py                       # Package installation script
├── tests/                         # Smoke tests
│   ├── test_imports.py            #   Import verification
│   ├── test_configs.py            #   Config file validation
│   ├── test_gait.py               #   Gait module tests
│   ├── test_reward.py             #   Reward function tests
│   └── test_tactile_sim.py        #   Tactile simulation tests
└── README.md / README_CN.md       # Documentation
```

---

## 🚀 Installation

### Prerequisites

- Python >= 3.9
- CUDA-compatible GPU (recommended for training/evaluation)
- [MuJoCo](https://mujoco.org/) >= 3.0

### Option 1: Install as a package

```bash
# Clone this repository
git clone https://github.com/your-org/FullTacSys.git
cd FullTacSys

# Install the fulltac_sys package
pip install -e .

# Install with LeRobot support (optional)
pip install -e ".[lerobot]"

# Install dev dependencies (optional)
pip install -e ".[dev]"
```

### Option 2: Manual environment setup

```bash
# Create conda environment
conda create -n fulltac python=3.10
conda activate fulltac

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install LeRobot (for dataset & training)
git clone https://github.com/huggingface/lerobot.git
pip install -e lerobot/

# Install FullTacSys dependencies
pip install -r requirements.txt
```

---

## 🧪 Quick Test

Verify the installation with smoke tests:

```bash
# Run all tests
cd tests && python run_all.py

# Or run individual tests
python tests/test_imports.py
python tests/test_configs.py
python tests/test_gait.py
python tests/test_reward.py
python tests/test_tactile_sim.py
```

---

## 📖 Usage

### 1. Loading MuJoCo Environments

```python
from fulltac_sys.env import registry
from fulltac_sys.env.manipulation.xarm_leap_hand.pick_lift import PickLift

# Register and load an environment
env = registry.load("PickLift")
config = registry.get_default_config("PickLift")
```

### 2. Tactile Simulation

```python
from fulltac_sys.tactile_sim.rbf import RBF
import torch

# Initialize RBF kernel
rbf = RBF(sigma=1.0, alpha=1000)

# Compute kernel weights for distances
distances = torch.tensor([0.0, 0.5, 1.0, 2.0])
weights = rbf.kernal(distances)
```

### 3. High-Level Tactile Model

```python
from models_copy import models

# Initialize the tactile model
hand_model = models(
    hand_file_path="path/to/leap_hand_tactile.xml",
    hand_mesh_path="path/to/meshes/",
    object_root_path="path/to/meshes/",
    device="cuda"
)
hand_model.setup_models("pts/leappts-4000.txt", "pts/leapfsr-4000.txt", "pts/leaptaxel-4000.txt")
hand_model.set_object("dex_cube.obj")

# Get tactile readings during simulation
fsr_vec, taxel_vec = hand_model.cal_tactile_info(hand_state, object_state, all_link_states)
```

### 4. Running Policy Evaluation

```bash
# Single policy evaluation
python eval/eval_policy.py --config eval/eval_config.yaml

# Batch evaluation across checkpoints
python eval/ckpt_batch_eval_pose.py

# Visualize results
python scripts/eval_results_heatmap.py --results-dir results --height-thresh 0.05
```

### 5. Data Conversion

Convert raw pkl episodes to LeRobot format:

```bash
python lerobot_transfer.py
```

---

## 📦 Dependencies

This project builds upon several open-source projects:

| Dependency | Description | Installation |
|---|---|---|
| [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) | MJX environment framework | Forked into `fulltac_sys/env` |
| [LeRobot](https://github.com/huggingface/lerobot) | Robot learning framework | `pip install -e lerobot/` |
| [PointNet++](https://github.com/yanx27/Pointnet_Pointnet2_pytorch) | Point cloud processing | Install separately |
| [MuJoCo](https://mujoco.org/) | Physics simulation | `pip install mujoco` |
| [Brax](https://github.com/google/brax) | JAX-based physics & RL | `pip install brax` |
| [dm_control](https://github.com/google-deepmind/dm_control) | DeepMind control suite | `pip install dm_control` |

---

## 📄 License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

The environment code in `fulltac_sys/env/` is derived from [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) by Google DeepMind, also under Apache 2.0.

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{fulltacsys2025,
  author = {FullTacSys Team},
  title = {FullTacSys: Blind Grasping with Tactile Sensing},
  year = {2025},
  url = {https://github.com/your-org/FullTacSys}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Run the tests (`cd tests && python run_all.py`)
4. Commit your changes
5. Push to the branch and open a Pull Request
