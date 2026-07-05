"""Smoke test: verify config files are valid JSON and contain expected keys."""

import json
import os

# Determine the project root directory (works with both direct run and exec)
try:
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    _PROJECT_ROOT = os.getcwd()

CONFIG_DIR = os.path.join(_PROJECT_ROOT, "configs")
TACTILE_CONFIG_DIR = os.path.join(_PROJECT_ROOT, "fulltac_sys", "tactile_sim", "config")


def _load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def test_configs_valid_json():
    """Test that all config JSON files are valid."""
    for cfg_dir in [CONFIG_DIR, TACTILE_CONFIG_DIR]:
        if not os.path.isdir(cfg_dir):
            continue
        for fname in os.listdir(cfg_dir):
            if fname.endswith(".json"):
                cfg = _load_json(os.path.join(cfg_dir, fname))
                assert isinstance(cfg, dict), f"{fname} is not a dict"


def test_tactile_sim_config_keys():
    """Test that tactile sim configs have expected keys."""
    expected_keys = [
        "contact_threshold", "penetration_threshold",
        "force_threshold", "rbf_alpha"
    ]
    for fname in os.listdir(TACTILE_CONFIG_DIR):
        if fname.endswith(".json"):
            cfg = _load_json(os.path.join(TACTILE_CONFIG_DIR, fname))
            for key in expected_keys:
                assert key in cfg, f"Missing key '{key}' in {fname}"


if __name__ == "__main__":
    test_configs_valid_json()
    test_tactile_sim_config_keys()
    print("✅ All config tests passed!")
