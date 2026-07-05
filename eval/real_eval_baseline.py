#!/usr/bin/env python3
"""
Real-robot evaluation for DiffusionBaselinePolicy (single checkpoint, single run).

Reads real tactile (32-dim) and FSR (12-dim) sensors, joint positions (22-dim),
estimates velocity via finite difference, runs policy inference, and sends
delta-position commands to the real Xarm + Leap hand.

Usage:
  cd /home/user/Code/FullTacSys
  python -u xiyan_tac_sim/real_eval_baseline.py \
    --ckpt-path ckpt/pretrain_dpbase_v1/checkpoints/060000/pretrained_model \
    --freq 10 --steps 300

Press Space to start execution after hardware initialization.
Press Ctrl+C to stop early.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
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

MULTITAC_DIR = os.path.join(PROJECT_ROOT, "MultiTacLeap")
if MULTITAC_DIR not in sys.path:
    sys.path.insert(0, MULTITAC_DIR)

from utils.real_robot_utils.XarmLeapTactile import realRobot
from lerobot.policies.diffusion_baseline.modeling_diffusion_baseline import DiffusionBaselinePolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig

# =========================================================================
# Constants (same as sim eval)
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


# =========================================================================
# Helpers
# =========================================================================
def load_policy(policy_path, device):
    cfg_path = Path(policy_path) / "config.json"
    if not cfg_path.exists():
        cfg_path = Path(policy_path) / "pretrained_model" / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Cannot find config.json in {policy_path}")

    pt_config = PreTrainedConfig.from_pretrained(cfg_path.parent)
    policy = DiffusionBaselinePolicy.from_pretrained(cfg_path.parent, config=pt_config)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, cfg_path.parent)
    return policy, preprocessor, postprocessor


def wait_for_space():
    """Block until user presses Space (via pynput, no root needed)."""
    from pynput import keyboard
    import threading

    event = threading.Event()

    def on_press(key):
        if key == keyboard.Key.space:
            event.set()
            return False

    print("[Wait] Press SPACE to continue ...")
    with keyboard.Listener(on_press=on_press) as listener:
        event.wait()


# =========================================================================
# Main evaluation loop
# =========================================================================
def run_real_eval(args):
    device = args.device
    dt = 1.0 / args.freq  # desired control period

    # --- Load policy ---
    print(f"[Policy] Loading from {args.ckpt_path}")
    policy, preprocessor, postprocessor = load_policy(args.ckpt_path, device)
    policy.reset()
    print(f"[Policy] Loaded. Device={device}")

    # --- Init real robot ---
    print("[Robot] Initializing hardware ...")
    robot = realRobot(
        hasXarm=args.has_xarm,
        hasLeap=args.has_leap,
        numTwintac=4,
        hasFSR=True,
        visTac=args.vis_tac,
    )

    # --- Wait for user ---
    wait_for_space()

    # --- Read initial state ---
    prev_qpos = robot.get_dof().copy()
    current_motor_target = prev_qpos.copy()
    prev_time = time.time()

    # --- Records ---
    records = {
        "qpos": [],
        "qvel_est": [],
        "tactile": [],
        "fsr": [],
        "action_raw": [],
        "motor_target": [],
        "timestamps": [],
    }

    t_start = time.time()
    step_by_step = args.step_by_step
    if step_by_step:
        print(f"[Eval] Running {args.steps} steps in STEP-BY-STEP mode (press Space each step)")
    else:
        print(f"[Eval] Running {args.steps} steps @ {args.freq} Hz (dt={dt:.4f}s)")

    try:
        with torch.inference_mode():
            for step in range(args.steps):
                t_loop_start = time.time()

                # 1) Read sensors
                tac_value, fsr_value = robot.get_sensor_value()  # (32,), (12,)

                # 2) Read joint positions
                qpos = robot.get_dof()  # (22,)

                # 3) Estimate velocity via finite difference
                now = time.time()
                actual_dt = now - prev_time
                if actual_dt > 0:
                    qvel_est = (qpos - prev_qpos) / actual_dt
                else:
                    qvel_est = np.zeros(22)
                prev_qpos = qpos.copy()
                prev_time = now

                # 4) Build observation
                obs = {
                    "observation.state": torch.from_numpy(qpos).float().to(device).unsqueeze(0),
                    "observation.state_velocity": torch.from_numpy(qvel_est).float().to(device).unsqueeze(0),
                    "observation.tactile": torch.from_numpy(tac_value).float().to(device).unsqueeze(0),
                    "observation.fsr": torch.from_numpy(fsr_value).float().to(device).unsqueeze(0),
                }

                # 5) Policy inference
                action = policy.select_action(preprocessor(obs))
                action = postprocessor(action)
                action_np = action.squeeze(0).cpu().numpy()  # (22,)

                # 6) Delta control with EMA smoothing
                raw_target = np.clip(
                    current_motor_target + action_np * ACTION_SCALE,
                    LOWERS, UPPERS,
                )
                current_motor_target = EMA_ALPHA * raw_target + (1 - EMA_ALPHA) * current_motor_target
                current_motor_target = np.clip(current_motor_target, LOWERS, UPPERS)

                # 7) Send command
                robot.set_dof(current_motor_target)

                # 8) Record
                records["qpos"].append(qpos.copy())
                records["qvel_est"].append(qvel_est.copy())
                records["tactile"].append(tac_value.copy())
                records["fsr"].append(fsr_value.copy())
                records["action_raw"].append(action_np.copy())
                records["motor_target"].append(current_motor_target.copy())
                records["timestamps"].append(now - t_start)

                # 9) Print progress
                if (step + 1) % 10 == 0 or step == 0:
                    elapsed = time.time() - t_start
                    print(f"  step {step+1:4d}/{args.steps}  "
                          f"dt={actual_dt*1000:.1f}ms  "
                          f"elapsed={elapsed:.1f}s")

                # 10) Rate limiting or step-by-step
                if step_by_step:
                    print(f"    [Step {step+1}] done. Press SPACE for next step ...")
                    wait_for_space()
                else:
                    t_loop_end = time.time()
                    sleep_time = dt - (t_loop_end - t_loop_start)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

    except KeyboardInterrupt:
        print(f"\n[Stop] Interrupted at step {step+1}")

    total_time = time.time() - t_start
    actual_steps = len(records["qpos"])
    print(f"[Done] {actual_steps} steps in {total_time:.2f}s "
          f"(avg {actual_steps/total_time:.1f} Hz)")

    # --- Save ---
    if args.out_path:
        out_path = Path(args.out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        np_records = {k: np.array(v) for k, v in records.items()}
        np.savez_compressed(str(out_path), **np_records)
        print(f"[Save] {out_path}  ({actual_steps} steps)")

        # Also save a small summary JSON next to the npz
        summary = {
            "ckpt_path": str(args.ckpt_path),
            "freq": args.freq,
            "steps_requested": args.steps,
            "steps_actual": actual_steps,
            "total_time_s": round(total_time, 3),
            "avg_hz": round(actual_steps / total_time, 2) if total_time > 0 else 0,
        }
        summary_path = out_path.with_suffix(".json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Save] {summary_path}")


def get_args():
    p = argparse.ArgumentParser(
        description="Real-robot eval: single ckpt, single run, adjustable freq")
    p.add_argument("--ckpt-path", type=str, required=True,
                   help="Path to pretrained_model dir (containing config.json)")
    p.add_argument("--out-path", type=str, default=None,
                   help="Output .npz path (e.g. results/real_eval/run_001.npz)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--freq", type=float, default=10.0,
                   help="Control frequency in Hz (default: 10)")
    p.add_argument("--steps", type=int, default=300,
                   help="Number of control steps to run")
    p.add_argument("--has-xarm", action="store_true", default=True,
                   help="Enable Xarm (default: True)")
    p.add_argument("--no-xarm", dest="has_xarm", action="store_false",
                   help="Disable Xarm")
    p.add_argument("--step-by-step", action="store_true", default=False,
                   help="Wait for Space key press before each step")
    p.add_argument("--has-leap", action="store_true", default=True,
                   help="Enable Leap hand (default: True)")
    p.add_argument("--no-leap", dest="has_leap", action="store_false",
                   help="Disable Leap hand")
    p.add_argument("--vis-tac", action="store_true", default=False,
                   help="Enable tactile visualization")
    return p.parse_args()


def main():
    args = get_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    run_real_eval(args)


if __name__ == "__main__":
    main()
