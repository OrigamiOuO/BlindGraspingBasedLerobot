#!/usr/bin/env python3
"""从 .npz 录制文件中提取机械臂自由度运动轨迹，输出为 CSV。

用法:
  python scripts/extract_arm_dof.py path/to/trial.npz
  python scripts/extract_arm_dof.py path/to/trial.npz -o arm_traj.csv --degrees
  python scripts/extract_arm_dof.py path/to/folder/  # 批量处理目录下所有 npz

选项:
  -o, --output    输出 CSV 路径（单文件时有效），默认同名 .csv
  --degrees       额外输出角度列（默认仅弧度）
  --arm-dof N     机械臂自由度数，默认 6
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np


def extract_arm_csv(npz_path: str, out_path: str, arm_dof: int = 6, degrees: bool = False):
    data = np.load(npz_path)
    qpos = data["qpos"]  # (T, 22)
    arm_qpos = qpos[:, :arm_dof]  # (T, arm_dof)

    headers = [f"step"]
    for i in range(arm_dof):
        headers.append(f"joint_{i}_rad")
    if degrees:
        for i in range(arm_dof):
            headers.append(f"joint_{i}_deg")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for t in range(arm_qpos.shape[0]):
            row = [t]
            row.extend(arm_qpos[t].tolist())
            if degrees:
                row.extend(np.degrees(arm_qpos[t]).tolist())
            writer.writerow(row)

    print(f"[OK] {npz_path} -> {out_path}  ({arm_qpos.shape[0]} steps, {arm_dof} DOF)")


def main():
    parser = argparse.ArgumentParser(description="从 npz 提取机械臂 DOF 轨迹为 CSV")
    parser.add_argument("input", help=".npz 文件或包含 npz 的目录")
    parser.add_argument("-o", "--output", default=None, help="输出 CSV 路径（单文件时有效）")
    parser.add_argument("--degrees", action="store_true", help="额外输出角度列")
    parser.add_argument("--arm-dof", type=int, default=6, help="机械臂自由度数 (默认 6)")
    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_file():
        npz_files = [input_path]
    elif input_path.is_dir():
        npz_files = sorted(input_path.glob("*.npz"))
        if not npz_files:
            print(f"目录中未找到 .npz 文件: {input_path}", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"路径不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    for npz_file in npz_files:
        if args.output and len(npz_files) == 1:
            out = args.output
        else:
            out = str(npz_file.with_suffix(".csv"))
        extract_arm_csv(str(npz_file), out, arm_dof=args.arm_dof, degrees=args.degrees)


if __name__ == "__main__":
    main()
