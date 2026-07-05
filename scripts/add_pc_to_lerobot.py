#!/usr/bin/env python3
"""
为已有的 LeRobot 数据集（parquet）添加点云特征。

流程：
  1. 读取已有的 LeRobot 数据集（meta/info.json 获取特征定义）
  2. 从新的 pkl 文件中读取点云数据（按处理顺序与 parquet 的 episode_index 对齐）
  3. 创建新的 LeRobot 数据集，包含原特征 + 点云特征

用法：
  # 自动探测点云 key 名称和形状
  python scripts/add_pc_to_lerobot.py \\
      --src-dataset /path/to/existing_lerobot \\
      --pkl-root /path/to/new_pkls \\
      --out-dir /path/to/output_lerobot \\
      --pc-key hand_pc

  # 显式指定点云形状
  python scripts/add_pc_to_lerobot.py \\
      --src-dataset /path/to/existing_lerobot \\
      --pkl-root /path/to/new_pkls \\
      --out-dir /path/to/output_lerobot \\
      --pc-key hand_pc --pc-shape 1355,7
"""

import argparse
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

# ── Path setup for LeRobot ──────────────────────────────────────────────
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
LEROBOT_SRC = os.path.join(PROJECT_ROOT, "lerobot", "src")
if LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_pkl_episodes(pkl_root: Path, objects, pc_key: str) -> dict:
    """Load all new pkl files and extract point clouds.

    Returns {episode_index_in_parquet: [pc_per_frame, ...]}.
    The episode order matches the original conversion script's iteration:
    objects in given order → episodes sorted by number within each object.
    """
    episodes_pc = {}
    ep_idx = 0

    for obj_name in objects:
        obj_dir = pkl_root / obj_name
        if not obj_dir.is_dir():
            print(f"  [Skip] {obj_name}: not found in {pkl_root}")
            continue

        ep_files = sorted(
            [f for f in obj_dir.iterdir() if f.name.startswith("episode_") and f.suffix == ".pkl"],
            key=lambda x: int(x.stem.split("_")[1]),
        )
        if not ep_files:
            print(f"  [Skip] {obj_name}: no pkl files")
            continue

        for ep_path in ep_files:
            with open(ep_path, "rb") as f:
                episode_data = pickle.load(f)

            pcs = []
            for step in episode_data:
                val = np.asarray(step.get(pc_key, np.zeros((1,))), dtype=np.float32)
                pcs.append(val)
            episodes_pc[ep_idx] = pcs
            ep_idx += 1

    print(f"  Loaded {len(episodes_pc)} episodes with point cloud (key='{pc_key}')")
    return episodes_pc


def main():
    parser = argparse.ArgumentParser(
        description="Add point cloud feature to an existing LeRobot dataset"
    )
    parser.add_argument("--src-dataset", type=str, required=True,
                        help="Path to existing LeRobot dataset (the one with parquet files)")
    parser.add_argument("--pkl-root", type=str, required=True,
                        help="Root dir containing per-object pkl dirs with point cloud data")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="Output LeRobot dataset path")
    parser.add_argument("--pc-key", type=str, required=True,
                        help="Key name in pkl for point cloud, e.g. 'hand_pc'")
    parser.add_argument("--pc-shape", type=str, default=None,
                        help="Point cloud shape, e.g. '1355,7' (auto-detect if omitted)")
    parser.add_argument("--objects", type=str, nargs="+", default=None,
                        help="Object names in iteration order (default: auto-detect from src meta)")
    args = parser.parse_args()

    src_root = Path(args.src_dataset)
    pkl_root = Path(args.pkl_root)
    out_root = Path(args.out_root)

    # ── 1. Read source dataset info ────────────────────────────────────
    meta_dir = src_root / "meta"
    with open(meta_dir / "info.json") as f:
        src_info = json.load(f)

    src_features = dict(src_info["features"])
    print(f"[Source] {src_root}")
    print(f"  Episodes: {src_info['total_episodes']}")
    print(f"  Frames:   {src_info['total_frames']}")
    print(f"  Features: {list(src_features.keys())}")
    print()

    # ── 2. Determine point cloud shape ─────────────────────────────────
    pc_shape = None
    if args.pc_shape is not None:
        pc_shape = tuple(int(s) for s in args.pc_shape.split(","))
    else:
        # Auto-detect from first pkl
        objects = args.objects or sorted(
            [d.name for d in pkl_root.iterdir() if d.is_dir()]
        )
        for obj in objects:
            obj_dir = pkl_root / obj
            if not obj_dir.is_dir():
                continue
            ep_files = sorted(obj_dir.glob("episode_*.pkl"))
            if not ep_files:
                continue
            with open(ep_files[0], "rb") as f:
                ep_data = pickle.load(f)
            sample = np.asarray(ep_data[0].get(args.pc_key, None))
            if sample is not None:
                pc_shape = sample.shape
                print(f"[Auto] Detected {args.pc_key} shape: {pc_shape}")
                break
        if pc_shape is None:
            print(f"[Error] Cannot detect shape for key '{args.pc_key}'")
            sys.exit(1)

    # ── 3. Build output features ───────────────────────────────────────
    out_features = dict(src_features)
    pc_feat_name = f"observation.{args.pc_key}"
    out_features[pc_feat_name] = {
        "dtype": "float32",
        "shape": list(pc_shape),
        "names": [f"dim_{i}" for i in range(pc_shape[-1])],
    }
    print(f"[Feature] Adding: {pc_feat_name} with shape {pc_shape}")

    # ── 4. Determine object order (for pkl loading) ────────────────────
    objects = args.objects
    if objects is None:
        # Try to infer from src dataset's data ordering:
        # read the first few rows' episode_index boundaries
        data_dir = src_root / "data"
        parquet_files = sorted(data_dir.rglob("*.parquet"))
        if parquet_files:
            table = pq.read_table(str(parquet_files[0]), columns=["episode_index"])
            first_ep = table.column("episode_index")[0].as_py()
        # Fallback: use pkl dir order
        objects = sorted([d.name for d in pkl_root.iterdir() if d.is_dir()])
    print(f"[Objects] {objects}")
    print()

    # ── 5. Load all point clouds from new pkls ─────────────────────────
    print("[Loading] Point clouds from pkls...")
    episodes_pc = load_pkl_episodes(pkl_root, objects, args.pc_key)

    # ── 6. Create output dataset ───────────────────────────────────────
    if out_root.exists():
        print(f"[Clean] Removing existing: {out_root}")
        shutil.rmtree(out_root)

    print(f"[Create] New dataset at {out_root}")
    dataset = LeRobotDataset.create(
        repo_id=src_info.get("repo_id", f"WoodRoof/{out_root.name}"),
        fps=src_info["fps"],
        root=out_root,
        robot_type=src_info.get("robot_type", "xarm6_leap"),
        features=out_features,
        use_videos=False,
    )

    # ── 7. Read source parquet + merge point cloud, write new dataset ──
    data_dir = src_root / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    print(f"[Merge] Processing {len(parquet_files)} parquet files...")

    total_frames = 0
    total_episodes = 0

    for pq_file in parquet_files:
        table = pq.read_table(str(pq_file))
        n = table.num_rows
        ep_col = table.column("episode_index")
        frame_col = table.column("frame_index")

        # Build frame index for fast lookup within each episode
        # Group rows by episode
        row_start = 0
        for i in range(n):
            current_ep = ep_col[i].as_py()
            next_ep = ep_col[i + 1].as_py() if i + 1 < n else None

            if next_ep is not None and next_ep == current_ep:
                continue

            # End of this episode: rows [row_start, i] belong to ep=current_ep
            ep_id = current_ep
            frame_start = frame_col[row_start].as_py()
            frame_end = frame_col[i].as_py()
            n_frames = i - row_start + 1

            pc_frames = episodes_pc.get(ep_id, None)
            if pc_frames is None:
                print(f"  [Warn] Episode {ep_id} not found in pkl data, skipping")
                row_start = i + 1
                continue

            if len(pc_frames) != n_frames:
                print(f"  [Warn] Episode {ep_id}: parquet has {n_frames} frames, "
                      f"pkl has {len(pc_frames)}. Truncating.")
                pc_frames = pc_frames[:n_frames]

            for j in range(row_start, i + 1):
                frame_idx = j - row_start
                # Build frame dict from parquet row
                row = table.slice(j, 1)
                frame = {}
                for feat_name in src_features:
                    arr = row.column(feat_name)[0].as_py()
                    frame[feat_name] = torch.from_numpy(np.asarray(arr)).float()

                # Add point cloud
                pc_data = np.asarray(pc_frames[frame_idx], dtype=np.float32)
                frame[pc_feat_name] = torch.from_numpy(pc_data).float()

                # Add scalar fields
                frame["task"] = "blind_grasping"

                dataset.add_frame(frame)

            dataset.save_episode()
            total_episodes += 1
            total_frames += n_frames

            row_start = i + 1

        print(f"  {pq_file.name}: {n} rows, {total_episodes} episodes so far")

    print()
    print(f"✅ Done!")
    print(f"   Episodes: {total_episodes}")
    print(f"   Frames:   {total_frames}")
    print(f"   Output:   {out_root}")
    print(f"   New feature: {pc_feat_name} shape={pc_shape}")


if __name__ == "__main__":
    main()
