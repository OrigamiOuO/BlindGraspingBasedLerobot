#!/usr/bin/env python3
"""
生成 LeRobot parquet 中 episode_index ↔ 原始 pkl 文件的映射关系。

输出为 JSON，每行记录一个 episode 的对应关系，格式：

    {
        "parquet_file": "data/chunk-000/file-000.parquet",
        "episode_index": 0,
        "object": "Ball",
        "pkl_file": "dataset/Ball/episode_00001.pkl",
        "n_frames": 115
    }

用法：
    python scripts/generate_episode_mapping.py \\
        --parquet-dir datasets/FullTacSys_Rerun_v2/data \\
        --pkl-dir dataset \\
        --output datasets/episode_mapping.json
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


# 物体处理顺序（与 rerun_tactile_to_lerobot.py 中 OBJECT_CONFIGS.keys() 一致）
OBJECT_ORDER = [
    "Ball", "BigEgg", "Box", "Cross", "Cube",
    "CubeBall", "Egg", "H", "Hollow_Cube", "Hour",
]


def main():
    parser = argparse.ArgumentParser(
        description="Map parquet episode_index to original pkl files"
    )
    parser.add_argument("--parquet-dir", type=str, required=True,
                        help="Path to dataset's data/ directory")
    parser.add_argument("--pkl-dir", type=str, required=True,
                        help="Root dir of the original pkl files (e.g. dataset/)")
    parser.add_argument("--output", type=str, default="episode_mapping.json",
                        help="Output JSON path")
    parser.add_argument("--objects", type=str, nargs="+", default=None,
                        help="Object order (default: OBJECT_ORDER)")
    args = parser.parse_args()

    parquet_dir = Path(args.parquet_dir)
    pkl_dir = Path(args.pkl_dir)
    objects = args.objects or OBJECT_ORDER

    # ── 1. Collect all pkl files in order ────────────────────────────
    pkl_ordered = []  # [(object, pkl_path, n_frames)]
    for obj in objects:
        obj_dir = pkl_dir / obj
        if not obj_dir.is_dir():
            print(f"  [Skip] {obj}: not found")
            continue
        ep_files = sorted(
            obj_dir.glob("episode_*.pkl"),
            key=lambda x: int(x.stem.split("_")[1]),
        )
        if not ep_files:
            print(f"  [Skip] {obj}: no pkl files")
            continue
        for epf in ep_files:
            pkl_ordered.append((obj, epf))

    print(f"Total pkl files found: {len(pkl_ordered)}")
    print()

    # ── 2. Read parquet files in order ───────────────────────────────
    pq_files = sorted(parquet_dir.rglob("*.parquet"))
    # Filter out corrupted parquet files
    valid_pq = []
    for pq_path in pq_files:
        try:
            pq.read_metadata(str(pq_path))
            valid_pq.append(pq_path)
        except Exception:
            print(f"  [Skip corrupted] {pq_path.name}")
    pq_files = valid_pq
    print(f"Parquet files: {len(pq_files)} valid")
    print()

    mapping = []
    ep_index = 0  # global episode_index counter

    for pq_path in pq_files:
        table = pq.read_table(str(pq_path), columns=["episode_index", "frame_index"])
        n_rows = table.num_rows
        episodes = table.column("episode_index")
        rel_path = pq_path.relative_to(parquet_dir.parent.parent)

        # Group rows by episode
        row_start = 0
        for i in range(n_rows):
            cur_ep = episodes[i].as_py()
            next_ep = episodes[i + 1].as_py() if i + 1 < n_rows else None

            if next_ep is not None and next_ep == cur_ep:
                continue

            # Episode boundary: rows [row_start, i]
            n_frames = i - row_start + 1

            # Match to pkl in order
            if ep_index < len(pkl_ordered):
                obj_name, pkl_path = pkl_ordered[ep_index]
                entry = {
                    "parquet_file": str(rel_path),
                    "episode_index": ep_index,
                    "object": obj_name,
                    "pkl_file": str(pkl_path),
                    "n_frames": n_frames,
                }
                mapping.append(entry)
            else:
                print(f"  [Warn] No matching pkl for episode {ep_index}")

            ep_index += 1
            row_start = i + 1

    # ── 3. Validate ──────────────────────────────────────────────────
    n_mapped = len(mapping)
    n_pkl = len(pkl_ordered)
    print(f"Mapped: {n_mapped} episodes")
    print(f"PKL total: {n_pkl}")
    if n_mapped != n_pkl:
        print(f"  ⚠️  Mismatch: {n_mapped} mapped vs {n_pkl} pkl files")
    else:
        print(f"  ✅  All episodes matched!")
    print()

    # ── 4. Save ──────────────────────────────────────────────────────
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"Saved: {output_path}")

    # Show sample
    print()
    print("Sample (first 5 entries):")
    for entry in mapping[:5]:
        print(f"  ep={entry['episode_index']:>4}  {entry['object']:12s}  "
              f"{Path(entry['pkl_file']).name}  ({entry['n_frames']} frames)")


if __name__ == "__main__":
    main()
