#!/usr/bin/env python3
"""
将 LeRobot 数据集中 observation.tactile 的连续值二值化为 0/1。

使用与仿真一致的 force_threshold（默认 0.0005）进行阈值化：
  tactile_binary = (tactile > threshold).astype(float32)

用法：
    python scripts/binarize_tactile_dataset.py \
        --src datasets/CalibrateTac_10obj \
        --dst datasets/CalibrateTac_10obj_Binary \
        --threshold 0.0005 \
        [--workers 8]
"""

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa


TACTILE_KEY = "observation.tactile"
THRESHOLD = 0.0005


def process_parquet(args):
    """Read a parquet file, binarize tactile, write to destination."""
    src_file, dst_file, threshold = args
    table = pq.read_table(src_file)

    # Binarize the tactile column
    if TACTILE_KEY in table.schema.names:
        tac_col = table.column(TACTILE_KEY).to_pylist()
        tac_array = np.array(tac_col, dtype=np.float32)          # (N, 32)
        binary = (tac_array > threshold).astype(np.float32)

        # Reconstruct as FixedSizeListArray to match original schema
        flat = pa.array(binary.ravel().tolist(), type=pa.float32())
        new_col = pa.FixedSizeListArray.from_arrays(flat, list_size=binary.shape[1])

        # Replace column in table, preserving schema metadata
        col_idx = table.schema.get_field_index(TACTILE_KEY)
        new_fields = []
        for i in range(table.num_columns):
            if i == col_idx:
                new_fields.append(new_col)
            else:
                new_fields.append(table.column(i))
        table = pa.table(
            dict(zip(table.schema.names, new_fields)),
            schema=table.schema,  # preserve metadata (huggingface info)
        )
    else:
        print(f"  [WARN] {src_file} has no '{TACTILE_KEY}' column")

    os.makedirs(dst_file.parent, exist_ok=True)
    pq.write_table(table, dst_file, compression="snappy")
    return str(dst_file)


def collect_parquet_files(data_dir: Path) -> list[Path]:
    """Collect all parquet files in the data directory tree."""
    return sorted(data_dir.rglob("*.parquet"))


def compute_tactile_stats(data_dir: Path, threshold: float) -> dict:
    """Scan all parquet files and compute new stats for binarized tactile."""
    all_values = []
    parquet_files = collect_parquet_files(data_dir)

    for pf in parquet_files:
        table = pq.read_table(pf, columns=[TACTILE_KEY])
        vals = np.array(table.column(TACTILE_KEY).to_pylist(), dtype=np.float64).ravel()
        all_values.append(vals)

    merged = np.concatenate(all_values, axis=0)
    # merged is already 0/1 after binarization

    if merged.ndim == 1:
        merged = merged.reshape(-1, 1)
    last_dim = merged.shape[-1]
    flat = merged.reshape(-1, last_dim)

    stats = {
        "min": flat.min(axis=0).tolist(),
        "max": flat.max(axis=0).tolist(),
        "mean": flat.mean(axis=0).tolist(),
        "std": flat.std(axis=0, ddof=0).tolist(),
        "count": [flat.shape[0]],
        "q01": np.percentile(flat, 1, axis=0).tolist(),
        "q10": np.percentile(flat, 10, axis=0).tolist(),
        "q50": np.percentile(flat, 50, axis=0).tolist(),
        "q90": np.percentile(flat, 90, axis=0).tolist(),
        "q99": np.percentile(flat, 99, axis=0).tolist(),
    }

    print(f"\n[Tactile Stats After Binarization (threshold={threshold})]")
    print(f"  min: {stats['min']}")
    print(f"  max: {stats['max']}")
    print(f"  mean: {stats['mean']}")
    print(f"  ratio of 1s: {flat.mean():.4f}")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Binarize observation.tactile in a LeRobot dataset"
    )
    parser.add_argument("--src", type=Path, required=True,
                        help="源数据集路径 (如 datasets/CalibrateTac_10obj)")
    parser.add_argument("--dst", type=Path, required=True,
                        help="输出数据集路径 (如 datasets/CalibrateTac_10obj_Binary)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"二值化阈值 (默认: {THRESHOLD})")
    parser.add_argument("--workers", type=int, default=8,
                        help="并行处理进程数")
    args = parser.parse_args()

    src: Path = args.src
    dst: Path = args.dst
    threshold: float = args.threshold

    if not src.exists():
        raise FileNotFoundError(f"源数据集不存在: {src}")
    if dst.exists():
        raise FileExistsError(f"目标路径已存在，请先删除或换一个路径: {dst}")

    t_start = time.time()

    # ---------- 1. 复制 meta 目录 ----------
    print("复制 meta 目录...")
    dst_meta = dst / "meta"
    shutil.copytree(src / "meta", dst_meta)

    # ---------- 2. 并行处理所有 data parquet 文件 ----------
    print(f"收集 data parquet 文件...")
    src_data = src / "data"
    parquet_files = collect_parquet_files(src_data)
    print(f"找到 {len(parquet_files)} 个 parquet 文件，开始二值化 (threshold={threshold})...")

    tasks = []
    for pf in parquet_files:
        rel_path = pf.relative_to(src_data)
        dst_file = dst / "data" / rel_path
        tasks.append((pf, dst_file, threshold))

    processed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_parquet, t): t for t in tasks}
        for future in as_completed(futures):
            t = futures[future]
            try:
                result = future.result()
                processed += 1
                if processed % 20 == 0 or processed == len(tasks):
                    print(f"  [{processed}/{len(tasks)}] {result}")
            except Exception as e:
                print(f"  [ERROR] {t[0]}: {e}")

    print(f"\n二值化完成，共处理 {processed} 个文件 ({time.time()-t_start:.1f}s)")

    # ---------- 3. 更新 stats.json ----------
    print("更新 stats.json 中的 tactile 统计...")
    stats_path = dst_meta / "stats.json"
    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)

        if TACTILE_KEY in stats:
            new_tactile_stats = compute_tactile_stats(dst / "data", threshold)
            stats[TACTILE_KEY] = new_tactile_stats
            print(f"  已更新 '{TACTILE_KEY}' 的统计信息")

        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
    else:
        print(f"  [WARN] stats.json 不存在于 {stats_path}")

    # ---------- 4. 更新 info.json 中的 data_files_size_in_mb ----------
    info_path = dst_meta / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        # 二值化后数据量基本不变，保留原值
        with open(info_path, "w") as f:
            json.dump(info, f, indent=4)

    print(f"\n✅ 完成! 输出数据集: {dst}")
    print(f"   用时: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
