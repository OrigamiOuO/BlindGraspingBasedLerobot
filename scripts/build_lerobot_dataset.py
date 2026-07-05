#!/usr/bin/env python3
"""
将 dataset/{Object}/episode_*.pkl 转换为 LeRobot v3.0 格式数据集。

输出目录结构:
  <output_dir>/
    data/chunk-{chunk:03d}/file-{file:03d}.parquet   # 帧数据
    meta/info.json                                    # 数据集元数据
    meta/tasks.parquet                                # 任务索引映射
    meta/episodes/chunk-000/file-000.parquet          # episode 元数据 + 统计
    meta/stats.json                                   # 全局统计

用法:
  python scripts/build_lerobot_dataset.py
  python scripts/build_lerobot_dataset.py --src-root dataset --output-dir datasets/FullTacSys_LeRobot
  python scripts/build_lerobot_dataset.py --objects Ball Box --episodes-per-file 50
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ===================== 默认对象列表（按字母顺序）=====================
OBJECTS = ["Ball", "BigEgg", "Box", "Cross", "Cube", "CubeBall", "Egg", "H", "Hollow_Cube", "Hour"]

# ===================== LeRobot feature 定义 ========================
# 格式: (lerobot_key, pkl_key, shape, dtype)
FEATURES = [
    ("observation.state",          "qpos",                     (22,),   "float32"),
    ("action",                     "action",                   (22,),   "float32"),
    ("observation.state_velocity", "qvel",                     (22,),   "float32"),
    ("cube_pos",                   "cube_pos",                 (7,),    "float32"),
    ("observation.tactile",        "tactile_taxel_continuous", (32,),   "float32"),
    ("observation.fsr",            "tactile_fsr",              (12,),   "float32"),
    ("observation.sparse_pc",      "sparse_pc",                (44, 4), "float32"),
]
FEAT_NAMES  = [f[0] for f in FEATURES]
SCALAR_COLS = ["timestamp", "frame_index", "episode_index", "index", "task_index"]

FEAT_DIM_NAMES = {
    "observation.state":          ["state"],
    "action":                     ["action"],
    "observation.state_velocity": ["state_velocity"],
    "cube_pos":                   ["cube_pos_x", "cube_pos_y", "cube_pos_z",
                                   "cube_quat_w", "cube_quat_x", "cube_quat_y", "cube_quat_z"],
    "observation.tactile":        [f"taxel_{i}" for i in range(32)],
    "observation.fsr":            [f"fsr_{i}" for i in range(12)],
    "observation.sparse_pc":      ["x", "y", "z", "force"],
}


# ===================== 统计工具 ====================================

def compute_stats(arr: np.ndarray) -> dict:
    """
    对形状 (N, *S) 的数组计算统计量，结果 shape = (S[-1],)。
    例如 (N, 22) -> length-22 list；(N, 44, 4) -> length-4 list；(N, 1) -> length-1 list。
    """
    arr = arr.astype(np.float64)
    last_dim = arr.shape[-1]
    flat = arr.reshape(-1, last_dim)   # (M, last_dim)
    count = flat.shape[0]
    return {
        "min":   flat.min(axis=0).tolist(),
        "max":   flat.max(axis=0).tolist(),
        "mean":  flat.mean(axis=0).tolist(),
        "std":   flat.std(axis=0, ddof=0).tolist(),
        "count": [count],
        "q01":   np.percentile(flat, 1,  axis=0).tolist(),
        "q10":   np.percentile(flat, 10, axis=0).tolist(),
        "q50":   np.percentile(flat, 50, axis=0).tolist(),
        "q90":   np.percentile(flat, 90, axis=0).tolist(),
        "q99":   np.percentile(flat, 99, axis=0).tolist(),
    }


def get_episode_files(src_dir: str) -> list:
    """返回目录中按数字排序的 episode_*.pkl 文件路径。"""
    files = [f for f in os.listdir(src_dir)
             if f.startswith("episode_") and f.endswith(".pkl")]
    files.sort(key=lambda x: int(x.replace("episode_", "").replace(".pkl", "")))
    return [os.path.join(src_dir, f) for f in files]


def load_episode(pkl_path: str) -> list:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def extract_feature(step: dict, pkl_key: str, shape: tuple, dtype: str) -> np.ndarray:
    return np.array(step[pkl_key], dtype=dtype).reshape(shape)


# ===================== Parquet 写入工具 ============================

def write_data_parquet(rows: list, out_path: str):
    """将帧字典列表写为 data parquet 文件。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    buf = {col: [] for col in FEAT_NAMES + SCALAR_COLS}
    for row in rows:
        for fn in FEAT_NAMES:
            buf[fn].append(row[fn].tolist())
        for col in SCALAR_COLS:
            buf[col].append(row[col])

    arrays = {fn: pa.array(buf[fn]) for fn in FEAT_NAMES}
    arrays["timestamp"]     = pa.array(buf["timestamp"],     type=pa.float32())
    arrays["frame_index"]   = pa.array(buf["frame_index"],   type=pa.int64())
    arrays["episode_index"] = pa.array(buf["episode_index"], type=pa.int64())
    arrays["index"]         = pa.array(buf["index"],         type=pa.int64())
    arrays["task_index"]    = pa.array(buf["task_index"],    type=pa.int64())

    pq.write_table(pa.table(arrays), out_path, compression="snappy")


# ===================== 主流程 =====================================

def build_dataset(src_root: str, output_dir: str, objects: list,
                  episodes_per_file: int, chunk_size: int, fps: int,
                  task_per_object: bool):

    os.makedirs(output_dir, exist_ok=True)

    task_names     = objects if task_per_object else ["blind_grasping"]
    task_index_map = {name: i for i, name in enumerate(task_names)}

    # 收集所有 (obj, pkl_path)
    all_eps = []
    for obj in objects:
        src_dir = os.path.join(src_root, obj)
        if not os.path.isdir(src_dir):
            print(f"[Warning] {src_dir} not found, skipping {obj}")
            continue
        eps = get_episode_files(src_dir)
        if not eps:
            print(f"[Warning] No pkl files in {src_dir}, skipping")
            continue
        all_eps.extend((obj, p) for p in eps)
        print(f"  {obj}: {len(eps)} episodes")

    total_episodes = len(all_eps)
    print(f"\nTotal episodes to convert: {total_episodes}")
    if total_episodes == 0:
        print("[Error] No episodes found.")
        return

    # 全局缓冲，用于最终计算 global stats
    global_feat_buf   = {fn: [] for fn in FEAT_NAMES}
    global_scalar_buf = {col: [] for col in SCALAR_COLS}
    episodes_meta     = []

    # data parquet 分片状态
    data_dir      = os.path.join(output_dir, "data")
    chunk_idx     = 0
    file_idx      = 0
    file_rows     = []
    file_ep_count = 0

    def flush_file():
        nonlocal file_idx, file_rows, file_ep_count
        if not file_rows:
            return
        out = os.path.join(data_dir, f"chunk-{chunk_idx:03d}", f"file-{file_idx:03d}.parquet")
        write_data_parquet(file_rows, out)
        file_idx     += 1
        file_rows     = []
        file_ep_count = 0

    global_frame_idx = 0

    for ep_idx, (obj_name, pkl_path) in enumerate(all_eps):
        if ep_idx % 200 == 0:
            print(f"  Processing episode {ep_idx}/{total_episodes}  [{obj_name}]", flush=True)

        task_name = obj_name if task_per_object else "blind_grasping"
        task_idx  = task_index_map[task_name]

        steps    = load_episode(pkl_path)
        n_frames = len(steps)
        ep_from  = global_frame_idx
        ep_to    = global_frame_idx + n_frames  # exclusive

        if file_ep_count >= episodes_per_file:
            flush_file()

        ep_data_chunk = chunk_idx
        ep_data_file  = file_idx

        ep_feat_stacks = {fn: [] for fn in FEAT_NAMES}

        for frame_idx, step in enumerate(steps):
            row = {}
            for feat_name, pkl_key, shape, dtype in FEATURES:
                arr = extract_feature(step, pkl_key, shape, dtype)
                row[feat_name] = arr
                ep_feat_stacks[feat_name].append(arr)

            ts = np.float32(step.get("timestamp", frame_idx / fps))
            row["timestamp"]     = ts
            row["frame_index"]   = frame_idx
            row["episode_index"] = ep_idx
            row["index"]         = global_frame_idx
            row["task_index"]    = task_idx
            file_rows.append(row)

            global_scalar_buf["timestamp"].append(float(ts))
            global_scalar_buf["frame_index"].append(float(frame_idx))
            global_scalar_buf["episode_index"].append(float(ep_idx))
            global_scalar_buf["index"].append(float(global_frame_idx))
            global_scalar_buf["task_index"].append(float(task_idx))
            global_frame_idx += 1

        file_ep_count += 1

        # episode 级统计
        ep_stats = {}
        for feat_name in FEAT_NAMES:
            stacked = np.stack(ep_feat_stacks[feat_name], axis=0)
            s = compute_stats(stacked)
            for sk, sv in s.items():
                ep_stats[f"stats/{feat_name}/{sk}"] = sv
            global_feat_buf[feat_name].append(stacked)

        for col, vals in [
            ("timestamp",     [float(step.get("timestamp", i / fps)) for i, step in enumerate(steps)]),
            ("frame_index",   list(range(n_frames))),
            ("episode_index", [float(ep_idx)] * n_frames),
            ("index",         list(range(ep_from, ep_to))),
            ("task_index",    [float(task_idx)] * n_frames),
        ]:
            arr = np.array(vals, dtype=np.float64).reshape(-1, 1)
            for sk, sv in compute_stats(arr).items():
                ep_stats[f"stats/{col}/{sk}"] = sv

        episodes_meta.append({
            "episode_index":             ep_idx,
            "tasks":                     [task_name],
            "length":                    n_frames,
            "data/chunk_index":          ep_data_chunk,
            "data/file_index":           ep_data_file,
            "dataset_from_index":        ep_from,
            "dataset_to_index":          ep_to,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index":  0,
            **ep_stats,
        })

    flush_file()
    total_frames     = global_frame_idx
    total_data_files = file_idx

    print(f"\nData files written: {total_data_files}  |  Total frames: {total_frames}")

    # meta/episodes
    print("Writing episode metadata...")
    ep_meta_dir = os.path.join(output_dir, "meta", "episodes", "chunk-000")
    os.makedirs(ep_meta_dir, exist_ok=True)
    ep_df    = pd.DataFrame(episodes_meta)
    ep_table = pa.Table.from_pandas(ep_df, preserve_index=False)
    pq.write_table(ep_table, os.path.join(ep_meta_dir, "file-000.parquet"), compression="snappy")

    # meta/tasks.parquet
    print("Writing tasks metadata...")
    meta_dir = os.path.join(output_dir, "meta")
    pq.write_table(
        pa.table({
            "task":       pa.array(task_names, type=pa.string()),
            "task_index": pa.array(list(range(len(task_names))), type=pa.int64()),
        }),
        os.path.join(meta_dir, "tasks.parquet"),
        compression="snappy",
    )

    # stats.json
    print("Computing global statistics...")
    global_stats = {}
    for feat_name in FEAT_NAMES:
        merged = np.concatenate(global_feat_buf[feat_name], axis=0)
        global_stats[feat_name] = compute_stats(merged)
    for col in SCALAR_COLS:
        arr = np.array(global_scalar_buf[col], dtype=np.float64).reshape(-1, 1)
        global_stats[col] = compute_stats(arr)
    with open(os.path.join(meta_dir, "stats.json"), "w") as f:
        json.dump(global_stats, f, indent=2)

    # info.json
    features_info = {}
    for feat_name, _pkl_key, shape, dtype in FEATURES:
        features_info[feat_name] = {
            "dtype": dtype,
            "shape": list(shape),
            "names": FEAT_DIM_NAMES.get(feat_name),
        }
    for col in SCALAR_COLS:
        features_info[col] = {
            "dtype": "float32" if col == "timestamp" else "int64",
            "shape": [1],
            "names": None,
        }
    info = {
        "codebase_version":       "v3.0",
        "robot_type":             "xarm6_leap",
        "total_episodes":         total_episodes,
        "total_frames":           total_frames,
        "total_tasks":            len(task_names),
        "chunks_size":            chunk_size,
        "data_files_size_in_mb":  100,
        "video_files_size_in_mb": 0,
        "fps":                    fps,
        "splits":                 {"train": f"0:{total_episodes}"},
        "data_path":              "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path":             None,
        "features":               features_info,
    }
    with open(os.path.join(meta_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=4)

    print(f"\n{'='*55}")
    print(f"  LeRobot dataset built : {output_dir}")
    print(f"  Total episodes        : {total_episodes}")
    print(f"  Total frames          : {total_frames}")
    print(f"  Total tasks           : {len(task_names)}")
    print(f"  Data parquet files    : {total_data_files}")
    print(f"{'='*55}")


# ===================== CLI 入口 =====================================
def main():
    parser = argparse.ArgumentParser(
        description="Convert dataset/ pkl files to LeRobot v3.0 format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--src-root",          default="dataset",
                        help="包含各物体子目录的源根目录")
    parser.add_argument("--output-dir",        default="datasets/FullTacSys_LeRobot",
                        help="输出数据集目录")
    parser.add_argument("--objects",           nargs="+", default=None,
                        help="要处理的物体名称，默认全部 10 个")
    parser.add_argument("--episodes-per-file", type=int,  default=50,
                        help="每个 data parquet 文件中的 episode 数量")
    parser.add_argument("--chunk-size",        type=int,  default=1000,
                        help="info.json 中记录的 chunks_size 字段")
    parser.add_argument("--fps",               type=int,  default=20,
                        help="数据采集帧率")
    parser.add_argument("--single-task",       action="store_true",
                        help="使用单任务 'blind_grasping'，否则每物体一个任务")
    args = parser.parse_args()

    objects = args.objects if args.objects else OBJECTS

    project_root = Path(__file__).resolve().parent.parent
    src_root     = str(project_root / args.src_root)
    output_dir   = str(project_root / args.output_dir)

    print(f"Source root : {src_root}")
    print(f"Output dir  : {output_dir}")
    print(f"Objects     : {objects}")
    print()

    build_dataset(
        src_root=src_root,
        output_dir=output_dir,
        objects=objects,
        episodes_per_file=args.episodes_per_file,
        chunk_size=args.chunk_size,
        fps=args.fps,
        task_per_object=not args.single_task,
    )


if __name__ == "__main__":
    main()
