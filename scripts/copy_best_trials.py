#!/usr/bin/env python3
"""
Copy the best comparison trial videos to a single folder.

For each object where pretrain_dp significantly outperforms diffusion_v3,
copy both the diffusion and pretrain video into a flat folder with
descriptive filenames.

Usage:
    cd /home/user/Code/FullTacSys
    python scripts/copy_best_trials.py
"""

import shutil
from pathlib import Path

RESULTS_ROOT = Path("/home/user/Code/FullTacSys/results")
OUT_DIR = RESULTS_ROOT / "best_trials_comparison"

# Top-1 results from the comparison analysis (manually verified correct values)
# Format: (split, object, grid_ix, grid_iy, match_type, diffusion_video, pretrain_video, gap)
BEST_TRIALS = [
    # === SEEN objects ===
    ("seen", "H", 2, 1, "base",
     "diffusion_v3_seen/H/040000/trial_00022_gx2_gy1_base.mp4",
     "pretrain_dp_seen_v2/H/040000/trial_00022_gx2_gy1_base.mp4",
     0.3655),
    ("seen", "ball", 3, 2, "base",
     "diffusion_v3_seen/ball/040000/trial_00034_gx3_gy2_base.mp4",
     "pretrain_dp_seen_v2/ball/040000/trial_00034_gx3_gy2_base.mp4",
     0.3879),
    ("seen", "box", 1, 0, "base",
     "diffusion_v3_seen/box/040000/trial_00010_gx1_gy0_base.mp4",
     "pretrain_dp_seen_v2/box/040000/trial_00010_gx1_gy0_base.mp4",
     0.2295),
    ("seen", "cross", 0, 2, "base",
     "diffusion_v3_seen/cross/040000/trial_00004_gx0_gy2_base.mp4",
     "pretrain_dp_seen_v2/cross/040000/trial_00004_gx0_gy2_base.mp4",
     0.3439),
    ("seen", "cube", 1, 3, "base",
     "diffusion_v3_seen/cube/040000/trial_00016_gx1_gy3_base.mp4",
     "pretrain_dp_seen_v2/cube/040000/trial_00016_gx1_gy3_base.mp4",
     0.4541),
    ("seen", "cubeball", 0, 3, "base",
     "diffusion_v3_seen/cubeball/040000/trial_00006_gx0_gy3_base.mp4",
     "pretrain_dp_seen_v2/cubeball/040000/trial_00006_gx0_gy3_base.mp4",
     0.3285),
    ("seen", "egg", 4, 2, "base",
     "diffusion_v3_seen/egg/040000/trial_00044_gx4_gy2_base.mp4",
     "pretrain_dp_seen_v2/egg/040000/trial_00044_gx4_gy2_base.mp4",
     0.4735),
    ("seen", "hollowcube", 4, 3, "base",
     "diffusion_v3_seen/hollowcube/040000/trial_00046_gx4_gy3_base.mp4",
     "pretrain_dp_seen_v2/hollowcube/040000/trial_00046_gx4_gy3_base.mp4",
     0.4859),
    ("seen", "hour", 1, 3, "base",
     "diffusion_v3_seen/hour/040000/trial_00016_gx1_gy3_base.mp4",
     "pretrain_dp_seen_v2/hour/040000/trial_00016_gx1_gy3_base.mp4",
     0.5489),
    # === UNSEEN objects ===
    ("unseen", "#", 3, 4, "base",
     "diffusion_v3_unseen/#/040000/trial_00038_gx3_gy4_base.mp4",
     "pretrain_dp_unseen_v2/#/040000/trial_00038_gx3_gy4_base.mp4",
     0.2705),
    ("unseen", "C", 4, 4, "base",
     "diffusion_v3_unseen/C/040000/trial_00048_gx4_gy4_base.mp4",
     "pretrain_dp_unseen_v2/C/040000/trial_00048_gx4_gy4_base.mp4",
     0.3468),
    ("unseen", "E", 1, 4, "base",
     "diffusion_v3_unseen/E/040000/trial_00018_gx1_gy4_base.mp4",
     "pretrain_dp_unseen_v2/E/040000/trial_00018_gx1_gy4_base.mp4",
     0.3199),
    ("unseen", "T", 4, 4, "base",
     "diffusion_v3_unseen/T/040000/trial_00048_gx4_gy4_base.mp4",
     "pretrain_dp_unseen_v2/T/040000/trial_00048_gx4_gy4_base.mp4",
     0.3880),
    ("unseen", "cylinder", 3, 0, "base",
     "diffusion_v3_unseen/cylinder/040000/trial_00030_gx3_gy0_base.mp4",
     "pretrain_dp_unseen_v2/cylinder/040000/trial_00030_gx3_gy0_base.mp4",
     0.2095),
    ("unseen", "fork", 4, 4, "base",
     "diffusion_v3_unseen/fork/040000/trial_00048_gx4_gy4_base.mp4",
     "pretrain_dp_unseen_v2/fork/040000/trial_00048_gx4_gy4_base.mp4",
     0.3507),
    ("unseen", "ring", 4, 1, "base",
     "diffusion_v3_unseen/ring/040000/trial_00042_gx4_gy1_base.mp4",
     "pretrain_dp_unseen_v2/ring/040000/trial_00042_gx4_gy1_base.mp4",
     0.3472),
    ("unseen", "tetrahedral", 2, 1, "base",
     "diffusion_v3_unseen/tetrahedral/040000/trial_00022_gx2_gy1_base.mp4",
     "pretrain_dp_unseen_v2/tetrahedral/040000/trial_00022_gx2_gy1_base.mp4",
     0.4231),
    ("unseen", "triple", 2, 1, "base",
     "diffusion_v3_unseen/triple/040000/trial_00022_gx2_gy1_base.mp4",
     "pretrain_dp_unseen_v2/triple/040000/trial_00022_gx2_gy1_base.mp4",
     0.3934),
]


def main():
    # Create output directory
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    copied = []
    failed = []

    for entry in BEST_TRIALS:
        split, obj, gx, gy, mtype, diff_rel, pt_rel, gap = entry

        # Source files (relative to RESULTS_ROOT)
        diff_src = RESULTS_ROOT / diff_rel
        pt_src = RESULTS_ROOT / pt_rel

        # Naming convention:
        #  diffusion:  diff_{obj}_gx{gx}_gy{gy}.mp4
        #  pretrain:   pretrain_{obj}_gx{gx}_gy{gy}.mp4
        obj_safe = obj.replace("#", "hash")
        diff_dst = OUT_DIR / f"diff_{obj_safe}_gx{gx}_gy{gy}.mp4"
        pt_dst = OUT_DIR / f"pretrain_{obj_safe}_gx{gx}_gy{gy}.mp4"

        for label, src, dst in [("diffusion", diff_src, diff_dst),
                                 ("pretrain", pt_src, pt_dst)]:
            if src.exists():
                shutil.copy2(str(src), str(dst))
                copied.append((label, obj, str(dst)))
            else:
                failed.append((label, obj, str(src)))
                print(f"  [WARN] 文件不存在: {src}")

    print(f"\n成功复制 {len(copied)} 个视频文件:")
    print("-" * 60)
    for label, obj, dst in copied:
        print(f"  {label:<10} {obj:<14} → {Path(dst).name}")

    if failed:
        print(f"\n失败 {len(failed)} 个:")
        for label, obj, src in failed:
            print(f"  {label:<10} {obj:<14} 缺失: {src}")

    # Create index file
    index_path = OUT_DIR / "README.md"
    with open(index_path, "w") as f:
        f.write("# Best Trials — Pretrain vs Diffusion Comparison\n\n")
        f.write("每个物体下 pretrain_dp 明显优于 diffusion_v3 的最优轨迹视频。\n\n")
        f.write("| 物体 | 策略 | 视频文件 | gap (m) | 位置 |\n")
        f.write("|------|------|----------|:-------:|:----:|\n")

        for entry in BEST_TRIALS:
            split, obj, gx, gy, mtype, diff_rel, pt_rel, gap = entry
            obj_safe = obj.replace("#", "hash")
            diff_fn = f"diff_{obj_safe}_gx{gx}_gy{gy}.mp4"
            pt_fn = f"pretrain_{obj_safe}_gx{gx}_gy{gy}.mp4"
            f.write(f"| {obj:<12} | diffusion | {diff_fn} | {gap:.4f} | grid({gx},{gy}) |\n")
            f.write(f"| {obj:<12} | pretrain  | {pt_fn} | {gap:.4f} | grid({gx},{gy}) |\n")

        f.write("\n---\n")
        f.write("注: bigegg 和 snowman 无显著差距（gap < 0.1），未包含在内。\n")
        f.write("所有视频均为 base（无旋转）姿态。\n")

    print(f"\n索引文件: {index_path}")
    print(f"\n总共 {len(copied)//2} 个物体 × 2 个策略 = {len(copied)} 个视频")


if __name__ == "__main__":
    main()
