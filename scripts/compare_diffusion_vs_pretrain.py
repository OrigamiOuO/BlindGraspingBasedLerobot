#!/usr/bin/env python3
"""
比较 diffusion_v3 和 pretrain_dp 策略在 seen/unseen 物体上的表现。

对于每个物体，从两个策略的 summary.json 中找到相同 position (grid_ix, grid_iy)
且相同旋转角度（base 直接匹配，rand 按角度接近度匹配）的 trial，
找出 pretrain_dp 效果明显好于 diffusion_v3 的 trial，
并为每个物体输出最优的匹配结果。

Usage:
    cd /home/user/Code/FullTacSys
    python scripts/compare_diffusion_vs_pretrain.py
"""

import json
import os
import sys
from pathlib import Path
import argparse

import numpy as np


def load_summary(summary_path: str) -> dict:
    with open(summary_path, "r") as f:
        return json.load(f)


def quat_distance(q1, q2):
    """Compute the angular distance between two quaternions [w,x,y,z]."""
    q1 = np.asarray(q1) / (np.linalg.norm(q1) + 1e-10)
    q2 = np.asarray(q2) / (np.linalg.norm(q2) + 1e-10)
    dot = np.clip(np.abs(np.dot(q1, q2)), 0, 1)
    return 2 * np.arccos(dot)  # radians


def match_trials(diff_trials, pt_trials, angle_tolerance_deg=5.0):
    """
    将 diffusion 和 pretrain 的 trial 按 (grid_ix, grid_iy, rotation) 匹配。

    base trial: 直接按相同 (grid_ix, grid_iy, rot_tag='base') 匹配。
    rand trial:  按相同 (grid_ix, grid_iy) 且旋转角度差 < angle_tolerance_deg 匹配。

    返回: list of (diff_trial, pt_trial, match_type)
    """
    matches = []

    # 分离 base 和 rand
    diff_base = { (t["grid_ix"], t["grid_iy"]): t for t in diff_trials if t["rot_tag"] == "base" }
    pt_base   = { (t["grid_ix"], t["grid_iy"]): t for t in pt_trials if t["rot_tag"] == "base" }
    diff_rand = [t for t in diff_trials if t["rot_tag"] == "rand"]
    pt_rand   = [t for t in pt_trials if t["rot_tag"] == "rand"]

    # 匹配 base trials
    for key, d_trial in diff_base.items():
        if key in pt_base:
            matches.append((d_trial, pt_base[key], "base"))

    # 匹配 rand trials - 按角度接近度
    for d_trial in diff_rand:
        d_pos = (d_trial["grid_ix"], d_trial["grid_iy"])
        d_a1 = d_trial["rot1_angle_deg"]
        d_a2 = d_trial["rot2_angle_deg"]

        best_pt = None
        best_dist = float("inf")

        for pt_t in pt_rand:
            if (pt_t["grid_ix"], pt_t["grid_iy"]) != d_pos:
                continue
            # 计算两个旋转角度差
            dist = np.sqrt((pt_t["rot1_angle_deg"] - d_a1)**2 +
                           (pt_t["rot2_angle_deg"] - d_a2)**2)
            if dist < best_dist:
                best_dist = dist
                best_pt = pt_t

        if best_pt is not None and best_dist <= angle_tolerance_deg:
            matches.append((d_trial, best_pt, "rand"))

    return matches


def analyze_object(diff_summary, pt_summary, angle_tolerance=5.0,
                   z_displacement_threshold=0.0):
    """
    分析一个物体在 diffusion 和 pretrain 策略下的表现差异。

    参数:
        diff_summary: diffusion_v3 的 summary.json dict
        pt_summary: pretrain_dp 的 summary.json dict
        angle_tolerance: 角度匹配容忍度（度）
        z_displacement_threshold: 当 pretrain 的 z_displacement 减去 diffusion 的
                                  大于此值时认为 pretrain 效果更好

    返回:
        results: 匹配结果列表，每个元素包含匹配信息和差值
        better_results: pretrain 明显更好的匹配
    """
    diff_trials = diff_summary["trials"]
    pt_trials = pt_summary["trials"]

    matches = match_trials(diff_trials, pt_trials, angle_tolerance)

    results = []
    for d_t, p_t, m_type in matches:
        z_diff = d_t["z_displacement"]
        z_pt   = p_t["z_displacement"]
        z_gap  = z_pt - z_diff  # 正值表示 pretrain 更好

        # 计算物体最终是否被举起 (z_final > z_init)
        d_lifted = d_t["cube_final"][2] > d_t["cube_init"][2]
        p_lifted = p_t["cube_final"][2] > p_t["cube_init"][2]

        results.append({
            "grid_ix": d_t["grid_ix"],
            "grid_iy": d_t["grid_iy"],
            "match_type": m_type,
            "diffusion_z": z_diff,
            "pretrain_z": z_pt,
            "z_gap": z_gap,
            "rot1_angle_deg": d_t["rot1_angle_deg"],
            "rot2_angle_deg": d_t["rot2_angle_deg"],
            "diffusion_lifted": d_lifted,
            "pretrain_lifted": p_lifted,
            "diffusion_video": d_t["video_file"],
            "pretrain_video": p_t["video_file"],
            "diffusion_npz": d_t["npz_file"],
            "pretrain_npz": p_t["npz_file"],
            "diffusion_cube_init": d_t["cube_init"],
            "diffusion_cube_final": d_t["cube_final"],
            "pretrain_cube_init": p_t["cube_init"],
            "pretrain_cube_final": p_t["cube_final"],
        })

    # pretrain 明显更好的: z_gap > threshold
    better = [r for r in results if r["z_gap"] > z_displacement_threshold]
    better.sort(key=lambda r: r["z_gap"], reverse=True)

    return results, better


def main():
    parser = argparse.ArgumentParser(
        description="比较 diffusion_v3 和 pretrain_dp 策略的表现")
    parser.add_argument("--angle-tolerance", type=float, default=5.0,
                        help="随机旋转匹配的角度容忍度（度），默认 5°")
    parser.add_argument("--z-threshold", type=float, default=0.0,
                        help="z_displacement 差值阈值，默认 0（只要 pretrain 更好就记录）")
    parser.add_argument("--top-k", type=int, default=1,
                        help="每个物体输出最优的 k 条，默认 1")
    args = parser.parse_args()

    # 结果根目录
    results_root = Path("/home/user/Code/FullTacSys/results")

    # Seen 物体列表
    seen_objects = [
        "H", "ball", "bigegg", "box", "cross",
        "cube", "cubeball", "egg", "hollowcube", "hour"
    ]
    # Unseen 物体列表
    unseen_objects = [
        "#", "C", "E", "T", "cylinder",
        "fork", "ring", "snowman", "tetrahedral", "triple"
    ]

    # 配置
    configs = [
        ("seen",  seen_objects,  "diffusion_v3_seen",  "pretrain_dp_seen_v2"),
        ("unseen", unseen_objects, "diffusion_v3_unseen", "pretrain_dp_unseen_v2"),
    ]

    all_output = {}

    for split_name, objects, diff_dir, pt_dir in configs:
        print(f"\n{'='*70}")
        print(f"# {split_name.upper()} OBJECTS")
        print(f"{'='*70}")

        split_results = []

        for obj in objects:
            diff_ckpt_path = results_root / diff_dir / obj / "040000"
            pt_ckpt_path = results_root / pt_dir / obj / "040000"

            # diffusion 只有 040000 一个 checkpoint
            diff_summary_path = diff_ckpt_path / "summary.json"
            pt_summary_path = pt_ckpt_path / "summary.json"

            if not diff_summary_path.exists():
                print(f"  [Skip] {obj}: diffusion summary not found at {diff_summary_path}")
                continue
            if not pt_summary_path.exists():
                print(f"  [Skip] {obj}: pretrain summary not found at {pt_summary_path}")
                continue

            diff_summary = load_summary(str(diff_summary_path))
            pt_summary = load_summary(str(pt_summary_path))

            results, better = analyze_object(
                diff_summary, pt_summary,
                angle_tolerance=args.angle_tolerance,
                z_displacement_threshold=args.z_threshold,
            )

            n_matched = len(results)
            n_better = len(better)

            print(f"\n  [{obj}] 匹配: {n_matched}/{len(diff_summary['trials'])} trials  "
                  f"| pretrain 更好: {n_better}")

            if n_matched == 0:
                continue

            # 统计信息
            z_gaps = [r["z_gap"] for r in results]
            diff_zs = [r["diffusion_z"] for r in results]
            pt_zs = [r["pretrain_z"] for r in results]

            n_base = sum(1 for r in results if r["match_type"] == "base")
            n_rand = sum(1 for r in results if r["match_type"] == "rand")
            n_diff_lift = sum(1 for r in results if r["diffusion_lifted"])
            n_pt_lift = sum(1 for r in results if r["pretrain_lifted"])

            print(f"          z_gap: mean={np.mean(z_gaps):+.6f}  "
                  f"max={np.max(z_gaps):+.6f}  min={np.min(z_gaps):+.6f}")
            print(f"          diffusion z: mean={np.mean(diff_zs):+.6f}  "
                  f"pretrain z: mean={np.mean(pt_zs):+.6f}")
            print(f"          base匹配: {n_base}  rand匹配: {n_rand}  "
                  f"diff举起: {n_diff_lift}  pretrain举起: {n_pt_lift}")

            # 输出 pretrain 更好的最优结果（过滤显著差距）
            significant = [r for r in better if r["z_gap"] > 0.1]
            if significant:
                top = significant[:args.top_k]
                print(f"          (显著差距 gap>0.1 共 {len(significant)} 条)")
                for rank, r in enumerate(top):
                    print(f"\n  ╔═══ Top-{rank+1} ═══════════════════════════════════════")
                    print(f"  ║  grid({r['grid_ix']},{r['grid_iy']})  {r['match_type']}  "
                          f"rot1={r['rot1_angle_deg']:.1f}°  rot2={r['rot2_angle_deg']:.1f}°")
                    print(f"  ║  diffusion: z_displacement = {r['diffusion_z']:+.6f} m"
                          f"  {'✓ lifted' if r['diffusion_lifted'] else '✗ dropped'}")
                    print(f"  ║  pretrain:  z_displacement = {r['pretrain_z']:+.6f} m"
                          f"  {'✓ lifted' if r['pretrain_lifted'] else '✗ dropped'}")
                    print(f"  ║  gap (pretrain - diffusion) = {r['z_gap']:+.6f} m")
                    print(f"  ║  diffusion video: {diff_dir}/{obj}/040000/{r['diffusion_video']}")
                    print(f"  ║  pretrain video:  {pt_dir}/{obj}/040000/{r['pretrain_video']}")
                    print(f"  ╚═══════════════════════════════════════════════════════")
            else:
                print(f"          无显著差距的结果 (gap > 0.1)")

            obj_data = {
                "object": obj,
                "n_matched": n_matched,
                "n_better": n_better,
                "n_significant": len(significant),
                "n_base_matches": n_base,
                "n_rand_matches": n_rand,
                "mean_z_gap": float(np.mean(z_gaps)),
                "max_z_gap": float(np.max(z_gaps)),
                "mean_diffusion_z": float(np.mean(diff_zs)),
                "mean_pretrain_z": float(np.mean(pt_zs)),
                "top_results": [
                    {
                        "rank": rank + 1,
                        "grid_ix": r["grid_ix"],
                        "grid_iy": r["grid_iy"],
                        "match_type": r["match_type"],
                        "rot1_angle_deg": r["rot1_angle_deg"],
                        "rot2_angle_deg": r["rot2_angle_deg"],
                        "diffusion_z": r["diffusion_z"],
                        "pretrain_z": r["pretrain_z"],
                        "z_gap": r["z_gap"],
                        "diffusion_lifted": r["diffusion_lifted"],
                        "pretrain_lifted": r["pretrain_lifted"],
                        "diffusion_video_rel": f"{diff_dir}/{obj}/040000/{r['diffusion_video']}",
                        "pretrain_video_rel": f"{pt_dir}/{obj}/040000/{r['pretrain_video']}",
                    }
                    for rank, r in enumerate(top)
                ],
            }
            split_results.append(obj_data)

        all_output[split_name] = split_results

    # 输出汇总
    print(f"\n\n{'='*70}")
    print("# 汇总")
    print(f"{'='*70}")

    for split_name, split_results in all_output.items():
        print(f"\n--- {split_name.upper()} ---")
        print(f"{'─'*70}")
        print(f"  {'物体':<14} {'位置':<12} {'类型':<8} {'diff_z':<10} {'pretrain_z':<12} {'gap':<10} {'状态':<16}")
        print(f"{'─'*70}")
        for obj_data in split_results:
            obj = obj_data["object"]
            top = obj_data["top_results"]
            if top and obj_data["n_significant"] > 0:
                best = top[0]
                status = ""
                if best["diffusion_lifted"] and best["pretrain_lifted"]:
                    status = "both lifted"
                elif best["pretrain_lifted"]:
                    status = "only pretrain"
                else:
                    status = "neither"
                print(f"  {obj:<14} grid({best['grid_ix']},{best['grid_iy']:<1}) {best['match_type']:<8} "
                      f"{best['diffusion_z']:<+10.6f} {best['pretrain_z']:<+10.6f}  "
                      f"{best['z_gap']:<+9.4f}  {status}")
            elif obj_data["n_significant"] == 0:
                print(f"  {obj:<14} {'—':<12} {'—':<8} {'—':<10} {'—':<12} {'—':<10} 无显著差距")
            else:
                print(f"  {obj:<14} {'—':<12} {'—':<8} {'—':<10} {'—':<12} {'—':<10} 无匹配结果")
        print(f"{'─'*70}")

    # 将完整结果保存到文件
    output_path = results_root / "diffusion_vs_pretrain_comparison.json"
    with open(output_path, "w") as f:
        json.dump(all_output, f, indent=2, default=str)
    print(f"\n完整结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
