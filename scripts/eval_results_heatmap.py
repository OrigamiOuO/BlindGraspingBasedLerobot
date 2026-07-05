#!/usr/bin/env python3
"""
Scan all evaluation results under results/ and generate per-checkpoint
grasp success heatmaps, per-strategy success curves, and a mean-success-rate
curve (averaged over all objects) per strategy.

Directory structure expected:
  results/{strategy}/{object}/{ckpt}/trial_XXXXX.npz

Success criterion: N consecutive frames in which the object center height
(cube_pose[:, 2]) exceeds its initial height (cube_init[2]) by a threshold
(default 0.05 m / 5 cm).

Outputs:
  - A heatmap PNG saved in each ckpt directory
  - {strategy_dir}/success_curve.png          -- per-object lines
  - {strategy_dir}/success_curve_mean.png     -- mean ± std across objects
  - {ckpt_dir}/summary.txt                    -- trial-by-trial results
  - {strategy_dir}/summary.txt                -- per-object/ckpt summary
  - {results_dir}/overall_summary.txt         -- overall comparison
  - A printed summary table of success rates

Usage:
  python scripts/eval_results_heatmap.py [--results-dir results] \
      [--height-thresh 0.05] [--consec-frames 5]
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def has_consecutive_above(z_arr: np.ndarray, thresh: float, n: int) -> bool:
    """Return True if z_arr contains >= n consecutive values > thresh."""
    count = 0
    for z in z_arr:
        if z > thresh:
            count += 1
            if count >= n:
                return True
        else:
            count = 0
    return False


def evaluate_trial(npz_path: Path, height_thresh: float, consec_frames: int):
    """Load a trial npz and return (grid_ix, grid_iy, offset_x, offset_y, success)."""
    d = np.load(str(npz_path), allow_pickle=True)
    z = d["cube_pose"][:, 2]
    z_init = float(d["cube_init"][2])
    success = has_consecutive_above(z, z_init + height_thresh, consec_frames)
    return {
        "grid_ix": int(d["grid_ix"]),
        "grid_iy": int(d["grid_iy"]),
        "offset_x": float(d["offset_x"]),
        "offset_y": float(d["offset_y"]),
        "success": success,
        "z_max": float(z.max()),
    }


def process_ckpt_dir(ckpt_dir: Path, height_thresh: float, consec_frames: int):
    """Process all trial npz files in a checkpoint directory."""
    npz_files = sorted(ckpt_dir.glob("trial_*.npz"))
    if not npz_files:
        return []
    results = []
    for f in npz_files:
        try:
            r = evaluate_trial(f, height_thresh, consec_frames)
            r["file"] = f.name
            results.append(r)
        except Exception as e:
            print(f"  [WARN] Failed to load {f}: {e}")
    return results


def plot_heatmap(results, out_path: Path, title: str):
    """Plot a 2D grid heatmap of success/failure from trial results."""
    if not results:
        return

    # Determine grid extents
    ixs = [r["grid_ix"] for r in results]
    iys = [r["grid_iy"] for r in results]
    ix_min, ix_max = min(ixs), max(ixs)
    iy_min, iy_max = min(iys), max(iys)
    nx = ix_max - ix_min + 1
    ny = iy_max - iy_min + 1

    # Build grid: 0=fail, 1=success
    grid = np.full((ny, nx), np.nan)
    offset_x_map = {}
    offset_y_map = {}

    for r in results:
        ix = r["grid_ix"] - ix_min
        iy = r["grid_iy"] - iy_min
        grid[iy, ix] = 1.0 if r["success"] else 0.0
        offset_x_map[r["grid_ix"]] = r["offset_x"]
        offset_y_map[r["grid_iy"]] = r["offset_y"]

    # Build axis labels from offsets
    x_labels = [f"{offset_x_map.get(i + ix_min, 0)*100:.1f}" for i in range(nx)]
    y_labels = [f"{offset_y_map.get(i + iy_min, 0)*100:.1f}" for i in range(ny)]

    # Color map: red=fail, green=success, gray=nan
    cmap = matplotlib.colors.ListedColormap(["#e74c3c", "#2ecc71"])
    bounds = [-0.5, 0.5, 1.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(max(4, nx * 0.9 + 1.5), max(4, ny * 0.9 + 1.5)))

    # Mask nan cells
    masked = np.ma.masked_invalid(grid)
    ax.imshow(masked, cmap=cmap, norm=norm, origin="lower", aspect="equal")

    # Annotate each cell
    for iy_idx in range(ny):
        for ix_idx in range(nx):
            val = grid[iy_idx, ix_idx]
            if np.isnan(val):
                continue
            label = "O" if val == 1.0 else "X"
            ax.text(ix_idx, iy_idx, label, ha="center", va="center",
                    fontsize=14, fontweight="bold", color="white")

    ax.set_xticks(range(nx))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(range(ny))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("offset x (cm)")
    ax.set_ylabel("offset y (cm)")
    ax.set_title(title, fontsize=10)

    # Legend
    p_s = mpatches.Patch(color="#2ecc71", label="Success (O)")
    p_f = mpatches.Patch(color="#e74c3c", label="Fail (X)")
    ax.legend(handles=[p_s, p_f], loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_success_curve(summary_rows, out_path: Path, title: str):
    """Plot success rate vs. training steps, one line per object."""
    # Build {object: {step_int: rate}}, skip non-numeric ckpt names
    obj_data = defaultdict(dict)
    for r in summary_rows:
        try:
            step = int(r["ckpt"])
        except ValueError:
            continue
        obj_data[r["object"]][step] = r["rate"]

    if not obj_data:
        return

    palette = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12",
               "#9b59b6", "#1abc9c", "#e67e22", "#34495e"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, obj_name in enumerate(sorted(obj_data.keys())):
        steps_rates = sorted(obj_data[obj_name].items())
        xs = [s for s, _ in steps_rates]
        ys = [r for _, r in steps_rates]
        color = palette[idx % len(palette)]
        ax.plot(xs, ys, marker="o", linewidth=2, markersize=6,
                color=color, label=obj_name)

    ax.set_xlabel("Training steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[Curve] {out_path}")


def plot_mean_success_curve(summary_rows, out_path: Path, title: str):
    """Plot mean success rate (averaged over all objects) vs. training steps,
    with ±1 std shading."""
    # Build {step_int: [rate_obj1, rate_obj2, ...]}
    step_rates = defaultdict(list)
    for r in summary_rows:
        try:
            step = int(r["ckpt"])
        except ValueError:
            continue
        step_rates[step].append(r["rate"])

    if not step_rates:
        return

    steps = sorted(step_rates.keys())
    means = [np.mean(step_rates[s]) for s in steps]
    stds = [np.std(step_rates[s]) for s in steps]
    lo = [m - s for m, s in zip(means, stds)]
    hi = [m + s for m, s in zip(means, stds)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, means, marker="o", linewidth=2, markersize=6,
            color="#3498db", label="mean")
    ax.fill_between(steps, lo, hi, alpha=0.15, color="#3498db", label="±1 std")

    ax.set_xlabel("Training steps")
    ax.set_ylabel("Mean success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[MeanCurve] {out_path}")


def save_ckpt_summary_txt(trials, strategy, obj_name, ckpt_name, ckpt_dir: Path,
                         height_thresh: float, consec_frames: int):
    """Save a readable text summary of trial results to the checkpoint directory."""
    n_success = sum(1 for t in trials if t["success"])
    n_total = len(trials)
    rate = n_success / n_total * 100.0

    lines = [
        "=" * 72,
        "  Checkpoint Evaluation Summary",
        "=" * 72,
        f"  Strategy            : {strategy}",
        f"  Object              : {obj_name}",
        f"  Checkpoint          : {ckpt_name}",
        f"  Height Threshold    : {height_thresh*100:.0f} cm",
        f"  Consecutive Frames  : {consec_frames}",
        f"  Total Trials        : {n_total}",
        f"  Successful Trials   : {n_success}",
        f"  Success Rate        : {rate:.1f}%",
        "-" * 72,
        "  Trial-by-Trial Results:",
        f"  {'File':<20} {'Grid':<10} {'OffsetX(cm)':<12} {'OffsetY(cm)':<12} {'Result':<8} {'Z_Max(cm)':<10}",
        "  " + "-" * 72,
    ]
    for t in trials:
        ox = t["offset_x"] * 100
        oy = t["offset_y"] * 100
        zmax = t["z_max"] * 100
        result = "O" if t["success"] else "X"
        lines.append(
            f"  {t['file']:<20} ({t['grid_ix']},{t['grid_iy']:<3}) "
            f"{ox:<12.2f} {oy:<12.2f} {result:<8} {zmax:<10.2f}"
        )
    lines.append("-" * 72)
    lines.append("")

    out_path = ckpt_dir / "summary.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[TXT] {out_path}")


def save_strategy_summary_txt(strat_rows, strategy: str, strat_dir: Path,
                              height_thresh: float, consec_frames: int):
    """Save a readable text summary for a strategy directory (all objects, all ckpts)."""
    lines = [
        "=" * 72,
        f"  Strategy Summary: {strategy}",
        "=" * 72,
        f"  Height Threshold    : {height_thresh*100:.0f} cm",
        f"  Consecutive Frames  : {consec_frames}",
        "-" * 72,
        f"  {'Object':<14} {'Ckpt':<12} {'Success':>8} {'Total':>6} {'Rate':>8}",
        "  " + "-" * 72,
    ]
    for r in strat_rows:
        lines.append(
            f"  {r['object']:<14} {r['ckpt']:<12} "
            f"{r['success']:>8} {r['total']:>6} {r['rate']:>7.1f}%"
        )
    lines.append("  " + "-" * 72)

    # Per-object averages
    obj_agg = defaultdict(lambda: {"success": 0, "total": 0})
    for r in strat_rows:
        obj_agg[r["object"]]["success"] += r["success"]
        obj_agg[r["object"]]["total"] += r["total"]
    lines.append(f"  {'--- Per-Object Average ---':<40}")
    for obj_name in sorted(obj_agg.keys()):
        v = obj_agg[obj_name]
        r = v["success"] / v["total"] * 100
        lines.append(f"  {obj_name:<14} {'(all ckpts)':<12} "
                     f"{v['success']:>8} {v['total']:>6} {r:>7.1f}%")

    # Per-checkpoint averages (across all objects)
    ckpt_agg = defaultdict(lambda: {"success": 0, "total": 0})
    for r in strat_rows:
        ckpt_agg[r["ckpt"]]["success"] += r["success"]
        ckpt_agg[r["ckpt"]]["total"] += r["total"]
    lines.append(f"  {'--- Per-Checkpoint Average ---':<40}")
    # Sort by numeric step if possible, otherwise alphabetically
    ckpt_keys = sorted(ckpt_agg.keys(),
                       key=lambda k: (int(k) if k.isdigit() else float("inf"), k))
    for ckpt_name in ckpt_keys:
        v = ckpt_agg[ckpt_name]
        r = v["success"] / v["total"] * 100
        lines.append(f"  {'(all objects)':<14} {ckpt_name:<12} "
                     f"{v['success']:>8} {v['total']:>6} {r:>7.1f}%")

    # Overall strategy average
    total_s = sum(r["success"] for r in strat_rows)
    total_t = sum(r["total"] for r in strat_rows)
    overall_rate = total_s / total_t * 100
    lines.extend([
        "  " + "-" * 72,
        f"  Strategy Overall     : {total_s}/{total_t} ({overall_rate:.1f}%)",
        "",
    ])

    out_path = strat_dir / "summary.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[TXT] {out_path}")


def save_overall_summary_txt(summary_rows, results_root: Path):
    """Save an overall summary across all strategies to the results root directory."""
    lines = [
        "=" * 72,
        "  Overall Evaluation Summary",
        "=" * 72,
        f"  {'Strategy':<25} {'Success':>8} {'Total':>6} {'Rate':>8}",
        "  " + "-" * 72,
    ]

    strat_agg = defaultdict(lambda: {"success": 0, "total": 0})
    for r in summary_rows:
        strat_agg[r["strategy"]]["success"] += r["success"]
        strat_agg[r["strategy"]]["total"] += r["total"]

    for s in sorted(strat_agg.keys()):
        v = strat_agg[s]
        r = v["success"] / v["total"] * 100
        lines.append(f"  {s:<25} {v['success']:>8} {v['total']:>6} {r:>7.1f}%")

    total_s = sum(r["success"] for r in summary_rows)
    total_t = sum(r["total"] for r in summary_rows)
    overall_rate = total_s / total_t * 100
    lines.extend([
        "  " + "-" * 72,
        f"  Total               : {total_s}/{total_t} ({overall_rate:.1f}%)",
        "=" * 72,
        "",
    ])

    out_path = results_root / "overall_summary.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[TXT] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate all results and plot heatmaps")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Root results directory (default: results)")
    parser.add_argument("--height-thresh", type=float, default=0.05,
                        help="Object height threshold in meters (default: 0.05)")
    parser.add_argument("--consec-frames", type=int, default=5,
                        help="Number of consecutive frames above threshold (default: 5)")
    parser.add_argument("--fig-name", type=str, default="grasp_heatmap.png",
                        help="Output figure filename (default: grasp_heatmap.png)")
    parser.add_argument("--lineplot-name", type=str, default="success_curve.png",
                        help="Per-object success-curve filename (default: success_curve.png)")
    parser.add_argument("--meanplot-name", type=str, default="success_curve_mean.png",
                        help="Mean success-curve filename (default: success_curve_mean.png)")
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    if not results_root.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_root}")

    # Collect all: strategy / object / ckpt
    summary_rows = []

    strategies = sorted([d for d in results_root.iterdir() if d.is_dir()])
    for strat_dir in strategies:
        strategy = strat_dir.name
        strat_rows = []
        obj_dirs = sorted([d for d in strat_dir.iterdir() if d.is_dir()])
        for obj_dir in obj_dirs:
            obj_name = obj_dir.name
            ckpt_dirs = sorted([d for d in obj_dir.iterdir() if d.is_dir()])
            for ckpt_dir in ckpt_dirs:
                ckpt_name = ckpt_dir.name
                trials = process_ckpt_dir(ckpt_dir, args.height_thresh, args.consec_frames)
                if not trials:
                    continue

                n_success = sum(1 for t in trials if t["success"])
                n_total = len(trials)
                rate = n_success / n_total * 100.0

                # Plot heatmap to ckpt directory
                title = f"{strategy} / {obj_name} / {ckpt_name}\n" \
                        f"Success: {n_success}/{n_total} ({rate:.1f}%)  " \
                        f"[thresh={args.height_thresh*100:.0f}cm, frames={args.consec_frames}]"
                out_path = ckpt_dir / args.fig_name
                plot_heatmap(trials, out_path, title)
                print(f"[OK] {out_path}  =>  {n_success}/{n_total} ({rate:.1f}%)")

                # Save text summary to checkpoint directory
                save_ckpt_summary_txt(trials, strategy, obj_name, ckpt_name,
                                      ckpt_dir, args.height_thresh, args.consec_frames)

                row = {
                    "strategy": strategy,
                    "object": obj_name,
                    "ckpt": ckpt_name,
                    "success": n_success,
                    "total": n_total,
                    "rate": rate,
                }
                summary_rows.append(row)
                strat_rows.append(row)

        # Per-strategy: per-object line chart
        if strat_rows:
            curve_path = strat_dir / args.lineplot_name
            curve_title = (f"{strategy} — Success rate vs. steps\n"
                           f"[thresh={args.height_thresh*100:.0f}cm, frames={args.consec_frames}]")
            plot_success_curve(strat_rows, curve_path, curve_title)

            # Per-strategy: mean across all objects
            mean_path = strat_dir / args.meanplot_name
            mean_title = (f"{strategy} — Mean success rate vs. steps (all objects)\n"
                          f"[thresh={args.height_thresh*100:.0f}cm, frames={args.consec_frames}]")
            plot_mean_success_curve(strat_rows, mean_path, mean_title)

            # Save text summary to strategy directory
            save_strategy_summary_txt(strat_rows, strategy, strat_dir,
                                      args.height_thresh, args.consec_frames)

    # Print summary table
    if summary_rows:
        print("\n" + "=" * 80)
        print(f"{'Strategy':<25} {'Object':<10} {'Ckpt':<12} {'Success':>8} {'Total':>6} {'Rate':>8}")
        print("-" * 80)
        for r in summary_rows:
            print(f"{r['strategy']:<25} {r['object']:<10} {r['ckpt']:<12} "
                  f"{r['success']:>8} {r['total']:>6} {r['rate']:>7.1f}%")
        print("=" * 80)

        # Per-strategy summary
        strat_agg = defaultdict(lambda: {"success": 0, "total": 0})
        for r in summary_rows:
            strat_agg[r["strategy"]]["success"] += r["success"]
            strat_agg[r["strategy"]]["total"] += r["total"]
        print("\nPer-strategy overall:")
        for s, v in sorted(strat_agg.items()):
            print(f"  {s}: {v['success']}/{v['total']} ({v['success']/v['total']*100:.1f}%)")

        # Save overall summary to results root
        save_overall_summary_txt(summary_rows, results_root)
    else:
        print("No trials found.")


if __name__ == "__main__":
    main()
