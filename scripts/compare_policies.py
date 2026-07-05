#!/usr/bin/env python3
"""
Compare success rate vs. training steps between two (or more) policy result directories.

Each result directory should follow the structure:
  {results_dir}/{object}/{ckpt}/trial_XXXXX.npz

Success criterion: N consecutive frames where cube_pose[:, 2] exceeds
cube_init[2] + height_thresh.

Outputs (saved to --out-dir):
  compare_per_object.png  — one subplot per object, each policy a separate line
  compare_mean.png        — mean success rate across all objects, one line per policy

Usage:
  python scripts/compare_policies.py \
      --dirs results/pretraindp_fourobj results/baseline_v2 \
      --labels "Pretrain-DP" "Baseline" \
      --out-dir results/comparison \
      [--height-thresh 0.05] [--consec-frames 5] [--objects cube ball egg H]
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Success evaluation ────────────────────────────────────────────────────────

def has_consecutive_above(z_arr: np.ndarray, thresh: float, n: int) -> bool:
    count = 0
    for z in z_arr:
        if z > thresh:
            count += 1
            if count >= n:
                return True
        else:
            count = 0
    return False


def evaluate_trial(npz_path: Path, height_thresh: float, consec_frames: int) -> bool:
    d = np.load(str(npz_path), allow_pickle=True)
    z = d["cube_pose"][:, 2]
    z_init = float(d["cube_init"][2])
    return has_consecutive_above(z, z_init + height_thresh, consec_frames)


def load_policy_data(
    results_dir: Path,
    height_thresh: float,
    consec_frames: int,
    objects: list[str] | None = None,
) -> dict[str, dict[int, float]]:
    """Scan results_dir/{object}/{ckpt}/trial_*.npz.

    Returns {obj_name: {step_int: success_rate_%}}.
    """
    data: dict[str, dict[int, float]] = defaultdict(dict)

    obj_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir()])
    for obj_dir in obj_dirs:
        obj_name = obj_dir.name
        if objects and obj_name not in objects:
            continue
        ckpt_dirs = sorted([d for d in obj_dir.iterdir() if d.is_dir()])
        for ckpt_dir in ckpt_dirs:
            try:
                step = int(ckpt_dir.name)
            except ValueError:
                continue  # skip 'last' etc.
            npz_files = sorted(ckpt_dir.glob("trial_*.npz"))
            if not npz_files:
                continue
            successes = 0
            total = 0
            for f in npz_files:
                try:
                    ok = evaluate_trial(f, height_thresh, consec_frames)
                    successes += int(ok)
                    total += 1
                except Exception as e:
                    print(f"  [WARN] {f}: {e}")
            if total > 0:
                rate = successes / total * 100.0
                data[obj_name][step] = rate
                print(f"  [{results_dir.name}] {obj_name}/{ckpt_dir.name}: "
                      f"{successes}/{total} ({rate:.1f}%)")
    return dict(data)


# ── Plotting ──────────────────────────────────────────────────────────────────

# Distinct line styles and markers for up to ~6 policies
_POLICY_STYLES = [
    {"color": "#3498db", "linestyle": "-",  "marker": "o"},
    {"color": "#e74c3c", "linestyle": "-",  "marker": "s"},
    {"color": "#2ecc71", "linestyle": "-",  "marker": "^"},
    {"color": "#f39c12", "linestyle": "-",  "marker": "D"},
    {"color": "#9b59b6", "linestyle": "--", "marker": "o"},
    {"color": "#1abc9c", "linestyle": "--", "marker": "s"},
]


def _plot_line(ax, step_to_rate: dict[int, float], label: str, style: dict):
    if not step_to_rate:
        return
    xs = sorted(step_to_rate.keys())
    ys = [step_to_rate[x] for x in xs]
    ax.plot(xs, ys, label=label, linewidth=2, markersize=6, **style)


def plot_per_object(
    all_data: list[tuple[str, dict[str, dict[int, float]]]],
    out_path: Path,
    args,
):
    """One subplot per object; each policy one line."""
    # Collect all object names
    all_objs = sorted({obj for _, d in all_data for obj in d})
    if not all_objs:
        print("[Plot] No data, skipping per-object plot.")
        return

    ncols = min(len(all_objs), 4)
    nrows = (len(all_objs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 5, nrows * 4),
                             squeeze=False)

    for i, obj_name in enumerate(all_objs):
        ax = axes[i // ncols][i % ncols]
        for pi, (label, pol_data) in enumerate(all_data):
            style = _POLICY_STYLES[pi % len(_POLICY_STYLES)]
            _plot_line(ax, pol_data.get(obj_name, {}), label, style)
        ax.set_title(obj_name, fontsize=11)
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Success rate (%)")
        ax.set_ylim(-5, 105)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

    # Hide unused subplots
    for j in range(len(all_objs), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    thresh_str = f"thresh={args.height_thresh*100:.0f}cm, frames={args.consec_frames}"
    fig.suptitle(f"Success rate vs. steps — per object\n[{thresh_str}]", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[Plot] {out_path}")


def plot_mean_comparison(
    all_data: list[tuple[str, dict[str, dict[int, float]]]],
    out_path: Path,
    args,
):
    """Mean success rate across all objects, one line per policy, with ±1 std shading."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for pi, (label, pol_data) in enumerate(all_data):
        # Collect {step: [rates across objects]}
        step_to_rates: dict[int, list[float]] = defaultdict(list)
        for obj_name, step_rate in pol_data.items():
            for step, rate in step_rate.items():
                step_to_rates[step].append(rate)

        if not step_to_rates:
            continue

        steps = sorted(step_to_rates.keys())
        means = [np.mean(step_to_rates[s]) for s in steps]
        stds  = [np.std(step_to_rates[s])  for s in steps]
        lo = [m - s for m, s in zip(means, stds)]
        hi = [m + s for m, s in zip(means, stds)]

        style = _POLICY_STYLES[pi % len(_POLICY_STYLES)]
        ax.plot(steps, means, label=label, linewidth=2, markersize=6, **style)
        ax.fill_between(steps, lo, hi, alpha=0.12, color=style["color"])

    ax.set_xlabel("Training steps")
    ax.set_ylabel("Mean success rate (%)")
    ax.set_ylim(-5, 105)
    thresh_str = f"thresh={args.height_thresh*100:.0f}cm, frames={args.consec_frames}"
    ax.set_title(f"Mean success rate vs. steps — policy comparison\n[{thresh_str}]", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[Plot] {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Compare success rate curves of multiple policies")
    p.add_argument("--dirs", nargs="+", required=True,
                   help="Result directories to compare (one per policy)")
    p.add_argument("--labels", nargs="+", default=None,
                   help="Display labels for each policy (defaults to dir name)")
    p.add_argument("--out-dir", type=str, default="results/comparison",
                   help="Output directory for comparison plots (default: results/comparison)")
    p.add_argument("--height-thresh", type=float, default=0.05,
                   help="Height threshold in meters for success (default: 0.05)")
    p.add_argument("--consec-frames", type=int, default=5,
                   help="Consecutive frames above threshold (default: 5)")
    p.add_argument("--objects", nargs="*", default=None,
                   help="Objects to include (default: all found)")
    return p.parse_args()


def main():
    args = parse_args()

    dirs = [Path(d) for d in args.dirs]
    labels = args.labels or [d.name for d in dirs]

    if len(labels) < len(dirs):
        labels += [d.name for d in dirs[len(labels):]]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_data: list[tuple[str, dict]] = []
    for label, d in zip(labels, dirs):
        if not d.is_dir():
            print(f"[WARN] Directory not found: {d}, skipping.")
            continue
        print(f"\n── Loading: {label} ({d}) ──")
        pol_data = load_policy_data(d, args.height_thresh, args.consec_frames, args.objects)
        all_data.append((label, pol_data))

    if not all_data:
        print("No data found.")
        return

    plot_per_object(all_data, out_dir / "compare_per_object.png", args)
    plot_mean_comparison(all_data, out_dir / "compare_mean.png", args)


if __name__ == "__main__":
    main()
