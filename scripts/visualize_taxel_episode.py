import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_episode(path: Path):
    with path.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Expected a non-empty list in {path}")
    return data


def plot_middle_taxel(episode_data, save_path: Path = None):
    mid_idx = len(episode_data) // 2
    step = episode_data[mid_idx]

    if "tactile_taxel_continuous" not in step or "tactile_taxel" not in step:
        raise KeyError("Episode data must contain keys 'tactile_taxel_continuous' and 'tactile_taxel'.")

    taxel_cont = np.asarray(step["tactile_taxel_continuous"]).reshape(-1)
    taxel_bin = np.asarray(step["tactile_taxel"]).reshape(-1)

    if taxel_cont.shape != taxel_bin.shape:
        raise ValueError(
            f"Shape mismatch: tactile_taxel_continuous={taxel_cont.shape}, tactile_taxel={taxel_bin.shape}"
        )

    n_taxels = taxel_cont.shape[0]
    x = np.arange(n_taxels)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)

    axes[0].bar(x, taxel_cont, color="tab:blue")
    axes[0].set_title(f"Middle frame taxel_continuous (step {mid_idx})")
    axes[0].set_xlabel("Taxel index")
    axes[0].set_ylabel("Continuous value")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, taxel_bin, color="tab:orange")
    axes[1].set_title(f"Middle frame tactile_taxel (step {mid_idx})")
    axes[1].set_xlabel("Taxel index")
    axes[1].set_ylabel("Binary taxel value")
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Episode taxel visualization at middle step", fontsize=16)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"Saved visualization to: {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize middle-step taxel values in an episode pickle.")
    parser.add_argument(
        "--episode",
        type=Path,
        default=Path("dataset/Ball/episode_001.pkl"),
        help="Path to the episode pickle file."
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=Path("results/episode_001_taxel_visualization.png"),
        help="Optional path to save the output figure."
    )
    args = parser.parse_args()

    episode = load_episode(args.episode)
    plot_middle_taxel(episode, save_path=args.save)


if __name__ == "__main__":
    main()
