from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from navsim.agents.meanfuser.utils import cumsum_traj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize 8-anchor trajectories: raw anchors and one-shot sampled absolute-coordinate trajectories."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl"),
        help="Path to 8-anchor MeanFuser mean/std pkl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/gaussian_mixed_noise"),
        help="Directory for visualization outputs.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def plot_trajectories(ax, trajectories: np.ndarray, title: str, line_color: str, end_color: str) -> None:
    for trajectory in trajectories:
        ax.plot(trajectory[:, 0], trajectory[:, 1], color=line_color, alpha=0.55, linewidth=1.4)
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], color=end_color, alpha=0.7, s=20)
    ax.scatter([0.0], [0.0], color="#111827", marker="x", s=60, label="ego")
    ax.set_title(title)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.axis("equal")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(loc="best")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    with args.input.open("rb") as file:
        data = pickle.load(file)

    cluster_trajs = data["cluster_trajs"].float().detach().cpu().numpy().astype(np.float32)
    center_points = data["center_points"].float()
    center_std = data["center_std"].float()
    if center_points.shape != center_std.shape:
        raise ValueError(f"center_points shape {center_points.shape} != center_std shape {center_std.shape}")

    # Support both [K, 4] (global diff mean/std) and [K, HORIZON, 4] (per-step diff mean/std).
    if center_points.dim() == 2:
        horizon = cluster_trajs.shape[1]
        center_points_full = center_points.unsqueeze(1).expand(-1, horizon, -1)
        center_std_full = center_std.unsqueeze(1).expand_as(center_points_full)
    elif center_points.dim() == 3:
        center_points_full = center_points
        center_std_full = center_std
    else:
        raise ValueError(f"Unsupported center_points dim: {center_points.dim()}")

    sampled_diff = center_points_full + torch.randn_like(center_points_full) * center_std_full
    sampled_trajs = cumsum_traj(sampled_diff).detach().cpu().numpy().astype(np.float32)

    fig_raw, ax_raw = plt.subplots(figsize=(9, 9))
    plot_trajectories(ax_raw, cluster_trajs, "Raw 8 Anchor Trajectories", "#0f766e", "#b91c1c")
    raw_figure_path = args.output_dir / "navtrain_8_anchor_raw_trajs.png"
    fig_raw.tight_layout()
    fig_raw.savefig(raw_figure_path, dpi=180)
    plt.close(fig_raw)

    fig_sampled, ax_sampled = plt.subplots(figsize=(9, 9))
    plot_trajectories(ax_sampled, sampled_trajs, "Sampled 8 Anchor Absolute Trajectories (mean+std)", "#2563eb", "#dc2626")
    sampled_figure_path = args.output_dir / "navtrain_8_anchor_sampled_absolute_trajs.png"
    fig_sampled.tight_layout()
    fig_sampled.savefig(sampled_figure_path, dpi=180)
    plt.close(fig_sampled)

    metadata = {
        "input": str(args.input),
        "seed": args.seed,
        "raw_figure_path": str(raw_figure_path),
        "sampled_figure_path": str(sampled_figure_path),
        "cluster_trajs_shape": list(cluster_trajs.shape),
        "center_points_shape": list(center_points.shape),
        "center_std_shape": list(center_std.shape),
        "sampled_trajs_shape": list(sampled_trajs.shape),
        "coordinate_format": "[x, y, heading]",
    }
    meta_path = args.output_dir / "navtrain_8_anchor_visualization_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"saved raw figure: {raw_figure_path}")
    print(f"saved sampled figure: {sampled_figure_path}")
    print(f"saved metadata: {meta_path}")
    print(f"cluster_trajs shape: {cluster_trajs.shape}, dtype: {cluster_trajs.dtype}")
    print(f"sampled_trajs shape: {sampled_trajs.shape}, dtype: {sampled_trajs.dtype}")


if __name__ == "__main__":
    main()
