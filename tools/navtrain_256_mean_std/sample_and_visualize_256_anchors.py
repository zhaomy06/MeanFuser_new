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
        description="Sample each 256-anchor MeanFuser gaussian once and visualize absolute-coordinate trajectories."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/navtrain_256_mean_std/navtrain_256_mean_std.pkl"),
        help="Path to MeanFuser 256-anchor mean/std pkl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/navtrain_256_mean_std"),
        help="Directory for sampled trajectories and figures.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    with args.input.open("rb") as file:
        data = pickle.load(file)

    center_points = data["center_points"].float()
    center_std = data["center_std"].float()
    if center_points.shape != center_std.shape:
        raise ValueError(f"center_points shape {center_points.shape} != center_std shape {center_std.shape}")

    sampled_diff = center_points + torch.randn_like(center_points) * center_std
    sampled_trajs = cumsum_traj(sampled_diff).detach().cpu().numpy().astype(np.float32)

    diff_path = args.output_dir / "sampled_256_diff_space_once.npy"
    traj_path = args.output_dir / "sampled_256_absolute_trajs_once.npy"
    np.save(diff_path, sampled_diff.detach().cpu().numpy().astype(np.float32))
    np.save(traj_path, sampled_trajs)

    fig, ax = plt.subplots(figsize=(9, 9))
    for traj in sampled_trajs:
        ax.plot(traj[:, 0], traj[:, 1], color="#2563eb", alpha=0.22, linewidth=1.0)
        ax.scatter(traj[-1, 0], traj[-1, 1], color="#dc2626", alpha=0.35, s=8)
    ax.scatter([0.0], [0.0], color="#111827", marker="x", s=60, label="ego")
    ax.set_title("Sampled 256 MeanFuser Anchor Trajectories")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.axis("equal")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(loc="best")
    figure_path = args.output_dir / "sampled_256_absolute_trajs_once.png"
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    metadata = {
        "input": str(args.input),
        "seed": args.seed,
        "sampled_diff_path": str(diff_path),
        "sampled_traj_path": str(traj_path),
        "figure_path": str(figure_path),
        "sampled_diff_shape": list(sampled_diff.shape),
        "sampled_traj_shape": list(sampled_trajs.shape),
        "absolute_coordinate_format": "[x, y, heading]",
    }
    meta_path = args.output_dir / "sampled_256_absolute_trajs_once_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"saved diff-space samples: {diff_path}")
    print(f"saved absolute trajectories: {traj_path}")
    print(f"saved figure: {figure_path}")
    print(f"saved metadata: {meta_path}")
    print(f"sampled_diff shape: {tuple(sampled_diff.shape)}")
    print(f"sampled_trajs shape: {sampled_trajs.shape}")


if __name__ == "__main__":
    main()