from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize raw GTRS-downsampled 256 trajectory anchors.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/GTRS_dowmsample_256traj/gtrs_8192_downsampled_256_trajs.npy"),
        help="Path to raw downsampled anchors with shape [256, 8, 3].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/GTRS_dowmsample_256traj"),
        help="Directory for visualization outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trajectories = np.load(args.input).astype(np.float32, copy=False)
    if trajectories.shape != (256, 8, 3):
        raise ValueError(f"Expected shape [256, 8, 3], got {trajectories.shape}")

    fig, ax = plt.subplots(figsize=(9, 9))
    for trajectory in trajectories:
        ax.plot(trajectory[:, 0], trajectory[:, 1], color="#0f766e", alpha=0.25, linewidth=1.0)
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], color="#b91c1c", alpha=0.35, s=8)
    ax.scatter([0.0], [0.0], color="#111827", marker="x", s=60, label="ego")
    ax.set_title("Raw GTRS-Downsampled 256 Trajectory Anchors")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.axis("equal")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(loc="best")
    figure_path = args.output_dir / "gtrs_8192_downsampled_256_trajs.png"
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    metadata = {
        "input": str(args.input),
        "figure_path": str(figure_path),
        "shape": list(trajectories.shape),
        "coordinate_format": "[x, y, heading]",
        "description": "Raw KMeans centers from GTRS 8192 vocabulary after 40-step to 8-step temporal downsampling.",
    }
    metadata_path = args.output_dir / "gtrs_8192_downsampled_256_trajs_vis_meta.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"saved figure: {figure_path}")
    print(f"saved metadata: {metadata_path}")
    print(f"trajectories shape: {trajectories.shape}, dtype: {trajectories.dtype}")
    print(f"range: [{float(trajectories.min())}, {float(trajectories.max())}]")


if __name__ == "__main__":
    main()