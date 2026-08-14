from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from navsim.agents.meanfuser.utils import diff_traj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert GTRS-downsampled 256 trajectory anchors to MeanFuser multi-gaussian pkl format."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/GTRS_dowmsample_256traj/gtrs_8192_downsampled_256_trajs.npy"),
        help="Path to trajectory anchors with shape [256, 8, 3].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/navtrain_256_mean_std"),
        help="Directory to write navtrain_256_mean_std.pkl and metadata.",
    )
    parser.add_argument("--output-name", type=str, default="navtrain_256_mean_std.pkl")
    parser.add_argument(
        "--noise-std",
        type=float,
        nargs=4,
        default=[0.05, 0.05, 0.01, 0.01],
        metavar=("DX", "DY", "SIN", "COS"),
        help="Small normalized noise std for [dx, dy, sin(theta), cos(theta)].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    anchors_np = np.load(args.input).astype(np.float32, copy=False)
    if anchors_np.shape != (256, 8, 3):
        raise ValueError(f"Expected input shape [256, 8, 3], got {anchors_np.shape}")

    cluster_trajs = torch.from_numpy(anchors_np).float()
    center_points = diff_traj(cluster_trajs).float()
    noise_std = torch.tensor(args.noise_std, dtype=torch.float32).view(1, 1, 4)
    center_std = noise_std.expand_as(center_points).clone()

    output_path = args.output_dir / args.output_name
    payload = {
        "cluster_trajs": cluster_trajs,
        "center_points": center_points,
        "center_std": center_std,
    }
    with output_path.open("wb") as file:
        pickle.dump(payload, file)

    metadata = {
        "input": str(args.input),
        "output": str(output_path),
        "cluster_trajs_shape": list(cluster_trajs.shape),
        "center_points_shape": list(center_points.shape),
        "center_std_shape": list(center_std.shape),
        "noise_std": args.noise_std,
    }
    metadata_path = args.output_dir / "navtrain_256_mean_std_meta.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"saved pkl: {output_path}")
    print(f"saved metadata: {metadata_path}")
    for key, value in payload.items():
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")


if __name__ == "__main__":
    main()