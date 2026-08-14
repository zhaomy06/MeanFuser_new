from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


DEFAULT_INDICES = (4, 9, 14, 19, 24, 29, 34, 39)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Downsample the GTRS trajectory vocabulary to 256 NAVSIM 8-step trajectory anchors."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/GTRS/traj_final/8192.npy"),
        help="Path to the GTRS trajectory vocabulary, expected shape [8192, 40, 3].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/zhaomy/code/MeanFuser/tools/GTRS_dowmsample_256traj"),
        help="Directory to save the downsampled vocabulary and metadata.",
    )
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=list(DEFAULT_INDICES),
        help="40-step indices used to sample the 8 NAVSIM future poses.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-init", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gtrs_vocab = np.load(args.input)
    if gtrs_vocab.ndim != 3 or gtrs_vocab.shape[-1] != 3:
        raise ValueError(f"Expected input shape [N, T, 3], got {gtrs_vocab.shape}")

    indices = np.asarray(args.indices, dtype=np.int64)
    if len(indices) != 8:
        raise ValueError(f"Expected exactly 8 indices, got {len(indices)}: {indices.tolist()}")
    if indices.min() < 0 or indices.max() >= gtrs_vocab.shape[1]:
        raise ValueError(f"Indices {indices.tolist()} are out of range for horizon {gtrs_vocab.shape[1]}")

    navsim_8step_vocab = gtrs_vocab[:, indices, :].astype(np.float32, copy=False)
    flat_vocab = navsim_8step_vocab.reshape(navsim_8step_vocab.shape[0], -1)

    kmeans = KMeans(
        n_clusters=args.vocab_size,
        init="k-means++",
        n_init=args.n_init,
        random_state=args.seed,
        verbose=1,
    )
    kmeans.fit(flat_vocab)

    anchors = kmeans.cluster_centers_.reshape(args.vocab_size, len(indices), 3).astype(np.float32)
    output_path = args.output_dir / f"gtrs_8192_downsampled_{args.vocab_size}_trajs.npy"
    np.save(output_path, anchors)

    metadata = {
        "input": str(args.input),
        "output": str(output_path),
        "input_shape": list(gtrs_vocab.shape),
        "sampled_shape": list(navsim_8step_vocab.shape),
        "output_shape": list(anchors.shape),
        "indices": indices.tolist(),
        "vocab_size": args.vocab_size,
        "seed": args.seed,
        "n_init": args.n_init,
        "inertia": float(kmeans.inertia_),
    }
    metadata_path = args.output_dir / f"gtrs_8192_downsampled_{args.vocab_size}_trajs_meta.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"saved anchors: {output_path}")
    print(f"saved metadata: {metadata_path}")
    print(f"anchors shape: {anchors.shape}, dtype: {anchors.dtype}")


if __name__ == "__main__":
    main()