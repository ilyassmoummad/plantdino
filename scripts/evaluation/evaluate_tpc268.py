#!/usr/bin/env python3
"""Evaluate Pl@ntDINO on TPC-268 with the official LOCA protocol."""

from __future__ import annotations

import argparse

from dinov3.eval.plant_counting.run import main as run_counting


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", required=True, help="TPC-268 image root")
    parser.add_argument("--extra", required=True, help="TPC-268 splits, annotations, and density-map root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-objects", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    overrides = [
        f"model.config_file={args.config_file}",
        f"model.pretrained_weights={args.checkpoint}",
        f"output_dir={args.output_dir}",
        f"data.root={args.root}",
        f"data.extra={args.extra}",
        f"data.image_size={args.image_size}",
        f"data.batch_size={args.batch_size}",
        f"data.num_workers={args.num_workers}",
        f"data.num_objects={args.num_objects}",
        f"train.epochs={args.epochs}",
        f"train.lr={args.learning_rate}",
    ]
    return run_counting(overrides)


if __name__ == "__main__":
    raise SystemExit(main())
