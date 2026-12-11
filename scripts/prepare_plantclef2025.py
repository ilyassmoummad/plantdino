#!/usr/bin/env python3
"""Validate and summarize the shared PlantCLEF single-plant training set."""

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--csv", default="PlantCLEF2024singleplanttrainingdata.csv")
    args = parser.parse_args()
    csv_path = args.root / args.csv
    image_root = args.root / "images_max_side_800"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if not image_root.is_dir():
        raise FileNotFoundError(image_root)
    frame = pd.read_csv(csv_path, sep=";")
    frame["learn_tag"] = frame["learn_tag"].astype(str).str.strip().str.casefold()
    print(f"PlantCLEF metadata: {len(frame):,} rows")
    print(f"Training rows: {(frame['learn_tag'].isin({'train', 'training'})).sum():,}")
    print(f"Validation rows: {(frame['learn_tag'].isin({'val', 'valid', 'validation'})).sum():,}")
    print(f"Species: {frame['species_id'].nunique():,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
