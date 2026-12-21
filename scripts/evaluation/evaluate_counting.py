#!/usr/bin/env python3
"""Simple image-level count regression from PlantDINO global embeddings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from plantdino_checkpoint import encode_images, load_plantdino, load_rgb


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True, help="CSV with image and count columns")
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--count-column", default="count")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=1.0)
    return parser.parse_args()


def encode_frame(frame, args, processor, model, device):
    paths = [args.image_root / str(value) for value in frame[args.image_column]]
    vectors = []
    for start in range(0, len(paths), args.batch_size):
        vectors.append(encode_images([load_rgb(path) for path in paths[start : start + args.batch_size]], processor, model, device).cpu().numpy())
    return np.concatenate(vectors)


def main():
    args = parse_args()
    args.image_root = Path(args.image_root)
    train = pd.read_csv(args.train_csv)
    test = pd.read_csv(args.test_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.checkpoint, args.config_file, device)
    x_train = encode_frame(train, args, processor, model, device)
    x_test = encode_frame(test, args, processor, model, device)
    regressor = Ridge(alpha=args.alpha).fit(x_train, train[args.count_column].to_numpy())
    prediction = np.maximum(0, regressor.predict(x_test))
    target = test[args.count_column].to_numpy()
    print({"checkpoint": args.checkpoint, "mae": float(np.abs(prediction - target).mean()), "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))), "test_images": len(target)})


if __name__ == "__main__":
    main()
