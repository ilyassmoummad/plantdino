#!/usr/bin/env python3
"""Simple patch-token linear segmentation probe for paired image/mask folders."""

import argparse

import numpy as np
import torch
from sklearn.linear_model import SGDClassifier

from plantdino_hf import encode_images, image_files, load_plantdino, load_rgb


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-masks", required=True)
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--test-masks", required=True)
    parser.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def paired(image_root, mask_root, limit):
    masks = {path.stem: path for path in image_files(mask_root)}
    pairs = [(path, masks[path.stem]) for path in image_files(image_root) if path.stem in masks]
    return pairs[: limit or None]


def collect(pairs, processor, model, device, batch_size):
    features, labels = [], []
    for start in range(0, len(pairs), batch_size):
        current = pairs[start : start + batch_size]
        images = [load_rgb(image) for image, _ in current]
        _, tokens = encode_images(images, processor, model, device, dense=True)
        side = int(tokens.shape[1] ** 0.5)
        if side * side != tokens.shape[1]:
            raise ValueError("Expected a square patch grid; use a square processor crop")
        for token_map, (_, mask_path) in zip(tokens.cpu(), current):
            from PIL import Image

            with Image.open(mask_path) as mask_file:
                mask = mask_file.convert("L").resize((side, side), Image.Resampling.NEAREST)
            features.append(token_map.numpy())
            labels.append(np.asarray(mask, dtype=np.int64).reshape(-1))
    return np.concatenate(features), np.concatenate(labels)


def mean_iou(target, prediction, classes):
    scores = []
    for class_index in range(classes):
        intersection = np.logical_and(target == class_index, prediction == class_index).sum()
        union = np.logical_or(target == class_index, prediction == class_index).sum()
        if union:
            scores.append(intersection / union)
    return float(np.mean(scores)) if scores else 0.0


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.model_id, device)
    train_pairs = paired(args.train_images, args.train_masks, args.max_images)
    test_pairs = paired(args.test_images, args.test_masks, args.max_images)
    x_train, y_train = collect(train_pairs, processor, model, device, args.batch_size)
    x_test, y_test = collect(test_pairs, processor, model, device, args.batch_size)
    classifier = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, n_jobs=-1)
    classifier.fit(x_train, y_train)
    prediction = classifier.predict(x_test)
    print({"model": args.model_id, "mIoU": mean_iou(y_test, prediction, args.classes), "test_images": len(test_pairs)})


if __name__ == "__main__":
    main()
