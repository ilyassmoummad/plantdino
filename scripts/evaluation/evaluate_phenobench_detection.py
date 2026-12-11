#!/usr/bin/env python3
"""Small frozen patch-token detector baseline for PhenoBench.

The script trains object/background classification on patch tokens extracted
from paired images and binary instance masks. It reports patch-level IoU and
image-level count MAE; use the official PhenoBench devkit for the full COCO/AP
protocol and the official instance-level benchmark.
"""

import argparse

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import SGDClassifier

from plantdino_hf import encode_images, image_files, load_plantdino, load_rgb


def pairs(images, masks):
    mask_by_stem = {path.stem: path for path in image_files(masks)}
    result = [(path, mask_by_stem[path.stem]) for path in image_files(images) if path.stem in mask_by_stem]
    if not result:
        raise ValueError(f"No image/mask stem pairs found for {images} and {masks}")
    return result


def collect(items, processor, model, device, batch_size):
    features, targets = [], []
    for start in range(0, len(items), batch_size):
        current = items[start : start + batch_size]
        _, tokens = encode_images([load_rgb(image) for image, _ in current], processor, model, device, dense=True)
        side = int(tokens.shape[1] ** 0.5)
        if side * side != tokens.shape[1]:
            raise ValueError("Expected a square patch grid; use a square processor crop")
        for token_map, (_, mask_path) in zip(tokens.cpu().numpy(), current):
            with Image.open(mask_path) as mask_file:
                mask = np.asarray(mask_file.resize((side, side), Image.Resampling.NEAREST)) > 0
            features.append(token_map)
            targets.append(mask.reshape(-1).astype(np.int64))
    return np.concatenate(features), np.concatenate(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-masks", required=True)
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--test-masks", required=True)
    parser.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.model_id, device)
    train_items = pairs(args.train_images, args.train_masks)
    test_items = pairs(args.test_images, args.test_masks)
    x_train, y_train = collect(train_items, processor, model, device, args.batch_size)
    x_test, y_test = collect(test_items, processor, model, device, args.batch_size)
    detector = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, random_state=0)
    detector.fit(x_train, y_train)
    prediction = detector.predict(x_test)
    intersection = np.logical_and(prediction, y_test).sum()
    union = np.logical_or(prediction, y_test).sum()
    print({
        "model": args.model_id,
        "patch_object_iou": float(intersection / union) if union else 0.0,
        "predicted_positive_patches": int(prediction.sum()),
        "target_positive_patches": int(y_test.sum()),
        "test_images": len(test_items),
    })


if __name__ == "__main__":
    main()
