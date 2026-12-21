#!/usr/bin/env python3
"""Frozen-feature linear classification for any image-folder plant task."""

import argparse

import numpy as np
import torch
from sklearn.linear_model import SGDClassifier
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from plantdino_hf import encode_images, load_plantdino, load_rgb


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True, help="ImageFolder training directory")
    parser.add_argument("--test-dir", required=True, help="ImageFolder validation/test directory")
    parser.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def features(dataset, processor, model, device, batch_size, num_workers, limit):
    indices = list(range(len(dataset)))[: limit or None]
    loader = DataLoader(indices, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        persistent_workers=num_workers > 0)
    vectors, labels = [], []
    for batch_number, batch_indices in enumerate(loader, 1):
        images = [load_rgb(dataset.samples[int(index)][0]) for index in batch_indices]
        vectors.append(encode_images(images, processor, model, device).cpu().numpy())
        labels.extend(dataset.targets[int(index)] for index in batch_indices)
        if batch_number % 100 == 0:
            print(f"features: {batch_number}/{len(loader)} batches", flush=True)
    return np.concatenate(vectors), np.asarray(labels)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.model_id, device)
    train = ImageFolder(args.train_dir)
    test = ImageFolder(args.test_dir)
    if train.class_to_idx != test.class_to_idx:
        raise ValueError("Train and test ImageFolder class names must match")
    x_train, y_train = features(train, processor, model, device, args.batch_size, args.num_workers, args.max_train)
    x_test, y_test = features(test, processor, model, device, args.batch_size, args.num_workers, args.max_test)
    classifier = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, n_jobs=-1, random_state=args.seed)
    classifier.fit(x_train, y_train)
    scores = classifier.predict_proba(x_test)
    top1 = float((scores.argmax(1) == y_test).mean())
    topk = min(5, scores.shape[1])
    top5 = float(np.mean((scores.argsort(1)[:, -topk:] == y_test[:, None]).any(1)))
    print({"model": args.model_id, "top1": top1, "top5": top5, "classes": len(train.classes), "test_images": len(y_test)})


if __name__ == "__main__":
    main()
