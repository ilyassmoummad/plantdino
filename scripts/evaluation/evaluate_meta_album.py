#!/usr/bin/env python3
"""Simple 1/5-shot evaluation for a Meta-Album plant dataset."""

import argparse
import random

import numpy as np
import torch
from torchvision.datasets import ImageFolder

from plantdino_hf import encode_images, load_plantdino, load_rgb


def _features(dataset, processor, model, device, batch_size):
    vectors = []
    for start in range(0, len(dataset.samples), batch_size):
        paths = [path for path, _ in dataset.samples[start : start + batch_size]]
        vectors.append(encode_images([load_rgb(path) for path in paths], processor, model, device).cpu())
    return torch.cat(vectors)


def _evaluate(features, labels, shots, tries, seed):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    scores = []
    for trial in range(tries):
        rng = random.Random(seed + trial)
        support, query = [], []
        for class_id in classes:
            indices = np.flatnonzero(labels == class_id).tolist()
            if len(indices) <= shots:
                raise ValueError(f"Class {class_id} needs more than {shots} images")
            rng.shuffle(indices)
            support.extend(indices[:shots])
            query.extend(indices[shots:])
        support_features = features[support].reshape(len(classes), shots, -1).mean(1)
        support_features = torch.nn.functional.normalize(support_features, dim=1)
        query_features = torch.nn.functional.normalize(features[query], dim=1)
        prediction = (query_features @ support_features.T).argmax(1).numpy()
        scores.append(float(np.mean(prediction == np.searchsorted(classes, labels[query]))))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("plantnet", "med_leaf", "plantdoc"), required=True)
    parser.add_argument("--data-dir", required=True, help="ImageFolder pool for the selected Meta-Album dataset")
    parser.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m")
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--tries", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.model_id, device)
    dataset = ImageFolder(args.data_dir)
    features = _features(dataset, processor, model, device, args.batch_size)
    for shots in args.shots:
        mean, std = _evaluate(features, dataset.targets, shots, args.tries, args.seed)
        print({"dataset": args.dataset, "shots": shots, "top1": mean, "std": std, "images": len(dataset)})


if __name__ == "__main__":
    main()
