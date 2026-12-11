#!/usr/bin/env python3
"""Image retrieval mAP@all using PlantDINO global embeddings."""

import argparse

import numpy as np
import torch

from plantdino_hf import encode_images, image_files, load_plantdino, load_rgb


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-dir", required=True)
    parser.add_argument("--query-dir", required=True)
    parser.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-database", type=int, default=0)
    parser.add_argument("--max-query", type=int, default=0)
    return parser.parse_args()


def labeled_files(root, limit=0):
    root = root.rstrip("/")
    files = image_files(root)
    labels = [path.relative_to(root).parts[0] for path in files]
    return files[: limit or None], np.asarray(labels[: limit or None])


def encode(paths, processor, model, device, batch_size):
    outputs = []
    for start in range(0, len(paths), batch_size):
        images = [load_rgb(path) for path in paths[start : start + batch_size]]
        outputs.append(encode_images(images, processor, model, device).cpu().numpy())
    vectors = np.concatenate(outputs)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_plantdino(args.model_id, device)
    database_paths, database_labels = labeled_files(args.database_dir, args.max_database)
    query_paths, query_labels = labeled_files(args.query_dir, args.max_query)
    database = encode(database_paths, processor, model, device, args.batch_size)
    queries = encode(query_paths, processor, model, device, args.batch_size)
    average_precisions = []
    for query, label in zip(queries, query_labels):
        ranking = np.argsort(-(database @ query))
        relevant = database_labels[ranking] == label
        count = int(relevant.sum())
        if count == 0:
            continue
        precision = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
        average_precisions.append(float((precision * relevant).sum() / count))
    print({"model": args.model_id, "mAP@all": float(np.mean(average_precisions)), "queries": len(average_precisions)})


if __name__ == "__main__":
    main()
