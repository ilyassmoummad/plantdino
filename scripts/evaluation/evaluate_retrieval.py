#!/usr/bin/env python3
"""Image retrieval mAP@all using PlantDINO global embeddings."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plantdino_checkpoint import encode_images, image_files, load_plantdino, load_rgb
from manifest_dataset import read_manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-dir")
    parser.add_argument("--query-dir")
    parser.add_argument("--database-manifest")
    parser.add_argument("--query-manifest")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-database", type=int, default=0)
    parser.add_argument("--max-query", type=int, default=0)
    args = parser.parse_args()
    for manifest, directory, name in (
        (args.database_manifest, args.database_dir, "database"),
        (args.query_manifest, args.query_dir, "query"),
    ):
        if bool(manifest) == bool(directory):
            parser.error(f"provide exactly one of --{name}-manifest or --{name}-dir")
    return args


def labeled_files(root, limit=0, manifest=None, data_root="."):
    if manifest:
        records, classes = read_manifest(manifest)
        base = Path(data_root)
        paths = [base / record["path"] for record in records]
        labels = np.asarray([classes[int(record["label"])] for record in records])
        return paths[: limit or None], labels[: limit or None]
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
    processor, model = load_plantdino(args.checkpoint, args.config_file, device)
    database_paths, database_labels = labeled_files(args.database_dir, args.max_database, args.database_manifest, args.data_root)
    query_paths, query_labels = labeled_files(args.query_dir, args.max_query, args.query_manifest, args.data_root)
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
    print({"checkpoint": args.checkpoint, "mAP@all": float(np.mean(average_precisions)), "queries": len(average_precisions)})


if __name__ == "__main__":
    main()
