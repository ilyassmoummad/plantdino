#!/usr/bin/env python3
"""Prepare reproducible, manifest-backed datasets for Pl@ntDINO evaluation.

The generated manifests belong outside the repository. They contain relative
paths, labels, and a shared ``classes.json``. Evaluation jobs read the manifest
instead of recursively scanning the dataset on every distributed rank.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", value)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def imagefolder_records(root: Path, directory: Path, class_to_idx: dict[str, int]) -> list[dict]:
    records: list[dict] = []
    for class_name in sorted(class_to_idx):
        class_dir = directory / class_name
        if not class_dir.is_dir():
            continue
        for image in sorted(class_dir.rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({"path": image.relative_to(root).as_posix(), "label": class_to_idx[class_name]})
    if not records:
        raise RuntimeError(f"No images found below {directory}")
    return records


def prepare_imagefolder(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve()
    if args.pool_dir:
        pool_dir = (root / args.pool_dir).resolve()
        source_classes = sorted(path.name for path in pool_dir.iterdir() if path.is_dir())
        class_to_idx = {name: index for index, name in enumerate(source_classes)}
        write_records(output / "pool.jsonl", imagefolder_records(root, pool_dir, class_to_idx))
        classes = [f"{index:05d}_{safe_name(name)}" for index, name in enumerate(source_classes)]
        write_json(output / "classes.json", {"classes": classes, "source_classes": source_classes})
        write_json(output / "metadata.json", {"root": str(root), "pool_dir": args.pool_dir})
        print(f"Prepared {output}: pool={len(source_classes)} classes")
        return
    if not args.train_dir or not args.test_dir:
        raise ValueError("imagefolder requires --train-dir and --test-dir, or --pool-dir")
    train_dir = (root / args.train_dir).resolve()
    test_dir = (root / args.test_dir).resolve()
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Expected train/test directories below {root}")
    train_classes = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    test_classes = sorted(path.name for path in test_dir.iterdir() if path.is_dir())
    all_classes = sorted(set(train_classes) | set(test_classes))
    classes = [f"{index:05d}_{safe_name(name)}" for index, name in enumerate(all_classes)]
    class_to_idx = {name: index for index, name in enumerate(all_classes)}
    write_records(output / "train.jsonl", imagefolder_records(root, train_dir, class_to_idx))
    write_records(output / "test.jsonl", imagefolder_records(root, test_dir, class_to_idx))
    write_json(output / "classes.json", {"classes": classes, "source_classes": train_classes})
    write_json(output / "metadata.json", {"root": str(root), "train_dir": args.train_dir, "test_dir": args.test_dir})
    print(f"Prepared {output}: train/test manifests, {len(classes)} classes")


def prepare_dpd(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve()
    csv_root = root / "csv" / "default"
    image_root = root / "A5_DPD_dataset_images"
    rows_by_split = {}
    train_labels = set()
    for split, filename in (("train", "train.csv"), ("test", "test.csv")):
        rows = []
        with (csv_root / filename).open(encoding="latin1", newline="") as handle:
            for row in csv.reader(handle):
                if row and len(row) >= 7:
                    rows.append((row[0].strip(), row[5].strip()))
        rows_by_split[split] = rows
        if split == "train": train_labels = {label for _, label in rows}
    labels = sorted(train_labels)
    class_to_idx = {label: i for i, label in enumerate(labels)}
    for split, rows in rows_by_split.items():
        records = []
        for image, label in rows:
            if label not in class_to_idx or not (image_root / image).is_file():
                continue
            records.append({"path": (Path("A5_DPD_dataset_images") / image).as_posix(), "label": class_to_idx[label]})
        write_records(output / f"{split}.jsonl", records)
    write_json(output / "classes.json", {"classes": labels})
    write_json(output / "metadata.json", {"root": str(root), "dataset": "deep_plant_disease"})
    print(f"Prepared {output}: DPD train/test manifests, {len(labels)} classes")


def prepare_meta_album(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve()
    metadata = next((root / name for name in ("metadata.csv", "labels.csv") if (root / name).is_file()), None)
    if metadata is None:
        raise FileNotFoundError(f"Meta-Album metadata.csv or labels.csv not found below {root}")
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = {field.lower(): field for field in reader.fieldnames or []}
        image_field = next(fields[name] for name in ("filepath", "file_name", "filename", "image_path", "image") if name in fields)
        class_field = next(fields[name] for name in ("class", "category", "label", "class_name") if name in fields)
        labels = []
        records = []
        for row in reader:
            relative = row[image_field].strip()
            image = root / relative
            if not image.is_file(): image = root / "images" / relative
            if image.is_file():
                label = row[class_field].strip()
                if label not in labels: labels.append(label)
                records.append((image.relative_to(root).as_posix(), label))
    class_to_idx = {label: i for i, label in enumerate(labels)}
    write_records(output / "pool.jsonl", [{"path": path, "label": class_to_idx[label]} for path, label in records])
    write_json(output / "classes.json", {"classes": labels})
    write_json(output / "metadata.json", {"root": str(root), "dataset": "meta_album"})
    print(f"Prepared {output}: Meta-Album pool={len(records)} images, classes={len(labels)}")


def read_inat(root: Path, split: str) -> dict:
    path = root / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing iNaturalist metadata: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_inat21_plantae(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve()
    train_json = read_inat(root, "train")
    val_json = read_inat(root, "val")
    categories = {}
    for category in train_json.get("categories", []):
        kingdom = str(category.get("kingdom", "")).lower()
        name = str(category.get("name", ""))
        if kingdom == "plantae" or name.lower().startswith("plantae_"):
            categories[int(category["id"])] = category
    if not categories:
        raise RuntimeError("No Plantae categories found in train.json")

    ordered = sorted(categories.items(), key=lambda item: item[0])
    class_to_idx = {category_id: index for index, (category_id, _) in enumerate(ordered)}
    classes = [f"{category_id:05d}_{safe_name(str(category.get('name', category_id)))}" for category_id, category in ordered]

    def split_records(data: dict, split: str) -> list[dict]:
        images = {int(image["id"]): image for image in data.get("images", [])}
        records = []
        missing = 0
        for annotation in data.get("annotations", []):
            category_id = int(annotation.get("category_id", -1))
            if category_id not in class_to_idx:
                continue
            image = images.get(int(annotation["image_id"]))
            if image is None:
                missing += 1
                continue
            filename = str(image.get("file_name", ""))
            candidates = [root / filename, root / split / filename]
            image_path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if image_path is None:
                missing += 1
                continue
            records.append({"path": image_path.relative_to(root).as_posix(), "label": class_to_idx[category_id]})
        if not records:
            raise RuntimeError(f"No Plantae images found for {split}")
        if missing:
            print(f"{split}: skipped {missing} missing or malformed entries")
        return records

    write_records(output / "train.jsonl", split_records(train_json, "train"))
    write_records(output / "test.jsonl", split_records(val_json, "val"))
    write_json(output / "classes.json", {"classes": classes, "category_ids": [category_id for category_id, _ in ordered]})
    write_json(output / "metadata.json", {"root": str(root), "dataset": "inat21_plantae", "kingdom": "Plantae"})
    print(f"Prepared {output}: {len(classes)} Plantae classes")


def paired_records(root: Path, image_dir: Path, mask_dir: Path) -> list[dict]:
    masks = {
        path.stem: path
        for path in sorted(mask_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    records = []
    for image in sorted(image_dir.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask = masks.get(image.stem)
        if mask is not None:
            records.append(
                {
                    "image": image.relative_to(root).as_posix(),
                    "mask": mask.relative_to(root).as_posix(),
                }
            )
    if not records:
        raise RuntimeError(f"No image/mask pairs found for {image_dir} and {mask_dir}")
    return records


def prepare_paired(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve()
    train = paired_records(root, root / args.train_images, root / args.train_masks)
    test = paired_records(root, root / args.test_images, root / args.test_masks)
    write_records(output / "train.jsonl", train)
    write_records(output / "test.jsonl", test)
    write_json(output / "metadata.json", {"root": str(root), "type": "paired_images_masks"})
    print(f"Prepared {output}: train={len(train)} pairs, test={len(test)} pairs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    imagefolder = subparsers.add_parser("imagefolder", help="Index train/test ImageFolder directories")
    imagefolder.add_argument("--root", type=Path, required=True)
    imagefolder.add_argument("--train-dir")
    imagefolder.add_argument("--test-dir")
    imagefolder.add_argument("--pool-dir")
    imagefolder.add_argument("--output", type=Path, required=True)
    imagefolder.set_defaults(function=prepare_imagefolder)
    dpd = subparsers.add_parser("dpd", help="Index the official Deep-Plant-Disease CSV release")
    dpd.add_argument("--root", type=Path, required=True)
    dpd.add_argument("--output", type=Path, required=True)
    dpd.set_defaults(function=prepare_dpd)
    meta = subparsers.add_parser("meta-album", help="Index Meta-Album metadata.csv/labels.csv")
    meta.add_argument("--root", type=Path, required=True)
    meta.add_argument("--output", type=Path, required=True)
    meta.set_defaults(function=prepare_meta_album)
    inat = subparsers.add_parser("inat21-plantae", help="Index original iNaturalist JSONs, filtering Plantae")
    inat.add_argument("--root", type=Path, required=True)
    inat.add_argument("--output", type=Path, required=True)
    inat.set_defaults(function=prepare_inat21_plantae)
    paired = subparsers.add_parser("paired", help="Index paired image/mask directories")
    paired.add_argument("--root", type=Path, required=True)
    paired.add_argument("--train-images", required=True)
    paired.add_argument("--train-masks", required=True)
    paired.add_argument("--test-images", required=True)
    paired.add_argument("--test-masks", required=True)
    paired.add_argument("--output", type=Path, required=True)
    paired.set_defaults(function=prepare_paired)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    arguments = parse_args()
    arguments.function(arguments)
