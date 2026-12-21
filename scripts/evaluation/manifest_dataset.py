"""Small manifest-backed image datasets used by the Pl@ntDINO benchmark.

Preparation is intentionally separate from evaluation. A manifest is generated
once on the login/CPU node and contains relative image paths plus integer
labels. Evaluation workers can then index it without rescanning a large
ImageFolder tree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


def read_manifest(path: str | Path) -> tuple[list[dict], list[str]]:
    manifest = Path(path)
    classes_path = manifest.with_name("classes.json")
    if not classes_path.is_file():
        raise FileNotFoundError(f"Missing class metadata next to manifest: {classes_path}")
    metadata = json.loads(classes_path.read_text(encoding="utf-8"))
    classes = [str(value) for value in metadata["classes"]]
    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest is empty: {manifest}")
    return records, classes


class ManifestImageDataset(Dataset):
    """ImageFolder-compatible dataset backed by a prepared JSONL manifest."""

    def __init__(
        self,
        manifest: str | Path,
        root: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.manifest = Path(manifest)
        self.root = Path(root)
        self.records, self.classes = read_manifest(self.manifest)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.targets = [int(record["label"]) for record in self.records]
        self.samples = [
            (str(self.root / record["path"]), int(record["label"]))
            for record in self.records
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image_path = self.root / record["path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(record["label"])


def dataset_from_manifest_or_imagefolder(
    *,
    manifest: str | None,
    imagefolder_dir: str | None,
    root: str | Path,
    transform: Callable | None = None,
):
    if manifest:
        return ManifestImageDataset(manifest, root, transform)
    if not imagefolder_dir:
        raise ValueError("Provide either a manifest or an ImageFolder directory")
    from torchvision.datasets import ImageFolder

    return ImageFolder(imagefolder_dir, transform=transform)
