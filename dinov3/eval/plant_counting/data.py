"""TPC-268 loader following the official annotation and LOCA preprocessing protocols."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TVF


class TPC268CountingDataset(Dataset):
    def __init__(
        self,
        root: str,
        extra: str,
        split: str,
        *,
        image_size: int = 512,
        num_objects: int = 3,
        tiling_probability: float = 0.5,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported TPC-268 split: {split}")
        self.root = Path(root)
        self.extra = Path(extra)
        self.split = split
        self.image_size = image_size
        self.num_objects = num_objects
        self.tiling_probability = tiling_probability
        self.horizontal_flip_probability = 0.5
        self.resize = T.Resize((image_size, image_size))
        self.jitter = T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8)
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        split_path = self.extra / "splits" / f"tpc268_{split}.txt"
        self.image_paths = [
            line.strip().replace("\\", "/") for line in split_path.read_text().splitlines() if line.strip()
        ]
        self.annotations = json.loads((self.extra / "annotations" / "tpc268_annotations.json").read_text())
        self.density_root = self.extra / "density_maps_512"

    def __len__(self) -> int:
        return len(self.image_paths)

    def _tile(self, image, boxes, density):
        y_tiles, x_tiles = torch.rand(1) + 1, torch.rand(1) + 1
        tile_count = max(int(x_tiles.ceil()), int(y_tiles.ceil()))
        flips = torch.rand(tile_count, tile_count)

        def tile_tensor(tensor, jitter=None):
            rows = []
            for row in range(tile_count):
                columns = []
                for column in range(tile_count):
                    value = jitter(tensor) if jitter is not None else tensor
                    if flips[row, column] < self.horizontal_flip_probability:
                        value = TVF.hflip(value)
                    columns.append(value)
                rows.append(torch.cat(columns, dim=-1))
            return torch.cat(rows, dim=-2)

        image = tile_tensor(image, self.jitter)
        image = self.resize(image[..., : int(y_tiles * self.image_size), : int(x_tiles * self.image_size)])
        density = tile_tensor(density)
        density = density[..., : int(y_tiles * self.image_size), : int(x_tiles * self.image_size)]
        original_count = density.sum()
        density = self.resize(density)
        density *= original_count / density.sum().clamp_min(1e-12)
        if flips[0, 0] < self.horizontal_flip_probability:
            boxes[:, [0, 2]] = self.image_size - boxes[:, [2, 0]]
        boxes = boxes / torch.tensor([x_tiles, y_tiles, x_tiles, y_tiles])
        return image, boxes, density

    def __getitem__(self, index: int):
        relative_path = self.image_paths[index]
        filename = Path(relative_path).name
        image = Image.open(self.root / relative_path).convert("RGB")
        width, height = image.size
        image = self.resize(T.ToTensor()(image))
        annotation = self.annotations[filename]
        polygons = torch.tensor(annotation["box_examples_coordinates"], dtype=torch.float32)[:3]
        boxes = torch.stack(
            (
                polygons[:, :, 0].min(1).values,
                polygons[:, :, 1].min(1).values,
                polygons[:, :, 0].max(1).values,
                polygons[:, :, 1].max(1).values,
            ),
            dim=1,
        )[: self.num_objects]
        boxes = boxes / torch.tensor([width, height, width, height]) * self.image_size
        density = torch.from_numpy(np.load(self.density_root / f"{Path(filename).stem}.npy")).unsqueeze(0)

        tiled = False
        if self.split == "train" and torch.rand(1) < self.tiling_probability:
            tiled = True
            image, boxes, density = self._tile(image, boxes, density)
        if self.split == "train" and not tiled:
            image = self.jitter(image)
        if self.split == "train" and not tiled and torch.rand(1) < self.horizontal_flip_probability:
            image = TVF.hflip(image)
            density = TVF.hflip(density)
            boxes[:, [0, 2]] = self.image_size - boxes[:, [2, 0]]
        image = self.normalize(image)
        return image, boxes, density, filename
