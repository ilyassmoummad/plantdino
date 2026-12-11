"""PlantCLEF 2024/2025/2026 single-plant training data adapter."""

from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from .decoders import ImageDataDecoder, TargetDecoder
from .extended import ExtendedVisionDataset


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class PlantCLEF2025(ExtendedVisionDataset):
    """CSV-backed adapter for the shared PlantCLEF single-plant dataset.

    PlantCLEF 2024, 2025, and 2026 use the same single-plant training set.
    Images are expected under ``images_max_side_800/<species_id>/`` and the
    metadata file is the official semicolon-separated training CSV.
    """

    Split = _Split

    def __init__(
        self,
        *,
        split: _Split,
        root: str,
        extra: Optional[str] = None,
        csv_path: str = "PlantCLEF2024singleplanttrainingdata.csv",
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            image_decoder=ImageDataDecoder,
            target_decoder=TargetDecoder,
        )
        self.split = split
        self.image_root = Path(root) / "images_max_side_800"
        metadata = pd.read_csv(Path(root) / csv_path, sep=";")
        required = {"image_name", "species_id", "species", "learn_tag"}
        missing = required.difference(metadata.columns)
        if missing:
            raise ValueError(f"PlantCLEF metadata is missing columns: {sorted(missing)}")
        metadata["learn_tag"] = metadata["learn_tag"].astype(str).str.strip().str.casefold()
        class_ids = sorted(metadata["species_id"].dropna().astype(int).unique().tolist())
        if split == _Split.TRAIN:
            metadata = metadata[metadata["learn_tag"].isin({"train", "training"})]
        elif split == _Split.VAL:
            metadata = metadata[metadata["learn_tag"].isin({"val", "valid", "validation"})]
        elif split == _Split.TEST:
            raise NotImplementedError("The unlabeled challenge split is not used for pretraining")
        self._metadata = metadata.reset_index(drop=True)
        self._class_index = {species_id: index for index, species_id in enumerate(class_ids)}

    @property
    def num_classes(self) -> int:
        return len(self._class_index)

    def __len__(self) -> int:
        return len(self._metadata)

    def get_image_data(self, index: int) -> bytes:
        row = self._metadata.iloc[index]
        path = self.image_root / str(int(row["species_id"])) / str(row["image_name"])
        if not path.is_file():
            raise FileNotFoundError(f"PlantCLEF image not found: {path}")
        return path.read_bytes()

    def get_target(self, index: int) -> int:
        species_id = int(self._metadata.iloc[index]["species_id"])
        return self._class_index[species_id]

    def get_targets(self):
        return self._metadata["species_id"].map(self._class_index).to_numpy()
