"""Small helpers for evaluating a private PlantDINO Transformers checkpoint."""

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_plantdino(model_id: str, device: torch.device):
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    return processor, model


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def image_files(root: str | Path) -> list[Path]:
    return sorted(path for path in Path(root).rglob("*") if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS)


def model_output(output, model):
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        pooled = output.last_hidden_state[:, 0]
    n_register = int(getattr(model.config, "num_register_tokens", 0))
    tokens = output.last_hidden_state[:, 1 + n_register :]
    return pooled, tokens


@torch.inference_mode()
def encode_images(images, processor, model, device: torch.device, *, dense: bool = False):
    inputs = processor(images=images, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    output = model(**inputs)
    pooled, tokens = model_output(output, model)
    return (pooled, tokens) if dense else pooled
