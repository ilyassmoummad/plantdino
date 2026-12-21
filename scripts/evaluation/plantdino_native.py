"""Native Pl@ntDINO checkpoint helpers for downstream evaluation."""
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from dinov3.configs import DinoV3SetupArgs
from dinov3.configs.config import get_cfg_from_args
from dinov3.models import build_model_for_eval

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def load_plantdino(checkpoint: str, config_file: str, device: torch.device):
    setup = DinoV3SetupArgs(config_file=config_file, pretrained_weights=checkpoint, output_dir="", opts=[])
    cfg = get_cfg_from_args(setup, strict=False)
    cfg.optim.scaling_rule = "none"
    model = build_model_for_eval(cfg, checkpoint).to(device).eval()
    processor = Compose([Resize(256), CenterCrop(224), ToTensor(), Normalize((0.442, 0.469, 0.326), (0.235, 0.221, 0.232))])
    return processor, model

def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")

def image_files(root: str | Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS)

@torch.inference_mode()
def encode_images(images, processor, model, device: torch.device, *, dense: bool = False):
    inputs = torch.stack([processor(image) for image in images]).to(device)
    output = model.forward_features(inputs)
    pooled, tokens = output["x_norm_clstoken"], output["x_norm_patchtokens"]
    return (pooled, tokens) if dense else pooled
