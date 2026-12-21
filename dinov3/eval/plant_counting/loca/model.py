"""LOCA counting head with a frozen DINOv3 spatial-token backbone."""

import torch
from torch import nn
from torch.nn import functional as F

from .ope import OPEModule
from .positional_encoding import PositionalEncodingsFixed
from .regression_head import DensityMapRegressor
from .transformer import TransformerEncoder


class DinoLOCA(nn.Module):
    """Published LOCA head with only the feature extractor replaced by DINOv3."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_dim: int,
        *,
        image_size: int = 512,
        backbone_patch_size: int = 16,
        feature_reduction: int = 16,
        num_encoder_layers: int = 3,
        num_ope_iterative_steps: int = 3,
        num_objects: int = 3,
        emb_dim: int = 256,
        num_heads: int = 8,
        kernel_dim: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.image_size = image_size
        self.backbone_patch_size = backbone_patch_size
        self.reduction = feature_reduction
        self.emb_dim = emb_dim
        self.num_objects = num_objects
        self.kernel_dim = kernel_dim

        self.input_proj = nn.Conv2d(backbone_dim, emb_dim, kernel_size=1)
        self.encoder = TransformerEncoder(
            num_encoder_layers, emb_dim, num_heads, dropout, 1e-5, 8, True, nn.GELU, True
        )
        self.ope = OPEModule(
            num_ope_iterative_steps,
            emb_dim,
            kernel_dim,
            num_objects,
            num_heads,
            feature_reduction,
            1e-5,
            8,
            True,
            nn.GELU,
            True,
            False,
        )
        self.regression_head = DensityMapRegressor(emb_dim, feature_reduction)
        self.aux_heads = nn.ModuleList(
            DensityMapRegressor(emb_dim, feature_reduction) for _ in range(num_ope_iterative_steps - 1)
        )
        self.pos_emb = PositionalEncodingsFixed(emb_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _backbone_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tokens = self.backbone.forward_features(images)["x_norm_patchtokens"]
        # External ViTs may pad to the next complete patch (e.g. 512 -> 518
        # for patch-14 backbones). Match that ceil-sized token grid while the
        # density prediction is resized back to the original image below.
        height = (images.shape[-2] + self.backbone_patch_size - 1) // self.backbone_patch_size
        width = (images.shape[-1] + self.backbone_patch_size - 1) // self.backbone_patch_size
        if tokens.shape[1] != height * width:
            raise ValueError(
                f"DINO patch-token count {tokens.shape[1]} does not match the {height}x{width} input grid"
            )
        features = tokens.transpose(1, 2).reshape(images.shape[0], tokens.shape[2], height, width)

        # Keep the LOCA probe identical for every frozen backbone.  Native
        # patch grids (14, 16 or 32) are resampled to the published stride-16
        # LOCA geometry before ROIAlign/OPE and density regression.  Letting
        # the backbone patch size select the LOCA reduction changes both the
        # exemplar geometry and the number of decoder layers, confounding a
        # backbone comparison.
        target_height = images.shape[-2] // self.reduction
        target_width = images.shape[-1] // self.reduction
        if features.shape[-2:] != (target_height, target_width):
            features = F.interpolate(
                features,
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            )
        return features

    def forward(self, images: torch.Tensor, boxes: torch.Tensor):
        feature_map = self.input_proj(self._backbone_features(images))
        batch_size, _, height, width = feature_map.shape
        position = self.pos_emb(batch_size, height, width, feature_map.device).flatten(2).permute(2, 0, 1)
        source = feature_map.flatten(2).permute(2, 0, 1)
        encoded = self.encoder(source, position, src_key_padding_mask=None, src_mask=None)
        encoded_map = encoded.permute(1, 2, 0).reshape(batch_size, self.emb_dim, height, width)
        prototypes = self.ope(encoded_map, position, boxes)

        outputs = []
        for step, prototype in enumerate(prototypes):
            kernels = (
                prototype.permute(1, 0, 2)
                .reshape(batch_size, self.num_objects, self.kernel_dim, self.kernel_dim, -1)
                .permute(0, 1, 4, 2, 3)
                .flatten(0, 2)[:, None]
            )
            response = F.conv2d(
                torch.cat([encoded_map] * self.num_objects, dim=1).flatten(0, 1).unsqueeze(0),
                kernels,
                padding=self.kernel_dim // 2,
                groups=kernels.shape[0],
            ).view(batch_size, self.num_objects, self.emb_dim, height, width).max(dim=1)[0]
            head = self.regression_head if step == len(prototypes) - 1 else self.aux_heads[step]
            density = head(response)
            if density.shape[-2:] != images.shape[-2:]:
                original_sum = density.sum(dim=(-2, -1), keepdim=True)
                density = F.interpolate(density, size=images.shape[-2:], mode="bilinear", align_corners=False)
                density = density * (original_sum / density.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
            outputs.append(density)
        return outputs[-1], outputs[:-1]
