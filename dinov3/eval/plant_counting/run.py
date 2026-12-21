"""Train and evaluate a frozen-DINOv3 LOCA probe on TPC-268."""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import MISSING
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

import dinov3.distributed as distributed
from dinov3.eval.helpers import args_dict_to_dataclass, cli_parser, write_results
from dinov3.eval.setup import ModelConfig, load_model_and_context
from dinov3.run.init import job_context

from .data import TPC268CountingDataset
from .loca import DinoLOCA


logger = logging.getLogger("dinov3")
RESULTS_FILENAME = "results-tpc268-counting.csv"


@dataclass
class DataConfig:
    root: str = MISSING
    extra: str = MISSING
    image_size: int = 512
    batch_size: int = 1
    num_workers: int = 8
    num_objects: int = 3
    tiling_probability: float = 0.5


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lr_drop: int = 200
    max_grad_norm: float = 0.1
    aux_weight: float = 0.3


@dataclass
class LOCAConfig:
    embedding_dim: int = 256
    num_heads: int = 8
    kernel_dim: int = 3
    encoder_layers: int = 3
    adaptation_steps: int = 3
    dropout: float = 0.1
    feature_reduction: int = 16


@dataclass
class CountingConfig:
    model: ModelConfig
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loca: LOCAConfig = field(default_factory=LOCAConfig)
    output_dir: str = ""


def _backbone_dimension(backbone) -> int:
    for attribute in ("embed_dim", "num_features"):
        value = getattr(backbone, attribute, None)
        if isinstance(value, int):
            return value
    raise ValueError("Could not infer DINO backbone embedding dimension")


def _head_state_dict(model):
    module = model.module if isinstance(model, DistributedDataParallel) else model
    return {name: tensor.cpu() for name, tensor in module.state_dict().items() if not name.startswith("backbone.")}


def _make_loader(config: CountingConfig, split: str, shuffle: bool):
    dataset = TPC268CountingDataset(
        config.data.root,
        config.data.extra,
        split,
        image_size=config.data.image_size,
        num_objects=config.data.num_objects,
        tiling_probability=config.data.tiling_probability if split == "train" else 0,
    )
    sampler = DistributedSampler(dataset, shuffle=shuffle)
    loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=split == "train",
        persistent_workers=config.data.num_workers > 0,
    )
    return dataset, sampler, loader


@torch.inference_mode()
def evaluate(model, loader, dataset_size: int, autocast_dtype, split: str):
    model.eval()
    totals = torch.zeros(5, dtype=torch.float64, device="cuda")
    for images, boxes, density, _ in loader:
        images, boxes, density = images.cuda(non_blocking=True), boxes.cuda(non_blocking=True), density.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=autocast_dtype):
            prediction, _ = model(images, boxes)
        truth = density.flatten(1).sum(1).double()
        estimate = prediction.flatten(1).sum(1).double()
        if not torch.isfinite(estimate).all():
            raise FloatingPointError(f"Non-finite TPC-268 {split} count prediction")
        error = estimate - truth
        totals += torch.stack((error.abs().sum(), error.square().sum(), truth.sum(), truth.square().sum(), torch.tensor(float(len(truth)), device="cuda")))
    dist.all_reduce(totals)
    absolute, squared, target_sum, target_squared_sum, count = totals.tolist()
    if round(count) != dataset_size:
        raise RuntimeError(f"Distributed {split} evaluation saw {count} samples, expected {dataset_size}")
    mae = absolute / count
    rmse = math.sqrt(squared / count)
    total_variance = target_squared_sum - target_sum * target_sum / count
    r2 = 1.0 - squared / total_variance
    return {f"{split}_mae": mae, f"{split}_rmse": rmse, f"{split}_r2": r2}


def train_and_evaluate(config: CountingConfig, backbone, autocast_dtype):
    model = DinoLOCA(
        backbone,
        _backbone_dimension(backbone),
        image_size=config.data.image_size,
        backbone_patch_size=getattr(backbone, "patch_size", 16),
        feature_reduction=config.loca.feature_reduction,
        num_encoder_layers=config.loca.encoder_layers,
        num_ope_iterative_steps=config.loca.adaptation_steps,
        num_objects=config.data.num_objects,
        emb_dim=config.loca.embedding_dim,
        num_heads=config.loca.num_heads,
        kernel_dim=config.loca.kernel_dim,
        dropout=config.loca.dropout,
    ).cuda()
    local_rank = torch.cuda.current_device()
    model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    train_set, train_sampler, train_loader = _make_loader(config, "train", True)
    val_set, _, val_loader = _make_loader(config, "val", False)
    test_set, _, test_loader = _make_loader(config, "test", False)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.train.lr, weight_decay=config.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config.train.lr_drop, gamma=0.25)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best-counting-head.pth"
    best_mae = float("inf")

    for epoch in range(1, config.train.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        loss_total = torch.zeros(1, device="cuda")
        for images, boxes, density, _ in train_loader:
            images, boxes, density = images.cuda(non_blocking=True), boxes.cuda(non_blocking=True), density.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=autocast_dtype):
                prediction, auxiliary = model(images, boxes)
                object_count = density.sum().detach()
                dist.all_reduce(object_count)
                main_loss = (prediction - density).square().sum() / object_count.clamp_min(1)
                auxiliary_loss = sum(
                    config.train.aux_weight * (output - density).square().sum() / object_count.clamp_min(1)
                    for output in auxiliary
                )
                loss = main_loss + auxiliary_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite TPC-268 loss at epoch {epoch}; "
                    "the counting probe diverged and no result should be reported"
                )
            loss.backward()
            if config.train.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(parameters, config.train.max_grad_norm)
            optimizer.step()
            loss_total += main_loss.detach()
        scheduler.step()
        dist.all_reduce(loss_total)
        val_results = evaluate(model, val_loader, len(val_set), autocast_dtype, "val")
        if distributed.is_main_process():
            logger.info(
                "TPC-268 epoch %d/%d loss %.5f val MAE %.3f RMSE %.3f R2 %.4f",
                epoch,
                config.train.epochs,
                loss_total.item() / (len(train_loader) * distributed.get_world_size()),
                val_results["val_mae"],
                val_results["val_rmse"],
                val_results["val_r2"],
            )
            if val_results["val_mae"] < best_mae:
                best_mae = val_results["val_mae"]
                torch.save({"epoch": epoch, "val_mae": best_mae, "head": _head_state_dict(model)}, checkpoint_path)
        dist.barrier()

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.module.load_state_dict(checkpoint["head"], strict=False)
    results = {"protocol_version": 2.0, "best_epoch": float(checkpoint["epoch"])}
    results.update(evaluate(model, val_loader, len(val_set), autocast_dtype, "val"))
    results.update(evaluate(model, test_loader, len(test_set), autocast_dtype, "test"))
    if distributed.is_main_process():
        write_results(results, config.output_dir, RESULTS_FILENAME)
    dist.barrier()
    return results


def main(argv=None):
    eval_args = cli_parser(sys.argv[1:] if argv is None else argv)
    config, output_dir = args_dict_to_dataclass(eval_args=eval_args, config_dataclass=CountingConfig)
    with job_context(output_dir=output_dir):
        backbone, context = load_model_and_context(config.model, output_dir=output_dir)
        train_and_evaluate(config, backbone, context["autocast_dtype"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
