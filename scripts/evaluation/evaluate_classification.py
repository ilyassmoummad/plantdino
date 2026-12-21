#!/usr/bin/env python3
"""Distributed native Pl@ntDINO frozen-feature linear classification."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from dinov3.configs import DinoV3SetupArgs
from dinov3.configs.config import get_cfg_from_args
from dinov3.models import build_model_for_eval
from manifest_dataset import dataset_from_manifest_or_imagefolder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-dir")
    parser.add_argument("--test-dir")
    parser.add_argument("--train-manifest")
    parser.add_argument("--test-manifest")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--linear-epochs", type=int, default=10)
    parser.add_argument("--linear-batch-size", type=int, default=4096)
    parser.add_argument("--linear-learning-rate", type=float, default=0.1)
    args = parser.parse_args()
    for manifest, directory, name in (
        (args.train_manifest, args.train_dir, "train"),
        (args.test_manifest, args.test_dir, "test"),
    ):
        if bool(manifest) == bool(directory):
            parser.error(f"provide exactly one of --{name}-manifest or --{name}-dir")
    return args


def init_distributed() -> tuple[int, int, torch.device]:
    os.environ.setdefault("RANK", os.environ.get("SLURM_PROCID", "0"))
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    dist.init_process_group("nccl", init_method="env://", timeout=timedelta(hours=2))
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("plantdino")
    rank, world, device = init_distributed()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        logger.info(
            "Starting native linear evaluation | world_size=%d | batch_size=%d | workers=%d",
            world,
            args.batch_size,
            args.num_workers,
        )

    transform = Compose(
        [
            Resize(256),
            CenterCrop(224),
            ToTensor(),
            Normalize((0.442, 0.469, 0.326), (0.235, 0.221, 0.232)),
        ]
    )
    if rank == 0:
        logger.info("Loading prepared dataset indexes")
    train = dataset_from_manifest_or_imagefolder(
        manifest=args.train_manifest,
        imagefolder_dir=args.train_dir,
        root=args.data_root,
        transform=transform,
    )
    test = dataset_from_manifest_or_imagefolder(
        manifest=args.test_manifest,
        imagefolder_dir=args.test_dir,
        root=args.data_root,
        transform=transform,
    )
    if train.classes != test.classes:
        raise ValueError("Train and test class mappings differ")
    if rank == 0:
        logger.info(
            "Datasets ready | train=%d | test=%d | classes=%d",
            len(train),
            len(test),
            len(train.classes),
        )

    setup = DinoV3SetupArgs(
        config_file=args.config_file,
        pretrained_weights=args.checkpoint,
        output_dir=args.output_dir,
        opts=[],
    )
    cfg = get_cfg_from_args(setup, strict=False)
    cfg.optim.scaling_rule = "none"
    model = build_model_for_eval(cfg, args.checkpoint).to(device).eval()
    if rank == 0:
        logger.info("Loaded checkpoint: %s", args.checkpoint)

    for name, dataset, limit in (
        ("train", train, args.max_train),
        ("test", test, args.max_test),
    ):
        total = min(len(dataset), limit) if limit else len(dataset)
        indices = list(range(rank, total, world))
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
        features, labels = [], []
        started = time.time()
        with torch.inference_mode():
            if rank == 0:
                logger.info("Extracting %s features | %d batches", name, len(loader))
            for step, (images, targets) in enumerate(loader, 1):
                output_features = model.forward_features(
                    images.to(device, non_blocking=True)
                )["x_norm_clstoken"]
                features.append(output_features.float().cpu())
                labels.append(targets)
                if rank == 0 and (step == 1 or step % 10 == 0 or step == len(loader)):
                    elapsed = time.time() - started
                    rate = step / max(elapsed, 1e-6)
                    eta = (len(loader) - step) / max(rate, 1e-6)
                    logger.info(
                        "%s [%d/%d] eta=%s | %.2f it/s | time=%.1fs | mem=%.0f MB",
                        name,
                        step,
                        len(loader),
                        str(datetime.timedelta(seconds=int(eta))),
                        rate,
                        elapsed,
                        torch.cuda.max_memory_allocated() / 1024**2,
                    )
        if not features:
            raise RuntimeError(f"Rank {rank} received no samples for {name}")
        torch.save(
            {
                "indices": indices,
                "features": torch.cat(features),
                "labels": torch.cat(labels),
            },
            output / f"{name}.rank{rank}.pt",
        )
        if rank == 0:
            logger.info("Saved %s feature shards; synchronizing ranks", name)
        dist.barrier()

    if rank == 0:
        def load_shards(name: str, total: int) -> tuple[np.ndarray, np.ndarray]:
            shards = [
                torch.load(output / f"{name}.rank{worker}.pt", weights_only=False)
                for worker in range(world)
            ]
            feature_matrix = torch.empty((total, shards[0]["features"].shape[1]))
            target_vector = torch.empty(total, dtype=torch.long)
            for shard in shards:
                feature_matrix[shard["indices"]] = shard["features"]
                target_vector[shard["indices"]] = shard["labels"]
            return feature_matrix.numpy(), target_vector.numpy()

        train_total = min(len(train), args.max_train) if args.max_train else len(train)
        test_total = min(len(test), args.max_test) if args.max_test else len(test)
        x_train, y_train = load_shards("train", train_total)
        x_test, y_test = load_shards("test", test_total)
        logger.info(
            "Fitting linear classifier | train_images=%d | test_images=%d | classes=%d",
            len(y_train),
            len(y_test),
            len(train.classes),
        )
        classifier = torch.nn.Linear(x_train.shape[1], len(train.classes)).to(device)
        optimizer = torch.optim.SGD(classifier.parameters(), lr=args.linear_learning_rate, momentum=0.9)
        criterion = torch.nn.CrossEntropyLoss()
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=args.linear_batch_size,
            shuffle=True,
            num_workers=0,
        )
        classifier.train()
        for epoch in range(1, args.linear_epochs + 1):
            epoch_loss = 0.0
            correct = 0
            seen = 0
            started = time.time()
            for step, (features, targets) in enumerate(train_loader, 1):
                logits = classifier(features.to(device, non_blocking=True))
                loss = criterion(logits, targets.to(device, non_blocking=True))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(targets)
                correct += (logits.argmax(1).cpu() == targets).sum().item()
                seen += len(targets)
                if step % 100 == 0 or step == len(train_loader):
                    logger.info(
                        "linear epoch %d/%d [%d/%d] loss=%.4f acc=%.4f elapsed=%.1fs",
                        epoch,
                        args.linear_epochs,
                        step,
                        len(train_loader),
                        epoch_loss / max(seen, 1),
                        correct / max(seen, 1),
                        time.time() - started,
                    )
        classifier.eval()
        correct_top1 = 0
        correct_top5 = 0
        with torch.inference_mode():
            test_tensor = torch.from_numpy(x_test)
            for start in range(0, len(y_test), args.linear_batch_size):
                logits = classifier(test_tensor[start : start + args.linear_batch_size].to(device))
                targets = torch.from_numpy(y_test[start : start + args.linear_batch_size]).to(device)
                correct_top1 += (logits.argmax(1) == targets).sum().item()
                top_k = min(5, logits.shape[1])
                correct_top5 += (logits.topk(top_k, dim=1).indices == targets[:, None]).any(1).sum().item()
        result = {
            "checkpoint": args.checkpoint,
            "top1": float(correct_top1 / max(len(y_test), 1)),
            "top5": float(correct_top5 / max(len(y_test), 1)),
            "classes": len(train.classes),
            "test_images": len(y_test),
        }
        logger.info("Results | top1=%.4f | top5=%.4f", result["top1"], result["top5"])
        (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
