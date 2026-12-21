#!/usr/bin/env python3
"""Distributed frozen-feature classification following the DINOv3 eval setup."""
import argparse, os
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from sklearn.linear_model import SGDClassifier
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from plantdino_hf import encode_images, load_plantdino, load_rgb

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", required=True); p.add_argument("--test-dir", required=True)
    p.add_argument("--model-id", default="PlantNet/plantdinov3-vitl-290m"); p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=256); p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--max-train", type=int, default=0); p.add_argument("--max-test", type=int, default=0)
    p.add_argument("--seed", type=int, default=0); a = p.parse_args()
    # srun provides SLURM_* variables; map them to the torch.distributed names.
    os.environ.setdefault("RANK", os.environ.get("SLURM_PROCID", "0"))
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    dist.init_process_group("nccl", init_method="env://", timeout=timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size(); local = int(os.environ.get("LOCAL_RANK", 0))
    print(f"[rank {rank}] distributed ready: world={world}, local={local}", flush=True)
    torch.cuda.set_device(local); device = torch.device("cuda", local); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    processor, model = load_plantdino(a.model_id, device)
    print(f"[rank {rank}] HF model ready", flush=True)
    train, test = ImageFolder(a.train_dir), ImageFolder(a.test_dir)
    print(f"[rank {rank}] datasets ready: train={len(train)}, test={len(test)}", flush=True)
    if train.class_to_idx != test.class_to_idx: raise ValueError("Train/test ImageFolder class mappings differ")

    for name, dataset, limit in (("train", train, a.max_train), ("test", test, a.max_test)):
        total = min(len(dataset), limit) if limit else len(dataset); indices = list(range(rank, total, world))
        # Keep PIL samples as a Python list; the default collate function cannot
        # collate PIL images. Image decoding is performed by the worker pool.
        class ImagePaths(torch.utils.data.Dataset):
            def __len__(self): return len(indices)
            def __getitem__(self, j):
                i = indices[j]
                return load_rgb(dataset.samples[i][0]), dataset.targets[i]
        loader = DataLoader(ImagePaths(), batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers,
                            collate_fn=lambda batch: batch, pin_memory=False,
                            persistent_workers=a.num_workers > 0, prefetch_factor=2)
        fs, ys = [], []
        print(f"[rank {rank}] starting {name}: {len(loader)} batches", flush=True)
        for n, batch in enumerate(loader, 1):
            if n == 1: print(f"[rank {rank}] {name}: first batch loaded", flush=True)
            images, labels = zip(*batch)
            fs.append(encode_images(list(images), processor, model, device).float().cpu()); ys.append(torch.tensor(labels))
            if n == 1: print(f"[rank {rank}] {name}: first batch encoded", flush=True)
            if n % 10 == 0 or n == len(loader): print(f"[rank {rank}] {name}: {n}/{len(loader)} batches", flush=True)
        print(f"[rank {rank}] saving {name} feature shard", flush=True)
        torch.save({"indices": indices, "features": torch.cat(fs), "labels": torch.cat(ys)}, out / f"{name}.rank{rank}.pt")
        print(f"[rank {rank}] saved {name} feature shard; waiting for ranks", flush=True)
        dist.barrier()

    if rank == 0:
        def load(name, total):
            ss = [torch.load(out / f"{name}.rank{r}.pt", weights_only=False) for r in range(world)]
            x = torch.empty((total, ss[0]["features"].shape[1])); y = torch.empty(total, dtype=torch.long)
            for s in ss: x[s["indices"]] = s["features"]; y[s["indices"]] = s["labels"]
            return x.numpy(), y.numpy()
        nt = min(len(train), a.max_train) if a.max_train else len(train); nv = min(len(test), a.max_test) if a.max_test else len(test)
        xtr, ytr = load("train", nt); xte, yte = load("test", nv)
        print(f"Fitting classifier on {len(ytr)} images and {len(train.classes)} classes", flush=True)
        clf = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, n_jobs=-1, random_state=a.seed).fit(xtr, ytr); scores = clf.predict_proba(xte)
        k = min(5, scores.shape[1]); result = {"model": a.model_id, "top1": float((scores.argmax(1) == yte).mean()), "top5": float(np.mean((scores.argsort(1)[:, -k:] == yte[:, None]).any(1))), "classes": len(train.classes), "test_images": len(yte)}
        print(result, flush=True); (out / "results.txt").write_text(repr(result) + "\n")
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__": main()
