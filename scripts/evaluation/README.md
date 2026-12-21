# Pl@ntDINO evaluation scripts

Prepare datasets first with `scripts/prepare_benchmark.py`. It writes compact
JSONL manifests outside the repository; evaluation jobs read those manifests
instead of recursively scanning large directory trees on every rank.

The native checkpoint evaluator is:

```bash
torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file dinov3/configs/train/vitl_plantclef_pretrain.yaml \
  --checkpoint "$CHECKPOINT" \
  --data-root "$INAT21_ROOT" \
  --train-manifest "$BENCHMARK_DATA/inat21_plantae/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/inat21_plantae/test.jsonl" \
  --output-dir "$EVAL_ROOT/inat21_native"
```

All benchmark evaluators use the native `.pth` checkpoint loader and the same
plant-domain preprocessing. See the root README for dataset download,
preparation, and complete commands. The detection helper is a lightweight
patch-objectness baseline, not a replacement for the official PhenoBench
COCO/AP evaluator.
