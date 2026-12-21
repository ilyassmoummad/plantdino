# 🌿 Pl@ntDINO

## A plant-specialized vision foundation model for biodiversity and agriculture

Pl@ntDINO is a powerful visual foundation for the living world — built to see
the details that make plants different. From species identification and disease
recognition to herbarium analysis, vegetation plots, segmentation, detection,
and counting, it turns one model into a versatile engine for plant science.

Trained with plant imagery and a plant-specialized recipe built on
[DINOv3](https://github.com/facebookresearch/dinov3), Pl@ntDINO brings
fine-grained botanical knowledge to self-supervised vision. Its features are
ready for biodiversity monitoring, ecological research, agriculture, and any
plant task where labels are scarce and visual detail matters.

> **One model. Any plant vision task.**

**Paper:** TMLR submission and arXiv preprint — *link will be added here when
the preprint is public*  
**Model:** [PlantNet/plantdinov3-vitl-290m](https://huggingface.co/PlantNet/plantdinov3-vitl-290m)  

![Pl@ntDINO benchmark overview](assets/figures/teaser.png)

The repository does not contain any dataset or model weights. Follow the
licenses and terms of each dataset before downloading or redistributing it.

## Overview

Plants are not a generic image domain. Fine-grained species cues can be tiny,
occluded, seasonal, and concentrated in leaves, flowers, fruits, stems, or
textures. Pl@ntDINO is a reusable feature extractor for this setting—not a
closed species classifier.

The released ViT-L/16 model provides:

- a 1024-dimensional global embedding for retrieval, similarity search,
  classification, and few-shot recognition; and
- dense patch tokens for segmentation, detection, and counting heads.

There is no fixed taxonomy or classification head. Attach the small supervised
head that matches your task, or use the frozen embeddings directly.

## Method

Pl@ntDINO adapts DINOv3 self-supervised learning to plant imagery with
plant-domain data, normalization, augmentations, and a dense-feature recovery
recipe. The training setup combines global and local crops with teacher-student
self-distillation and is designed to transfer from whole-plant recognition to
dense prediction.

![Pl@ntDINO self-supervised training overview](assets/figures/dino_overview.png)

## Plant data and tasks

The model is evaluated across the visual problems that arise in plant science:
species, variety, and disease identification; plant and leaf segmentation;
detection; and counting.

![Plant datasets and downstream tasks](assets/figures/data.png)

## Install

```bash
micromamba env create -f conda.yaml
micromamba activate dinov3
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

The evaluation helpers use the private Hugging Face model
`PlantNet/plantdinov3-vitl-290m` through Transformers:

```bash
huggingface-cli login
# or export HF_TOKEN=...
```

### Extract Pl@ntDINO features

```python
import torch
from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image

model_id = "PlantNet/plantdinov3-vitl-290m"
processor = AutoImageProcessor.from_pretrained(model_id)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(model_id).to(device).eval()

image = load_image(
    "https://raw.githubusercontent.com/plantnet/PlantNet-300K/main/images/1.jpg"
)
inputs = processor(images=image, return_tensors="pt")
inputs = {key: value.to(device) for key, value in inputs.items()}

with torch.inference_mode():
    outputs = model(**inputs)

global_embedding = outputs.pooler_output
patch_tokens = outputs.last_hidden_state[:, 1 + model.config.num_register_tokens :]

print(global_embedding.shape)  # (1, 1024)
print(patch_tokens.shape)       # (1, N, 1024)
```

For a square input with side length `S`, the patch grid is `(S / 16) ×
(S / 16)`. A 512×512 input therefore produces 1024 patch tokens. Use
`global_embedding` with cosine similarity or a linear probe; reshape
`patch_tokens` into a spatial feature map for dense prediction.

```python
import torch.nn.functional as F

normalized = F.normalize(global_embedding, dim=-1)
cosine_similarity = normalized @ normalized.T
```

The model page contains the release metadata and this usage pattern:
[PlantNet/plantdinov3-vitl-290m](https://huggingface.co/PlantNet/plantdinov3-vitl-290m).

## Native checkpoint for evaluation

For dataset evaluation, download the native Pl@ntDINO checkpoint from
[Google Drive](https://drive.google.com/file/d/1LJtmrv9SBHIvn5MJM4PHU57q95foAoqN/view?usp=sharing).
It avoids the Hugging Face preprocessing and conversion overhead.

Keep the checkpoint outside the repository:

```bash
export CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to an external checkpoint directory}"
mkdir -p "$CHECKPOINT_DIR"
python3 -m pip install --user gdown
python3 -m gdown 1LJtmrv9SBHIvn5MJM4PHU57q95foAoqN \
  -O "$CHECKPOINT_DIR/plantdinov3-vitl-290m.pth"
```

On Jean-Zay, the same checkpoint is already referenced at:

```text
$SCRATCH_oyu/dinov3_output/plantnet_imagenet_curated/vitl_highres_gram_32nodes/eval/training_29999/teacher_checkpoint.pth
```

Use it with the native evaluator by passing the checkpoint and the matching
dataset paths. For example:

```bash
torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file dinov3/configs/train/vitl_plantclef_pretrain.yaml \
  --checkpoint "$CHECKPOINT_DIR/plantdinov3-vitl-290m.pth" \
  --train-dir "$INAT21_ROOT/train" \
  --test-dir "$INAT21_ROOT/val" \
  --output-dir "$EVAL_ROOT/inat21_native"
```

## Pretrain from scratch on PlantCLEF

PlantCLEF 2024, 2025, and 2026 use the same single-plant training set for this
recipe. Obtain the official training release and arrange it as:

```text
$PLANTCLEF_ROOT/
├── PlantCLEF2024singleplanttrainingdata.csv
└── images_max_side_800/
    └── <species_id>/<image_name>.jpg
```

The official [PlantCLEF 2024 page](https://www.imageclef.org/PlantCLEF2024)
links the max-side-800 archive and metadata. The archive is large, so download
it on the storage system where training will run; for the public 2024 release
the direct archive is:

```bash
mkdir -p "$PLANTCLEF_ROOT"
wget -c \
  "https://lab.plantnet.org/LifeCLEF/PlantCLEF2024/single_plant_training_data/PlantCLEF2024singleplanttrainingdata.tar" \
  -O "$PLANTCLEF_ROOT/PlantCLEF2024singleplanttrainingdata.tar"
tar -xf "$PLANTCLEF_ROOT/PlantCLEF2024singleplanttrainingdata.tar" \
  -C "$PLANTCLEF_ROOT"
```

If the archive is unavailable to your account, download the metadata from the
same official directory and retrieve the permitted image files using its
`image_backup_url` field. Do not mix the min-side and max-side releases in one
run.

Validate the CSV and image paths before launching distributed training:

```bash
python scripts/prepare_plantclef2025.py --root "$PLANTCLEF_ROOT"
```

The from-scratch ViT-L/16 recipe is
[`dinov3/configs/train/vitl_plantclef_pretrain.yaml`](dinov3/configs/train/vitl_plantclef_pretrain.yaml).
Override the dataset and output paths at launch time:

```bash
python -m dinov3.run.submit dinov3/train/train.py \
  --nodes 4 \
  --config-file dinov3/configs/train/vitl_plantclef_pretrain.yaml \
  --output-dir "$OUTPUT_DIR" \
  train.dataset_path="PlantCLEF2025:split=TRAIN:root=$PLANTCLEF_ROOT"
```

The plant defaults are mean `(0.442, 0.469, 0.326)` and standard deviation
`(0.235, 0.221, 0.232)`. Training uses plant-focused color jitter,
posterization, small affine changes, and horizontal flips. Gaussian blur is not
part of the augmentation pipeline.

## Evaluation benchmarks

Every benchmark has two explicit stages: prepare the dataset once, then run
the evaluator from the prepared manifest. Keep the dataset and generated
manifests outside this repository. This avoids repeated recursive scans on
distributed workers and makes the exact evaluation input reproducible.

The native checkpoint is the default evaluation path. The Transformers
scripts remain available for feature-extraction users, but use the same
prepared manifests where applicable. Use `--max-*` options for a quick smoke
test before running a full benchmark.

| Task | Dataset | Entry point | Main result |
| --- | --- | --- | --- |
| Species classification | iNaturalist 2021 Plantae | `evaluate_inat21_plantae.py` | top-1/top-5 |
| Species classification | Herbarium 2019 | `evaluate_herbarium2019.py` | top-1/top-5 |
| Disease classification | Deep-Plant-Disease (DPD) | `evaluate_dpd.py` | top-1/top-5 |
| 1/5-shot classification | Meta-Album PlantNet, Medicinal Leaf, PlantDoc | `evaluate_meta_album.py` | mean top-1/std |
| Disease segmentation | PlantSeg | `evaluate_plantseg.py` | patch-token mIoU |
| Semantic segmentation | PhenoBench | `evaluate_phenobench_segmentation.py` | patch-token mIoU |
| Detection smoke baseline | PhenoBench | `evaluate_phenobench_detection.py` | patch objectness IoU |
| Counting | TPC-268 | `evaluate_tpc268.py` | MAE/RMSE |

Run the commands below from the repository root and pass each dataset’s
external location through the corresponding path argument or environment
variable.

### Prepare classification datasets

For an existing ImageFolder-style dataset, create the manifests once:

```text
$TASK_ROOT/
├── train/<class_name>/*.jpg
└── val/<class_name>/*.jpg
```

```bash
BENCHMARK_DATA="$SCRATCH_oyu/plantdino_benchmark_data"

python scripts/prepare_benchmark.py imagefolder \
  --root "$INAT21_ROOT" --train-dir train --test-dir val \
  --output "$BENCHMARK_DATA/inat21_plantae"

python scripts/prepare_benchmark.py imagefolder \
  --root "$HERBARIUM_ROOT" --train-dir small-train \
  --test-dir small-validation --output "$BENCHMARK_DATA/herbarium2019"

python scripts/prepare_benchmark.py imagefolder \
  --root "$DPD_IMAGEFOLDER" --train-dir train --test-dir test \
  --output "$BENCHMARK_DATA/dpd"
```

For the original iNaturalist 2021 release, the preparation command filters
the JSON annotations to `kingdom == Plantae` directly; no symlinked ImageFolder
copy is required:

```bash
python scripts/prepare_benchmark.py inat21-plantae \
  --root "$INAT21_ROOT" --output "$BENCHMARK_DATA/inat21_plantae"
```

The command writes `train.jsonl`, `test.jsonl`, `classes.json`, and
`metadata.json`. The JSONL paths are relative to `--root`, so the data can
remain on separate storage from the code.

For Meta-Album, index each Mini ImageFolder pool once:

```bash
python scripts/prepare_benchmark.py imagefolder \
  --root "$METAALBUM_ROOT/PLT_NET_Mini" --pool-dir . \
  --output "$BENCHMARK_DATA/metaalbum_plantnet"

python scripts/prepare_benchmark.py imagefolder \
  --root "$METAALBUM_ROOT/MED_LF_Mini" --pool-dir . \
  --output "$BENCHMARK_DATA/metaalbum_med_leaf"

python scripts/prepare_benchmark.py imagefolder \
  --root "$METAALBUM_ROOT/PLT_DOC_Mini" --pool-dir . \
  --output "$BENCHMARK_DATA/metaalbum_plantdoc"
```

For PlantSeg and PhenoBench, prepare paired image/mask manifests once:

```bash
python scripts/prepare_benchmark.py paired \
  --root "$PLANTSEG_ROOT" \
  --train-images images/train --train-masks annotations/train \
  --test-images images/test --test-masks annotations/test \
  --output "$BENCHMARK_DATA/plantseg"

python scripts/prepare_benchmark.py paired \
  --root "$PHENOBENCH_ROOT" \
  --train-images train/images --train-masks train/semantics \
  --test-images val/images --test-masks val/semantics \
  --output "$BENCHMARK_DATA/phenobench_semantics"
```

### Run classification evaluations

Native checkpoint evaluation:

```bash
torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file dinov3/configs/train/vitl_plantclef_pretrain.yaml \
  --checkpoint "$CHECKPOINT" \
  --data-root "$INAT21_ROOT" \
  --train-manifest "$BENCHMARK_DATA/inat21_plantae/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/inat21_plantae/test.jsonl" \
  --output-dir "$EVAL_ROOT/inat21_native"
```

On a Slurm allocation, replace `torchrun` with the repository's distributed
launcher or run the same command under `srun`; the evaluator reads `SLURM_*`
rank variables.

Every task evaluator accepts `--checkpoint "$CHECKPOINT" --config-file
dinov3/configs/train/vitl_plantclef_pretrain.yaml` to use the native
checkpoint. If those two arguments are omitted, it uses the optional
Transformers model instead. For example, the same manifests can be used by
the Transformers classification evaluator:

```bash
python scripts/evaluation/evaluate_inat21_plantae.py \
  --data-root "$INAT21_ROOT" \
  --train-manifest "$BENCHMARK_DATA/inat21_plantae/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/inat21_plantae/test.jsonl" \
  --output-dir "$EVAL_ROOT/inat21_hf"

python scripts/evaluation/evaluate_herbarium2019.py \
  --data-root "$HERBARIUM_ROOT" \
  --train-manifest "$BENCHMARK_DATA/herbarium2019/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/herbarium2019/test.jsonl" \
  --output-dir "$EVAL_ROOT/herbarium2019"

python scripts/evaluation/evaluate_dpd.py \
  --data-root "$DPD_IMAGEFOLDER" \
  --train-manifest "$BENCHMARK_DATA/dpd/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/dpd/test.jsonl" \
  --output-dir "$EVAL_ROOT/dpd"
```

For DPD, the original release is CSV-backed. Convert its
`A5_DPD_dataset_images/` plus `csv/default/{train,test}.csv` into the ImageFolder
layout above, preserving the disease label as the class directory name.

### Few-shot Meta-Album

Meta-Album exposes the balanced Mini releases through OpenML. Download the
PlantNet, Medicinal Leaf, and PlantDoc datasets, then point the script at the
ImageFolder pool for each dataset:

```bash
python -m pip install openml
python - <<'PY'
import openml
for dataset_id in (44293, 44299, 44303):
    dataset = openml.datasets.get_dataset(
        dataset_id, download_data=True, download_all_files=True
    )
    print(dataset.name, dataset.data_file)
PY

python scripts/evaluation/evaluate_meta_album.py \
  --dataset plantnet --data-root "$METAALBUM_ROOT/PLT_NET_Mini" \
  --manifest "$BENCHMARK_DATA/metaalbum_plantnet/pool.jsonl"
python scripts/evaluation/evaluate_meta_album.py \
  --dataset med_leaf --data-root "$METAALBUM_ROOT/MED_LF_Mini" \
  --manifest "$BENCHMARK_DATA/metaalbum_med_leaf/pool.jsonl"
python scripts/evaluation/evaluate_meta_album.py \
  --dataset plantdoc --data-root "$METAALBUM_ROOT/PLT_DOC_Mini" \
  --manifest "$BENCHMARK_DATA/metaalbum_plantdoc/pool.jsonl"
```

The evaluator samples 1 or 5 support images per class and uses the remaining
images as queries. Repeat the official protocol with `--tries`.

### PlantSeg and PhenoBench segmentation

Both segmentation helpers expect matching image and mask stems:

```text
images/<split>/sample_001.jpg
masks/<split>/sample_001.png
```

PlantSeg:

```bash
python scripts/evaluation/evaluate_plantseg.py \
  --data-root "$PLANTSEG_ROOT" \
  --train-manifest "$BENCHMARK_DATA/plantseg/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/plantseg/test.jsonl" \
  --classes 2
```

PhenoBench semantic masks are under `semantics/`; map partial crop/weed labels
3/4 to crop/weed 1/2 if you want the official three-class protocol before
running:

```bash
python scripts/evaluation/evaluate_phenobench_segmentation.py \
  --data-root "$PHENOBENCH_ROOT" \
  --train-manifest "$BENCHMARK_DATA/phenobench_semantics/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/phenobench_semantics/test.jsonl" \
  --classes 3
```

For a quick HF-only detection smoke test, use binary instance masks such as
`plant_instances/`:

```bash
python scripts/evaluation/evaluate_phenobench_detection.py \
  --train-images "$PHENOBENCH_ROOT/train/images" \
  --train-masks "$PHENOBENCH_ROOT/train/plant_instances" \
  --test-images "$PHENOBENCH_ROOT/val/images" \
  --test-masks "$PHENOBENCH_ROOT/val/plant_instances"
```

This is deliberately a lightweight patch-objectness baseline. Use the official
PhenoBench devkit and the full DINOv3 detection head when reporting the dataset's
COCO-style AP metrics.

### TPC-268 counting

The existing generic counter consumes CSV manifests with `image` and `count`
columns:

```text
image,count
Genus_species/leaf/image_001.jpg,12
```

Download the official TPC-268 archive, put the images below one root, and run:

```bash
python scripts/evaluation/evaluate_tpc268.py \
  --train-csv "$TPC_ROOT/train.csv" \
  --test-csv "$TPC_ROOT/test.csv" \
  --image-root "$TPC_ROOT"
```

For the simple HF evaluator, create the two count manifests from the official
`splits/` and `annotations/tpc268_annotations.json` files.

## Dataset download sources

Use the official source for each benchmark:

- [iNaturalist 2021 competition release](https://github.com/visipedia/inat_comp/tree/master/2021)
  — download the train/validation images and JSON metadata, then keep only
  categories whose `kingdom` is `Plantae`.
- [PlantCLEF 2024 training release](https://www.imageclef.org/PlantCLEF2024)
  — the max-side-800 single-plant archive and metadata used by the training
  recipe above; the 2025/2026 pages document the same training-set lineage.
- [Herbarium 2019 FGVC6 instructions](https://github.com/visipedia/herbarium_comp/blob/master/2019/README_2019.md)
  — Kaggle dataset slug: `google/herbarium-2019-fgvc6`.
- [Deep-Plant-Disease dataset record](https://doi.org/10.1145/3746027.3758192)
  — extract the image directory and CSVs described above.
- [Meta-Album dataset page](https://meta-album.github.io/)
  — download through OpenML; the page documents the dataset IDs and Mini
  releases.
- [PlantSeg dataset record](https://doi.org/10.5281/zenodo.17719108)
  — access may require accepting the dataset's terms; use its published split
  and annotation directories.
- [PhenoBench dataset page](https://www.phenobench.org/dataset.html)
  — download `PhenoBench-v110.zip` and verify its published MD5 before
  extracting.
- [TPC-268 official repository](https://github.com/tiny-smart/TPC-268)
  — download from the linked Hugging Face or Google Drive release and retain
  the repository's `annotations/` and `splits/` files.

Do not commit downloaded data, access tokens, checkpoints, or generated
features. Extend `.gitignore` locally if your data directories are inside the
repository.

## Citation

If Pl@ntDINO contributes to your research, please cite the paper and the
DINOv3 foundation it builds on:

```bibtex
@misc{plantdino2026,
  title  = {Pl@ntDINO: A Foundation Model for Any Plant Vision Task},
  author = {PlantDINO authors},
  note   = {TMLR submission; arXiv preprint forthcoming},
  year   = {2026}
}
```

Replace the placeholder above with the final author list and arXiv identifier
when the preprint is public. Also cite
[DINOv3](https://arxiv.org/abs/2508.10104) and the datasets used in your
experiments.
