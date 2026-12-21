# Pl@ntDINO

<p align="center">
  <img src="assets/figures/teaser.png" alt="Pl@ntDINO" width="920" />
</p>

<p align="center"><b>Learning from crowdsourced plant images at global scale.</b><br />
A plant-specialized vision foundation model for biodiversity, ecology, and agriculture.</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.30777"><img src="https://img.shields.io/badge/arXiv-paper-b31b1b?logo=arxiv&logoColor=white" alt="Paper" /></a>
  <a href="https://huggingface.co/PlantNet/plantdino-vitl-290m"><img src="https://img.shields.io/badge/Hugging%20Face-model-ffcc4d?logo=huggingface&logoColor=black" alt="Model" /></a>
  <a href="https://ilyassmoummad.github.io/plantdino/"><img src="https://img.shields.io/badge/project%20page-Pl%40ntDINO-2ea44f?logo=github&logoColor=white" alt="Project page" /></a>
  <a href="https://github.com/facebookresearch/dinov3"><img src="https://img.shields.io/badge/based%20on-DINOv3-555?logo=github&logoColor=white" alt="DINOv3" /></a>
</p>

Pl@ntDINO is a ViT-L/16 foundation model trained on 289 million images from
the Pl@ntNet platform. It transfers across species and disease identification,
herbarium analysis, vegetation plots, segmentation, detection, and counting—
without a fixed taxonomy or task-specific head.

The model continues DINOv3 self-supervised learning on plant images with
plant-domain preprocessing, Gram anchoring, and high-resolution adaptation.

**[Project page](https://ilyassmoummad.github.io/plantdino/) · [Paper](https://arxiv.org/abs/2612.30777) · [Hugging Face model](https://huggingface.co/PlantNet/plantdino-vitl-290m)**

![Training overview](assets/figures/dino_overview.png)

## Installation

```bash
git clone https://github.com/ilyassmoummad/plantdino.git
cd plantdino
micromamba env create -f conda.yaml
micromamba activate dinov3
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

## Download the released checkpoint

For reproducible evaluation, download the PyTorch checkpoint:

**[Download Pl@ntDINO ViT-L/16 weights](https://drive.google.com/file/d/1LJtmrv9SBHIvn5MJM4PHU57q95foAoqN/view?usp=sharing)**

Keep weights outside the repository:

```bash
python3 -m pip install gdown
export CHECKPOINT_DIR="/path/to/checkpoints"
mkdir -p "$CHECKPOINT_DIR"
python3 -m gdown 1LJtmrv9SBHIvn5MJM4PHU57q95foAoqN \
  -O "$CHECKPOINT_DIR/plantdino-vitl-290m.pth"
export CHECKPOINT="$CHECKPOINT_DIR/plantdino-vitl-290m.pth"
```

## Load the checkpoint

```python
import torch
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from dinov3.configs import DinoV3SetupArgs
from dinov3.configs.config import get_cfg_from_args
from dinov3.models import build_model_for_eval

checkpoint = "/path/to/plantdino-vitl-290m.pth"
config_file = "dinov3/configs/train/vitl_plantclef_pretrain.yaml"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
setup = DinoV3SetupArgs(config_file=config_file, pretrained_weights=checkpoint, output_dir="", opts=[])
cfg = get_cfg_from_args(setup, strict=False)
cfg.optim.scaling_rule = "none"
model = build_model_for_eval(cfg, checkpoint).to(device).eval()
preprocess = Compose([Resize(256), CenterCrop(224), ToTensor(), Normalize((0.442, 0.469, 0.326), (0.235, 0.221, 0.232))])

image = preprocess(image).unsqueeze(0).to(device)
with torch.inference_mode():
    features = model.forward_features(image)
global_embedding = features["x_norm_clstoken"]
patch_tokens = features["x_norm_patchtokens"]
```

The global embedding and patch tokens have dimension 1024. The public benchmark
uses this direct checkpoint path; it does not require internet access.

## Hugging Face model

For convenient Transformers-based feature extraction, use
[PlantNet/plantdino-vitl-290m](https://huggingface.co/PlantNet/plantdino-vitl-290m):

```python
import torch
from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image

model_id = "PlantNet/plantdino-vitl-290m"
processor = AutoImageProcessor.from_pretrained(model_id)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(model_id).to(device).eval()
image = load_image("https://raw.githubusercontent.com/plantnet/PlantNet-300K/main/images/1.jpg")
inputs = processor(images=image, return_tensors="pt")
inputs = {key: value.to(device) for key, value in inputs.items()}
with torch.inference_mode():
    outputs = model(**inputs)
global_embedding = outputs.pooler_output
patch_tokens = outputs.last_hidden_state[:, 1 + model.config.num_register_tokens:]
```

## Evaluation

Evaluation is: download the official data outside the repository, prepare a
manifest once, then run the checkpoint evaluator.

```bash
export CHECKPOINT="/path/to/plantdino-vitl-290m.pth"
export CONFIG_FILE="dinov3/configs/train/vitl_plantclef_pretrain.yaml"
export BENCHMARK_DATA="/path/to/plantdino_benchmark_data"
export EVAL_ROOT="/path/to/plantdino_eval"
```

| Application | Dataset | Entry point | Metric |
| --- | --- | --- | --- |
| Species identification | iNaturalist 2021 Plantae | `evaluate_inat21_plantae.py` | Top-1 / Top-5 |
| Species identification | Herbarium 2019 | `evaluate_herbarium2019.py` | Top-1 / Top-5 |
| Disease identification | Deep-Plant-Disease | `evaluate_dpd.py` | Top-1 / Top-5 |
| Few-shot species identification | Meta-Album PlantNet, Medicinal Leaf, PlantDoc | `evaluate_meta_album.py` | 1/5-shot Top-1 |
| Plant segmentation | PlantSeg | `evaluate_plantseg.py` | mIoU |
| Crop-vs-weed segmentation | PhenoBench | `evaluate_phenobench_segmentation.py` | mIoU |
| Leaf / plant detection | PhenoBench | `evaluate_phenobench_detection.py` | patch-objectness IoU |
| Plant counting | TPC-268 | `scripts/evaluation/evaluate_tpc268.py` | MAE / RMSE / R² |

### iNaturalist 2021 Plantae

Download the [official iNaturalist 2021 release](https://github.com/visipedia/inat_comp/tree/master/2021).
The root contains `train/`, `val/`, `train.json`, and `val.json`.

```bash
python scripts/prepare_benchmark.py inat21-plantae --root "$INAT21_ROOT" \
  --output "$BENCHMARK_DATA/inat21_plantae"
torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file "$CONFIG_FILE" --checkpoint "$CHECKPOINT" \
  --data-root "$INAT21_ROOT" \
  --train-manifest "$BENCHMARK_DATA/inat21_plantae/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/inat21_plantae/test.jsonl" \
  --output-dir "$EVAL_ROOT/inat21"
```

### Species identification · Herbarium 2019

Download [Herbarium 2019](https://github.com/visipedia/herbarium_comp/blob/master/2019/README_2019.md)
and use its `small-train/` and `small-validation/` release.

```text
Herbarium2019/
├── categories.txt
├── small-train/
└── small-validation/
```

Prepare and evaluate Herbarium 2019:

```bash
python scripts/prepare_benchmark.py imagefolder \
  --root "$HERBARIUM_ROOT" \
  --train-dir small-train/small-train \
  --test-dir small-validation/small-validation \
  --output "$BENCHMARK_DATA/herbarium2019"

torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file "$CONFIG_FILE" --checkpoint "$CHECKPOINT" \
  --data-root "$HERBARIUM_ROOT" \
  --train-manifest "$BENCHMARK_DATA/herbarium2019/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/herbarium2019/test.jsonl" \
  --output-dir "$EVAL_ROOT/herbarium2019"
```

### Disease identification · Deep-Plant-Disease

Download [Deep-Plant-Disease](https://doi.org/10.1145/3746027.3758192). Its
official release contains the images and CSV metadata below; do not convert it
to an arbitrary ImageFolder layout.

```text
deep-plant-disease/
├── A5_DPD_dataset_images/
└── csv/default/{train.csv,test.csv}
```

Prepare and evaluate:

```bash
python scripts/prepare_benchmark.py dpd \
  --root "$DPD_ROOT" \
  --output "$BENCHMARK_DATA/dpd"

torchrun --nproc_per_node=1 scripts/evaluation/evaluate_classification.py \
  --config-file "$CONFIG_FILE" --checkpoint "$CHECKPOINT" \
  --data-root "$DPD_ROOT" \
  --train-manifest "$BENCHMARK_DATA/dpd/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/dpd/test.jsonl" \
  --output-dir "$EVAL_ROOT/dpd"
```

### Few-shot species identification · Meta-Album

Download the Mini releases from [Meta-Album](https://meta-album.github.io/)
through OpenML:

```text
$METAALBUM_ROOT/44293/PLT_NET_Mini
$METAALBUM_ROOT/44299/MED_LF_Mini
$METAALBUM_ROOT/44303/PLT_DOC_Mini
```

Each release must contain its official `metadata.csv` or `labels.csv`. Prepare
and evaluate, for example:

```bash
python scripts/prepare_benchmark.py meta-album \
  --root "$METAALBUM_ROOT/44293/PLT_NET_Mini" \
  --output "$BENCHMARK_DATA/metaalbum_plantnet"
python scripts/evaluation/evaluate_meta_album.py \
  --dataset plantnet --data-root "$METAALBUM_ROOT/44293/PLT_NET_Mini" \
  --manifest "$BENCHMARK_DATA/metaalbum_plantnet/pool.jsonl" \
  --checkpoint "$CHECKPOINT" --config-file "$CONFIG_FILE"
```

Repeat the same two commands with `44299/MED_LF_Mini` and
`44303/PLT_DOC_Mini`, changing `--dataset` to `med_leaf` and `plantdoc` and
the output directory accordingly.

### Plant segmentation · PlantSeg

PlantSeg is available from its [Zenodo record](https://doi.org/10.5281/zenodo.17719108):

```text
plantsegv3/images/{train,val,test}
plantsegv3/annotations/{train,val,test}
```

```bash
python scripts/prepare_benchmark.py paired \
  --root "$PLANTSEG_ROOT" \
  --train-images images/train --train-masks annotations/train \
  --test-images images/test --test-masks annotations/test \
  --output "$BENCHMARK_DATA/plantseg"

python scripts/evaluation/evaluate_plantseg.py \
  --data-root "$PLANTSEG_ROOT" \
  --train-manifest "$BENCHMARK_DATA/plantseg/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/plantseg/test.jsonl" \
  --checkpoint "$CHECKPOINT" --config-file "$CONFIG_FILE" \
  --classes 116
```

### Crop-vs-weed segmentation · PhenoBench

```bash
python scripts/prepare_benchmark.py paired \
  --root "$PHENOBENCH_ROOT" \
  --train-images train/images --train-masks train/semantics \
  --test-images val/images --test-masks val/semantics \
  --output "$BENCHMARK_DATA/phenobench_semantics"

python scripts/evaluation/evaluate_phenobench_segmentation.py \
  --data-root "$PHENOBENCH_ROOT" \
  --train-manifest "$BENCHMARK_DATA/phenobench_semantics/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/phenobench_semantics/test.jsonl" \
  --checkpoint "$CHECKPOINT" --config-file "$CONFIG_FILE" \
  --classes 3
```

### Leaf / plant detection · PhenoBench

PhenoBench detection smoke evaluation:

```bash
python scripts/prepare_benchmark.py paired \
  --root "$PHENOBENCH_ROOT" \
  --train-images train/images --train-masks train/plant_instances \
  --test-images val/images --test-masks val/plant_instances \
  --output "$BENCHMARK_DATA/phenobench_plant_detection"

python scripts/evaluation/evaluate_phenobench_detection.py \
  --data-root "$PHENOBENCH_ROOT" \
  --train-manifest "$BENCHMARK_DATA/phenobench_plant_detection/train.jsonl" \
  --test-manifest "$BENCHMARK_DATA/phenobench_plant_detection/test.jsonl" \
  --checkpoint "$CHECKPOINT" --config-file "$CONFIG_FILE"
```

The detection script is a lightweight patch-objectness evaluation. Use the
official PhenoBench evaluation code for the published COCO-style detection
metrics.

### Plant counting · TPC-268

Download TPC-268 from the [official repository](https://github.com/tiny-smart/TPC-268).
The official protocol uses:

```text
TPC-268/
TPC-268-extra/splits/tpc268_{train,val,test}.txt
TPC-268-extra/annotations/tpc268_annotations.json
TPC-268-extra/density_maps_512/
```

Keep these files intact; do not replace the official exemplar protocol with
generic `train.csv`/`test.csv` files.

TPC-268 is evaluated with its official exemplar-guided LOCA protocol. The
repository provides the checkpoint-compatible LOCA runner. Run it from the
repository root:

```bash
python scripts/evaluation/evaluate_tpc268.py \
  --config-file "$CONFIG_FILE" \
  --checkpoint "$CHECKPOINT" \
  --root "$TPC268_ROOT" \
  --extra "$TPC268_EXTRA" \
  --output-dir "$EVAL_ROOT/tpc268" \
  --image-size 512 \
  --batch-size 1 \
  --num-workers 8 \
  --num-objects 3 \
  --epochs 200 \
  --learning-rate 1e-4
```

Set the dataset locations before running:

```bash
export TPC268_ROOT="/path/to/TPC-268"
export TPC268_EXTRA="/path/to/TPC-268-extra"
```

The runner reads `splits/tpc268_{train,val,test}.txt`,
`annotations/tpc268_annotations.json`, and `density_maps_512/`, then reports
validation and test MAE, RMSE, and R². Do not replace this protocol with the
generic image-level regression helper.

## Training from scratch on PlantCLEF

PlantCLEF 2024, 2025, and 2026 share the single-plant training-set lineage.
Download the official release from the [PlantCLEF page](https://www.imageclef.org/PlantCLEF2024):

```text
PLANTCLEF_ROOT/
├── PlantCLEF2024singleplanttrainingdata.csv
└── images_max_side_800/<species_id>/<image>.jpg
```

```bash
python scripts/prepare_plantclef2025.py --root "$PLANTCLEF_ROOT"
python -m dinov3.run.submit dinov3/train/train.py \
  --nodes 4 --config-file dinov3/configs/train/vitl_plantclef_pretrain.yaml \
  --output-dir "$OUTPUT_DIR" \
  train.dataset_path="PlantCLEF2025:split=TRAIN:root=$PLANTCLEF_ROOT"
```

The plant recipe uses plant-domain normalization and augmentations. Gaussian
blur is intentionally absent from the plant transform pipeline.

![Plant datasets and tasks](assets/figures/data.png)

## Citation

```bibtex
@misc{plantdino,
      title={Pl@ntDINO: Learning from Crowdsourced Plant Images at Global Scale},
      author={Ilyass Moummad and Hervé Goëau and Jean-Christophe Lombardo and Pierre Bonnet and Alexis Joly},
      year={2026},
      eprint={2612.30777},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.30777},
}
```
