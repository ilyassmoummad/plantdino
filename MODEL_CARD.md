---
library_name: transformers
pipeline_tag: image-feature-extraction
tags:
- image-feature-extraction
- plants
- biodiversity
- agriculture
- computer-vision
- self-supervised-learning
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
base_model: facebook/dinov3-vitl16-pretrain-lvd1689m
---

# 🌿 Pl@ntDINO — ViT-L/16

## A foundation model for plant vision

Pl@ntDINO is a plant-specialized self-supervised vision foundation model for
species identification, disease recognition, herbarium analysis, vegetation
plots, segmentation, detection, and counting. It is designed to provide strong
features across plant tasks without fixing a taxonomy or requiring a task-
specific classifier.

This work builds on the DINOv3 architecture, self-distillation method, and
open-source implementation from Meta AI. The PlantDINO contribution is the
plant-domain training, plant-adapted augmentation and normalization, dense-
feature recovery recipe, and broad plant benchmark. Please cite both PlantDINO
and DINOv3 when using this model.

**Paper:** TMLR submission; arXiv preprint link coming soon.  
**Model:** [PlantNet/plantdinov3-vitl-290m](https://huggingface.co/PlantNet/plantdinov3-vitl-290m)  
**Code:** [PlantDINO repository](https://github.com/PlantNet/plantdino)

## Intended use

Use the model as a frozen feature extractor or initialize a downstream model
for plant imagery. Typical applications include visual search, few-shot
classification, species and disease recognition, segmentation, detection, and
plant counting.

The model is not a complete species classifier: it has no fixed label space or
task head. Downstream users should train or calibrate an appropriate head for
their dataset and report performance on held-out data.

## Feature extraction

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

n_reg = model.config.num_register_tokens  # 4
global_embedding = outputs.pooler_output
register_tokens = outputs.last_hidden_state[:, 1 : 1 + n_reg]
patch_tokens = outputs.last_hidden_state[:, 1 + n_reg :]

print(global_embedding.shape)  # (1, 1024)
print(register_tokens.shape)    # (1, 4, 1024)
print(patch_tokens.shape)       # (1, N, 1024)
```

The token sequence is `[CLS] + 4 register tokens + patch tokens`. The global
embedding is useful for retrieval and linear or few-shot probes. Patch tokens
can be reshaped to the input patch grid for dense prediction; with a 512×512
input and a 16-pixel patch size, the grid contains 32×32 = 1024 patch tokens.

The plant preprocessing statistics used by the model are:

```text
mean = (0.442, 0.469, 0.326)
std  = (0.235, 0.221, 0.232)
```

## Training recipe

The released checkpoint described in the paper was obtained by continued
self-supervised training from DINOv3 on 289M Pl@ntNet images: 19M
community-validated observations and 270M unvalidated identification queries.
The recipe has three stages:

1. continued plant-domain pretraining;
2. Gram anchoring, which preserves patch-similarity structure from a shorter
   run while recovering the benefits of long training; and
3. high-resolution adaptation for dense plant features.

Plant-specific augmentations remove Gaussian blur, grayscale, and solarization,
and add posterization and small affine transformations. The model is trained
without plant labels.

This repository also includes a clean PlantCLEF-only, from-scratch ViT-L/16
configuration for reproducible experimentation. That recipe is intentionally
separate from the released 289M-image checkpoint and is not a byte-for-byte
reproduction of it.

## Reported evaluation highlights

The paper evaluates frozen features across 17 plant datasets and six task
groups. The reported group averages are:

| Task group | Pl@ntDINO |
| --- | ---: |
| Species identification | 75.8 |
| Disease identification | 64.7 |
| Variety identification | 75.7 |
| Segmentation | 64.9 |
| Detection | 45.4 |
| Counting (MAE) | 17.05 |

Relative to DINOv3, the paper reports +25 mAP for species retrieval, +17
points for one-shot recognition, +8 F1 on tiled multi-species vegetation
plots, and a 17% reduction in plant-counting error. These are paper benchmark
results; downstream scores depend on the dataset split, head, and evaluation
protocol.

## Limitations

The training distribution is plant-focused but not geographically or
taxonomically uniform. Community and unvalidated images can contain noise,
duplicate observations, privacy-sensitive content, and collection bias. The
model may therefore underperform on underrepresented taxa, regions, imaging
conditions, or agricultural systems. It should not be used as the sole basis
for ecological, agricultural, or regulatory decisions.

## Citation

The PlantDINO paper is currently under review. Replace the placeholder with
the final authors and arXiv identifier when the preprint is public:

```bibtex
@misc{plantdino2026,
  title  = {Pl@ntDINO: A Foundation Model for Any Plant Vision Task},
  author = {PlantDINO authors},
  note   = {TMLR submission; arXiv preprint forthcoming},
  year   = {2026}
}
```

Please also cite DINOv3 and the datasets used in your experiments:

```bibtex
@article{siman2025dinov3,
  title   = {DINOv3},
  author  = {Oquab, Maxime and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}
```

## License

Model use is subject to the [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)
and the terms of the datasets used for training and evaluation. Review those
terms before commercial or redistributed use.
