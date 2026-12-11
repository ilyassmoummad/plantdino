# PlantDINO evaluation scripts

These are intentionally small frozen-feature probes for the private
`PlantNet/plantdinov3-vitl-290m` Transformers checkpoint. Authenticate with
Hugging Face outside the repository; no token is read from a file in this
directory.

Run the dataset-specific entry point named in the root [README](../../README.md):

```bash
python evaluate_inat21_plantae.py --train-dir train --test-dir val
python evaluate_herbarium2019.py --train-dir train --test-dir val
python evaluate_dpd.py --train-dir train --test-dir val
python evaluate_meta_album.py --dataset plantnet --data-dir data/PLT_NET_Mini
python evaluate_plantseg.py --train-images train/images --train-masks train/masks \
  --test-images val/images --test-masks val/masks
python evaluate_phenobench_segmentation.py --train-images train/images \
  --train-masks train/semantics --test-images val/images --test-masks val/semantics
python evaluate_phenobench_detection.py --train-images train/images \
  --train-masks train/plant_instances --test-images val/images \
  --test-masks val/plant_instances
python evaluate_tpc268.py --train-csv train.csv --test-csv test.csv \
  --image-root /data/TPC-268
```

The classification and few-shot scripts expect ImageFolder class directories.
The segmentation and detection scripts pair files by stem. The detection helper
is a lightweight patch-objectness smoke test, not a replacement for the
official PhenoBench COCO/AP evaluator.
