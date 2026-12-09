# Computer vision report — 2026-12-09

`vision-mobilenet-v3-small-v1` was trained on real RGB product photos. The task is **single-image clothing category classification**, separate from outfit compatibility.

## Source and audit

- Original: [Fashion Product Images (Small), Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), version 1. Kaggle API metadata declares MIT. The inspected metadata was saved locally as `data/raw/fashion-product-images-small/original-license.json`.
- Mirror: [ashraq/fashion-product-images-small](https://huggingface.co/datasets/ashraq/fashion-product-images-small), revision `3859c76db2f6f3d3b9a3863345e3ccdbff75879d`. Download required no account during this experiment.
- Two downloaded Parquet shards contain 136,091,680 and 135,404,761 bytes. Full hashes are in the [JSON report](vision-report.json) and local `source.json`. No images or metadata from a different Polyvore version were joined to this dataset.
- There are 44,072 rows, with photos embedded beside metadata IDs; 33,858 rows belong to the selected source groups. Most `image.path` fields are null, so **an independent filename-to-ID join was not verified**. IDs, decoding, and content hashes were checked. Not every source label was manually confirmed.
- Seed 42 sampling retained at most 400 images per class. Exact RGB and equal perceptual hashes were deduplicated before splitting; 47 duplicates were rejected while sampling. No corrupt images or path mismatches were recorded in the selected portion. Near-duplicates with different hashes may remain.

| Category | Retained images |
| --- | ---: |
| Top | 400 |
| Pants | 400 |
| Skirt | 113 |
| Dress | 400 |
| Shoes | 400 |
| Jacket | 270 |
| Other/accessories | 400 |
| **Total** | **2,383** |

Stratified splits: **1,429 train / 477 validation / 477 test**. No product ID, exact RGB hash, or equal perceptual hash overlaps between splits. ImageNet pretraining overlap was not checked. Splits are not separated by brand or photo session.

## Training

The official ImageNet-pretrained [MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) backbone is frozen. Removing its original classifier yields 576-dimensional embeddings. Shared training/inference preprocessing pads images to 224×224 with white, preserves aspect ratio, applies ImageNet RGB normalization, and L2-normalizes embeddings.

A multiclass logistic regression head uses `class_weight=balanced`. Product names, IDs, gender, metadata colors, and split names are excluded from features. C was selected from {0.1, 1, 10} using validation macro F1; **C=10** was fixed before test evaluation. The head is trained, while **the full CNN is not fine-tuned**. No personal user photos were used.

## Measured results

| Classifier | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MobileNetV3 + trained head | **0.932914** | **0.915016** |
| Majority-class baseline | 0.167715 | 0.041036 |

| Class | Test images | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Dress | 80 | 0.9231 | 0.9000 | 0.9114 |
| Jacket | 54 | 0.9245 | 0.9074 | 0.9159 |
| Other | 80 | 0.9753 | 0.9875 | 0.9814 |
| Pants | 80 | 0.9610 | 0.9250 | 0.9427 |
| Shoes | 80 | 0.9877 | 1.0000 | 0.9938 |
| Skirt | 23 | 0.7037 | 0.8261 | 0.7600 |
| Top | 80 | 0.9000 | 0.9000 | 0.9000 |

Skirts have fewer examples and weaker results. Confidence intervals, multiple seeds, systematic manual evaluation, and an independent phone-photo test set are not available. The 93.29% result is not a guarantee for personal photos and does not describe outfit recommendation accuracy. Most source images are small studio photos, often 60×80 pixels.

## App integration

Upload → validate and normalize → predict category and extract foreground colors → user review → save photo and allocate a SQLite ID. Predictions are not automatically saved. Missing models, unsupported items, and recognition failures retain a manual entry path. Output scores are explicitly uncalibrated.

Color extraction is separate: [OpenCV GrabCut](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html) uses an initialized rectangle, retains the largest connected foreground component, and compares colors to a Lab palette. This is **not semantic clothing segmentation** and can include skin, people, or background. The app shows the mask, abstains on empty or unsuitable masks, and allows manual corrections. No color/mask metric is claimed because corresponding segmentation labels are unavailable.

Reviewed category/color attributes help populate the outfit generator. The Polyvore metadata ranker is a separate task. This product-photo dataset has no outfit compatibility labels; no image-based compatibility training result is claimed.

## Reproduction and artifacts

```bash
source .venv/bin/activate
python -m scripts.train_vision --download --per-class 400
python -m unittest discover -v
```

Tracked artifacts include the JSON head, per-image split/hash manifest, report, requirements lock, and 21 held-out gallery photos. The official backbone and embedding cache remain local and are excluded from Git. For a fresh clone, run `python -m scripts.download_models` to fetch and verify the backbone without training. Runtime inference uses no network, loads the backbone with `weights_only=True`, and reads the head from JSON. The cached-embedding artifact test reproduces reported accuracy when the training cache exists; it skips on a fresh clone without that cache.

Environment: Python 3.15.2, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.4, scikit-learn 1.9.1, CPU, seed 42. Extraction/training took about 38 seconds after dependencies and data were downloaded, excluding first imports and downloads.
