# Third-party sources

This repository contains application code and locally trained model artifacts. Personal wardrobe databases, uploaded photos, raw downloaded datasets and virtual environments are excluded from Git.

## Computer vision backbone

`python -m scripts.download_models` downloads the official pretrained **MobileNetV3 Small IMAGENET1K_V1** checkpoint distributed by torchvision into `artifacts/vision-v1/backbone.pth`. The downloaded checkpoint is excluded from Git:

- Source: https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
- Documentation: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html
- The torchvision license is retained in `licenses/torchvision-LICENSE`.

The image classification head in `artifacts/vision-v1/model.json` was trained for this project; it is separate from the pretrained backbone. Model and dataset limitations are described in `docs/VISION_REPORT.md`.

## Fashion Product Images (Small)

The small public held-out image gallery, its metadata and derived numeric features come from **Fashion Product Images (Small)**, provided by **Param Aggarwal**:

- Original: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
- Mirror: https://huggingface.co/datasets/ashraq/fashion-product-images-small
- Pinned mirror revision: `3859c76db2f6f3d3b9a3863345e3ccdbff75879d`
- The original Kaggle dataset metadata declares the license as **MIT**, version 1. The source declaration, shard checksums, sampling procedure and evaluation scope are recorded in `artifacts/vision-v1/report.json` and `docs/VISION_REPORT.md`.

These are public dataset samples, not the user's personal clothing photos. Raw dataset archives are not included. See the original source for dataset terms and attribution.

## Polyvore metadata model

The metadata compatibility model was trained using the author-provided dataset in https://github.com/xthan/polyvore-dataset at commit `ba8aa71b6589e8920d172a8b5df84746be724d00`. The source repository's Apache-2.0 license is retained in `licenses/polyvore-dataset-LICENSE`. No original Polyvore images are included. See `docs/TRAINING_REPORT.md` for the limits of the weak compatibility labels.

## Weather

Weather data is requested at runtime from https://open-meteo.com/. It is not bundled with this repository. The app displays attribution; review https://open-meteo.com/en/terms before using the free API outside personal/non-commercial use.
