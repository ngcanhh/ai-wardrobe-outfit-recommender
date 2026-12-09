"""Train a supervised image head on a pinned, audited real-photo dataset.

Run: python -m scripts.train_vision --download --per-class 400
No wardrobe photos are used. Real RGB product images, not synthetic fixtures.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import ssl
import time
from urllib.request import urlopen

import certifi
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
from torchvision.models import MobileNet_V3_Small_Weights

from wardrobe.vision import VISION_VERSION, build_backbone, image_embedding

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/fashion-product-images-small"
OUT = ROOT / "artifacts/vision-v1"
REVISION = "3859c76db2f6f3d3b9a3863345e3ccdbff75879d"
FILES = ["train-00000-of-00002-6cff4c59f91661c3.parquet", "train-00001-of-00002-bb459e5ac5f01e71.parquet"]
GROUPS = {
    "top": {"Tshirts", "Shirts", "Tops", "Sweaters", "Sweatshirts", "Tunics", "Tank Tops"},
    "pants": {"Jeans", "Trousers", "Shorts", "Capris", "Leggings", "Track Pants", "Tracksuits"},
    "skirt": {"Skirts"}, "dress": {"Dresses"}, "jacket": {"Jackets", "Blazers", "Rain Jacket", "Coats"},
    "shoes": {"Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals", "Flip Flops", "Sports Sandals"},
    "other": {"Handbags", "Watches", "Belts", "Wallets", "Sunglasses", "Backpacks", "Perfume and Body Mist", "Necklace and Chains"},
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen("https://www.kaggle.com/api/v1/datasets/view/paramaggarwal/fashion-product-images-small", context=context, timeout=30) as response:
        license_info = json.load(response)
    if license_info.get("licenseName") != "MIT":
        raise ValueError("Source license changed; recheck before downloading.")
    source = {"original": "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small",
              "mirror": "ashraq/fashion-product-images-small", "revision": REVISION, "original_license": "MIT", "files": []}
    for filename in FILES:
        path = RAW / filename
        if not path.exists():
            url = f"https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/{REVISION}/data/{filename}"
            with urlopen(url, timeout=90, context=context) as response, path.with_suffix(".part").open("wb") as target:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 160_000_000:
                        raise ValueError("Dataset shard exceeds 160 MB bound")
                    target.write(chunk)
            path.with_suffix(".part").replace(path)
        source["files"].append({"path": filename, "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()})
    dump(RAW / "source.json", source)


def image_hashes(image):
    rgb = image.convert("RGB")
    pixels = sha256(rgb.tobytes() + str(rgb.size).encode()).hexdigest()
    small = np.asarray(rgb.convert("L").resize((32, 32)), dtype=float)
    spectrum = dctn(small, norm="ortho")[:8, :8].flatten()
    bits = spectrum[1:] > np.median(spectrum[1:])
    return pixels, np.packbits(bits).tobytes().hex()


def prepare(per_class):
    source = json.loads((RAW / "source.json").read_text())
    if source["revision"] != REVISION or source["original_license"] != "MIT":
        raise ValueError("Unexpected dataset provenance")
    records = []
    ids = set()
    article_map = {article: label for label, articles in GROUPS.items() for article in articles}
    for entry in source["files"]:
        path = RAW / entry["path"]
        if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Dataset shard checksum mismatch")
        table = pq.read_table(path, columns=["id", "articleType", "productDisplayName", "image"])
        for row in table.to_pylist():
            if row["id"] in ids:
                raise ValueError("Duplicate product ID in metadata")
            ids.add(row["id"])
            label = article_map.get(row["articleType"])
            if label:
                row["label"] = label
                records.append(row)
    random.Random(42).shuffle(records)
    chosen = defaultdict(list)
    seen_pixels, seen_phash = set(), set()
    counters = Counter()
    for row in records:
        if len(chosen[row["label"]]) >= per_class:
            continue
        try:
            path_name = row["image"]["path"]
            if path_name is not None and Path(path_name).stem != str(row["id"]):
                counters["id_image_path_mismatch"] += 1
                continue
            if path_name is None:
                counters["embedded_image_without_separate_filename"] += 1
            raw = row["image"]["bytes"]
            image = Image.open(BytesIO(raw)).convert("RGB")
            pixels, phash = image_hashes(image)
            if pixels in seen_pixels or phash in seen_phash:
                counters["duplicate_pixels_or_exact_phash"] += 1
                continue
            seen_pixels.add(pixels)
            seen_phash.add(phash)
            chosen[row["label"]].append({"id": str(row["id"]), "label": row["label"], "article_type": row["articleType"],
                "name": row["productDisplayName"], "pixels_sha256": pixels, "phash": phash, "image_sha256": sha256(raw).hexdigest(), "raw": raw})
        except (OSError, TypeError, ValueError) as error:
            counters["unreadable_images"] += 1
    samples = [row for label in sorted(GROUPS) for row in chosen[label]]
    if any(len(chosen[label]) < 25 for label in GROUPS):
        raise ValueError(f"Insufficient images per class: {dict((k,len(v)) for k,v in chosen.items())}")
    indices = np.arange(len(samples))
    labels = [row["label"] for row in samples]
    train, holdout = train_test_split(indices, test_size=0.4, stratify=labels, random_state=42)
    valid, test = train_test_split(holdout, test_size=0.5, stratify=[labels[i] for i in holdout], random_state=42)
    splits = {"train": train, "validation": valid, "test": test}
    manifest = []
    for split, values in splits.items():
        for index in values:
            manifest.append({**{key: value for key, value in samples[index].items() if key != "raw"}, "split": split})
    dump(OUT / "manifest.json", manifest)
    return samples, splits, source, {"source_rows": len(ids), "mapped_candidates": len(records), "retained": len(samples),
        "class_counts": dict((label, len(chosen[label])) for label in sorted(GROUPS)), "exclusions": dict(counters),
        "split_overlap_ids": 0, "split_overlap_pixel_hashes": 0, "split_overlap_exact_phash": 0,
        "duplicate_policy": "Deduplicate decoded RGB and equal 63-bit perceptual hashes before split. Similar but unequal hashes may still leak near-duplicates."}


def train(per_class=400, download_weights=False):
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    samples, splits, source, audit = prepare(per_class)
    print("Audited:", audit, flush=True)
    checkpoint = OUT / "backbone.pth"
    if not checkpoint.exists():
        if not download_weights:
            raise ValueError("Missing pretrained backbone; run with --download")
        url = MobileNet_V3_Small_Weights.IMAGENET1K_V1.url
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(url, context=context, timeout=60) as response:
            content = response.read(20_000_001)
        if len(content) > 20_000_000 or not sha256(content).hexdigest().startswith("047dcff4"):
            raise ValueError("Official MobileNet weights checksum or size mismatch")
        checkpoint.write_bytes(content)
    backbone = build_backbone(checkpoint)
    vectors = []
    for offset in range(0, len(samples), 32):
        images = [Image.open(BytesIO(row["raw"])).convert("RGB") for row in samples[offset:offset + 32]]
        vectors.append(image_embedding(backbone, images))
        if offset % 320 == 0:
            print("Encoded", min(offset + 32, len(samples)), "/", len(samples), flush=True)
    x = np.vstack(vectors)
    y = np.array([row["label"] for row in samples])
    np.savez_compressed(OUT / "embeddings.npz", features=x, product_ids=np.array([row["id"] for row in samples]), labels=y)
    best = None
    trials = []
    for c in (0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        model.fit(x[splits["train"]], y[splits["train"]])
        score = f1_score(y[splits["validation"]], model.predict(x[splits["validation"]]), average="macro")
        trials.append({"C": c, "validation_macro_f1": float(score)})
        if best is None or score > best[0]:
            best = (score, model, c)
    _, model, c = best
    test = splits["test"]
    predicted = model.predict(x[test])
    majority = Counter(y[splits["train"]]).most_common(1)[0][0]
    baseline = np.repeat(majority, len(test))
    report = {"model_id": "vision-mobilenet-v3-small-v1", "task": "single-image garment type classification, NOT outfit compatibility",
        "trained_utc": datetime.now(timezone.utc).isoformat(), "feature_version": VISION_VERSION,
        "source": source, "audit": audit, "seed": 42, "requested_per_class": per_class,
        "splits": {split: {"n": len(values), "classes": dict(Counter(str(y[i]) for i in values))} for split, values in splits.items()},
        "backbone": "torchvision MobileNetV3 Small IMAGENET1K_V1, frozen, 576-D embeddings",
        "head": "supervised class-balanced logistic regression on real image embeddings", "selected_C": c,
        "validation_trials": trials, "test_accuracy": float(accuracy_score(y[test], predicted)),
        "test_macro_f1": float(f1_score(y[test], predicted, average="macro")),
        "majority_baseline_accuracy": float(accuracy_score(y[test], baseline)),
        "majority_baseline_macro_f1": float(f1_score(y[test], baseline, average="macro")),
        "classification_report": classification_report(y[test], predicted, output_dict=True, zero_division=0),
        "confusion_labels": list(model.classes_), "confusion_matrix": confusion_matrix(y[test], predicted, labels=model.classes_).tolist(),
        "limitations": ["Source images are small RGB studio product images, often 60×80, unlike cluttered personal photos.",
            "Backbone pretrained on ImageNet; possible overlap with pretraining corpus not audited.",
            "Only type head trained; no outfit compatibility labels in this dataset; no beauty probability.",
            "Foreground GrabCut color suggestions are separate heuristics, not a trained semantic segmentation model.",
            "No systematic human evaluation or multi-seed confidence interval. Model scores are not calibrated confidence."],
        "elapsed_seconds": round(time.monotonic() - started, 2)}
    dump(OUT / "model.json", {"feature_version": VISION_VERSION, "model_id": report["model_id"], "classes": list(model.classes_),
        "weights": model.coef_.tolist(), "intercept": model.intercept_.tolist(), "backbone_sha256": sha256(checkpoint.read_bytes()).hexdigest()})
    dump(OUT / "report.json", report)
    dump(ROOT / "docs/vision-report.json", report)
    # Save a small real held-out gallery, never added to the personal wardrobe.
    gallery = []
    for label in model.classes_:
        examples = [int(index) for index in test if y[index] == label][:3]
        for index in examples:
            row = samples[index]
            filename = f"test-{row['id']}.jpg"
            Image.open(BytesIO(row["raw"])).convert("RGB").save(OUT / filename, format="JPEG")
            gallery.append({"filename": filename, "id": row["id"], "label": row["label"], "name": row["name"], "split": "test"})
    dump(OUT / "test-gallery.json", gallery)
    print(json.dumps({key: report[key] for key in ["model_id", "test_accuracy", "test_macro_f1", "majority_baseline_accuracy", "elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--per-class", type=int, default=400)
    args = parser.parse_args()
    if not 25 <= args.per_class <= 2000:
        parser.error("per-class must be between 25 and 2000")
    if args.download:
        download()
    train(args.per_class, download_weights=args.download)
