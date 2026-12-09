"""Download, audit, train and evaluate the first real Polyvore metadata model.

Run: .venv/bin/python -m scripts.train_metadata --download
Only public metadata from the pinned author repository is used. No private
wardrobe photos, inaccessible image mirrors, or untrusted pickle are loaded.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import ssl
import tarfile
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import certifi
import numpy as np
import sklearn
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from wardrobe.ml_features import (CATEGORY_IDS, COLORS, FEATURE_VERSION, HASH_DIM,
                                  Garment, color_baseline, feature_dict, valid_garments, words)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/polyvore-xthan"
OUT = ROOT / "artifacts/polyvore-metadata-v1"
COMMIT = "ba8aa71b6589e8920d172a8b5df84746be724d00"
ARCHIVE_HASH = "37c36efc67cabdaa58f2d73cbc1c5143d87f9918ff3d4da20e271e40c89e902b"
SEED = 42
FILES = ("README.md", "LICENSE", "category_id.txt", "polyvore.tar.gz")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    for filename in FILES:
        path = RAW / filename
        if path.exists():
            continue
        url = f"https://raw.githubusercontent.com/xthan/polyvore-dataset/{COMMIT}/{filename}"
        with urlopen(url, timeout=60, context=context) as response:
            content = response.read(100_000_001)
        if len(content) > 100_000_000:
            raise ValueError("Dataset file exceeds the 100 MB download bound.")
        path.write_bytes(content)
        print("Downloaded", filename, len(content), flush=True)


def signature(items):
    return tuple(sorted(item.uid for item in items))


def garment(row):
    category = CATEGORY_IDS.get(row.get("categoryid"))
    uid = parse_qs(urlparse(row.get("image", "")).query).get("tid", [""])[0]
    name = row.get("name", "").strip()
    if not category or not uid or not name:
        return None
    tokens = words(name)
    if not tokens:
        return None
    return Garment(uid, category, tokens, tuple(sorted(set(tokens) & COLORS)), name)


def load_data():
    actual_hash = sha256((RAW / "polyvore.tar.gz").read_bytes()).hexdigest()
    if actual_hash != ARCHIVE_HASH:
        raise ValueError("Archive checksum differs from the audited source; stop rather than mix dataset versions.")
    # Read only named metadata members; never extract arbitrary tar paths.
    with tarfile.open(RAW / "polyvore.tar.gz") as archive:
        raw_splits = {split: json.load(archive.extractfile(f"{split}_no_dup.json")) for split in ("train", "valid", "test")}
        official_lines = archive.extractfile("fashion_compatibility_prediction.txt").read().decode().splitlines()
        official_fitb = json.load(archive.extractfile("fill_in_blank_test.json"))
        archive_entries = [{"name": member.name, "bytes": member.size} for member in archive.getmembers()]
    splits = {}
    references = {}
    ref_split = {}
    audit = {"archive_sha256": actual_hash, "archive_entries": archive_entries,
             "split_counts": {}, "item_overlap": {}, "image_check": "No images in archive; legacy image URLs unavailable per author README. No image matching or image training claimed."}
    ids_by_split = {}
    for split, rows in raw_splits.items():
        positives = []
        counters = Counter()
        seen = set()
        ids_all = set()
        for outfit in rows:
            items = []
            for row in outfit["items"]:
                parsed = garment(row)
                reference = f"{outfit['set_id']}_{row['index']}"
                if reference in references:
                    raise ValueError("Duplicate set/index reference")
                references[reference] = parsed
                ref_split[reference] = split
                if parsed:
                    items.append(parsed)
                    ids_all.add(parsed.uid)
                elif row.get("categoryid") in CATEGORY_IDS:
                    counters["missing_name_or_tid"] += 1
                else:
                    counters["ignored_unsupported_category_items"] += 1
            candidate = tuple(sorted(items, key=lambda item: item.category))
            if not valid_garments(candidate):
                counters["outfits_invalid_after_projection"] += 1
                continue
            key = signature(candidate)
            if key in seen:
                counters["duplicate_projected_outfits"] += 1
                continue
            seen.add(key)
            positives.append(candidate)
        splits[split] = positives
        ids_by_split[split] = ids_all
        audit["split_counts"][split] = {"source_outfits": len(rows), "retained_outfits": len(positives),
            "supported_item_ids": len(ids_all), **dict(counters)}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = ids_by_split[a] & ids_by_split[b]
        audit["item_overlap"][a + "/" + b] = len(overlap)
        if overlap:
            raise ValueError("Item IDs overlap across source splits; implement a disjoint subset before training.")
    return splits, references, ref_split, official_lines, official_fitb, audit


def contrastive_examples(positives, seed):
    rng = random.Random(seed)
    pools = defaultdict(dict)
    for outfit in positives:
        for item in outfit:
            pools[item.category][item.uid] = item
    pools = {category: sorted(values.values(), key=lambda item: item.uid) for category, values in pools.items()}
    known = {signature(outfit) for outfit in positives}
    examples, labels = [], []
    seen_negative = set()
    for outfit in positives:
        for attempt in range(40):
            index = rng.randrange(len(outfit))
            replacement = rng.choice(pools[outfit[index].category])
            candidate = outfit[:index] + (replacement,) + outfit[index + 1:]
            key = signature(candidate)
            if replacement.uid != outfit[index].uid and key not in known and key not in seen_negative and valid_garments(candidate):
                examples.extend((outfit, candidate))
                labels.extend((1, 0))
                seen_negative.add(key)
                break
        else:
            raise ValueError("Could not create a distinct same-category contrastive example.")
    return examples, np.array(labels, dtype=int)


def official_compatibility(lines, refs, ref_split):
    examples, labels = [], []
    counters = Counter()
    seen = {}
    for line in lines:
        parts = line.split()
        label = int(parts[0])
        if label not in (0, 1):
            raise ValueError("Invalid compatibility label")
        keys = parts[1:]
        if any(key not in refs for key in keys):
            counters["missing_reference"] += 1
            continue
        if any(ref_split[key] != "test" for key in keys):
            raise ValueError("Official evaluation references non-test data")
        # Do not project away accessories: that could erase the corrupted item
        # but leave the original incompatible label attached to a valid core.
        if any(refs[key] is None for key in keys):
            counters["unsupported_or_missing_item"] += 1
            continue
        outfit = tuple(refs[key] for key in keys)
        if not valid_garments(outfit):
            counters["invalid_app_structure"] += 1
            continue
        sig = signature(outfit)
        if sig in seen:
            if seen[sig] != label:
                raise ValueError("Conflicting labels on identical official outfits")
            counters["duplicate"] += 1
            continue
        seen[sig] = label
        examples.append(outfit)
        labels.append(label)
    return examples, np.array(labels), {"source_questions": len(lines), "retained": len(examples), "classes": dict(Counter(labels)), "excluded": dict(counters)}


def matrix(examples, hasher):
    return hasher.transform(feature_dict(outfit) for outfit in examples)


def evaluate(labels, scores, baseline):
    if len(set(labels)) < 2:
        return {"n": len(labels), "model_auc": None, "baseline_color_auc": None}
    return {"n": len(labels), "model_auc": float(roc_auc_score(labels, scores)),
            "baseline_color_auc": float(roc_auc_score(labels, baseline)),
            "model_accuracy_at_zero_margin": float(accuracy_score(labels, np.asarray(scores) >= 0))}


def fitb_evaluation(questions, refs, ref_split, model, hasher):
    rng = random.Random(SEED)
    correct_model = correct_baseline = retained = 0
    for entry in questions:
        keys = entry["question"] + entry["answers"]
        if any(key not in refs or refs[key] is None or ref_split[key] != "test" for key in keys):
            continue
        context = tuple(refs[key] for key in entry["question"])
        options = [context + (refs[key],) for key in entry["answers"]]
        if not all(valid_garments(outfit) for outfit in options):
            continue
        scores = model.decision_function(matrix(options, hasher))
        baseline = [color_baseline(outfit) for outfit in options]
        # The source always puts the correct answer first; never exploit that
        # ordering. Seeded shuffling makes ties reproducible for both systems.
        order = list(range(len(options)))
        rng.shuffle(order)
        predicted = max(order, key=lambda index: scores[index])
        predicted_baseline = max(order, key=lambda index: baseline[index])
        correct_model += predicted == 0
        correct_baseline += predicted_baseline == 0
        retained += 1
    return {"source_questions": len(questions), "retained": retained,
            "model_accuracy": correct_model / retained if retained else None,
            "baseline_color_accuracy": correct_baseline / retained if retained else None,
            "ties": "seeded shuffled candidate order, seed 42"}


def train():
    started = time.monotonic()
    splits, refs, ref_split, official_lines, official_fitb, audit = load_data()
    print("Audit:", audit["split_counts"], "overlap:", audit["item_overlap"], flush=True)
    hasher = FeatureHasher(n_features=HASH_DIM, input_type="dict", alternate_sign=False)
    generated = {}
    for offset, (split, positives) in enumerate(splits.items()):
        examples, labels = contrastive_examples(positives, SEED + offset)
        generated[split] = (examples, labels, matrix(examples, hasher))
        print("Prepared", split, len(labels), "examples", flush=True)
    train_examples, train_labels, train_x = generated["train"]
    valid_examples, valid_labels, valid_x = generated["valid"]
    trials = []
    best = None
    for c in (1.0, 10.0, 100.0):
        model = LogisticRegression(C=c, solver="liblinear", max_iter=300, random_state=SEED)
        model.fit(train_x, train_labels)
        auc = float(roc_auc_score(valid_labels, model.decision_function(valid_x)))
        trials.append({"C": c, "validation_auc": auc, "iterations": int(model.n_iter_[0])})
        print("Validation", trials[-1], flush=True)
        if best is None or auc > best[0]:
            best = (auc, model, c)
    _, model, selected_c = best
    # Test is first scored only after hyperparameters have been selected.
    heldout = {}
    for split in ("valid", "test"):
        examples, labels, x = generated[split]
        heldout[split] = evaluate(labels, model.decision_function(x), [color_baseline(outfit) for outfit in examples])
    official_examples, official_labels, official_audit = official_compatibility(official_lines, refs, ref_split)
    if official_examples:
        official_scores = model.decision_function(matrix(official_examples, hasher))
        official_metrics = evaluate(official_labels, official_scores, [color_baseline(outfit) for outfit in official_examples])
    else:
        official_scores = []
        official_metrics = {"n": 0, "model_auc": None, "baseline_color_auc": None}
    fitb = fitb_evaluation(official_fitb, refs, ref_split, model, hasher)
    model_id = f"polyvore-metadata-v1-c{selected_c:g}-seed{SEED}"
    metadata = {"dataset": "xthan/polyvore-dataset", "source_commit": COMMIT,
        "archive_sha256": ARCHIVE_HASH, "feature_version": FEATURE_VERSION,
        "seed": SEED, "train_examples": len(train_labels), "train_positive_outfits": len(splits["train"]),
        "selected_C": selected_c, "training_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
        "trained_from": "Metadata names/category only; one same-category replacement per training outfit. No photos.",
        "image_limitation": "Legacy Polyvore URLs unavailable; archive contains no images. No image recognition or photo encoder.",
        "label_limitation": "Curated outfits are weak positives; replaced outfits are noisy contrastive labels, not objective fashion judgements."}
    report = {"model_id": model_id, "metadata": metadata, "audit": audit,
        "validation_trials": trials, "contrastive_evaluation": heldout,
        "official_compatibility_subset": {**official_metrics, "audit": official_audit},
        "official_fitb_subset": fitb,
        "baseline_definition": "Same evaluation examples; average rule-based compatibility between color words actually present in item names, neutral 0.5 if absent. No fabricated style/weather labels. Not the full app baseline.",
        "evaluation_scope": "Official benchmark subset excludes any unsupported/missing item and any invalid app structure; no item is projected away from an official benchmark question. Results are not full-dataset benchmark scores.",
        "split_check": "Item IDs parsed from image URL tid: zero overlap train/valid/test; no image hash check possible without images.",
        "elapsed_seconds": round(time.monotonic() - started, 2)}
    source = {"repository": "https://github.com/xthan/polyvore-dataset", "commit": COMMIT,
        "files": {filename: sha256((RAW / filename).read_bytes()).hexdigest() for filename in FILES},
        "license_note": "Author repository includes Apache-2.0 LICENSE. Image rights are separate; no third-party image mirror downloaded or redistributed. Local educational metadata experiment."}
    dump(RAW / "source.json", source)
    dump(OUT / "model.json", {"model_id": model_id, "feature_version": FEATURE_VERSION, "hash_dim": HASH_DIM,
        "intercept": float(model.intercept_[0]), "weights": model.coef_[0].tolist(), "metadata": metadata})
    dump(OUT / "report.json", report)
    dump(ROOT / "docs/training-report.json", report)
    samples = []
    for label in (1, 0):
        indices = [i for i, value in enumerate(official_labels) if value == label][:5]
        for index in indices:
            samples.append({"source": "official compatibility test subset", "source_label": label,
                "items": [asdict(item) for item in official_examples[index]],
                "model_margin": float(official_scores[index]), "baseline_color_score": color_baseline(official_examples[index])})
    dump(OUT / "examples.json", samples)
    print(json.dumps({"model_id": model_id, "official": official_metrics, "fitb": fitb, "contrastive": heldout, "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download pinned public author metadata, at most 100 MB/file")
    args = parser.parse_args()
    if args.download:
        download()
    train()
