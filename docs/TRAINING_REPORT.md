# Initial metadata model report

Training was run on **2026-11-18**. Model: `polyvore-metadata-v1-c1-seed42`. This is an early metadata experiment, rather than an image recognizer or a high-quality personal stylist.

## Source and checks

- Author repository: [xthan/polyvore-dataset](https://github.com/xthan/polyvore-dataset).
- Pinned commit: `ba8aa71b6589e8920d172a8b5df84746be724d00`.
- Archive SHA256: `37c36efc67cabdaa58f2d73cbc1c5143d87f9918ff3d4da20e271e40c89e902b`.
- The downloaded archive has 8,412,072 bytes. Only the three metadata split JSON files, compatibility questions, and FITB questions were read. Explicit archive members are read without arbitrary tar extraction.
- `set_id + items[].index` resolves an item; `tid` in the image URL supplies its item ID. Names and categories become features; IDs are reserved for split auditing and deduplication.
- Categories are checked against `category_id.txt`. Unsupported accessories, invalid outfit structures, missing names/IDs, and duplicate combinations are removed. Full counters are in the [JSON report](training-report.json).
- Supported item IDs have zero overlap for train/validation, train/test, and validation/test. Different-ID duplicate images could not be checked because original images were unavailable.
- The source repository has an Apache-2.0 license; this is not assumed to grant rights to every photo. No unofficial image mirror was downloaded or redistributed. The experiment uses public metadata locally for learning.

| Split | Source outfits | Retained valid outfits | Original + substituted examples |
| --- | ---: | ---: | ---: |
| Train | 17,316 | 11,645 | 23,290 |
| Validation | 1,497 | 761 | 1,522 |
| Test | 3,076 | 1,572 | 3,144 |

## Method

Logistic regression learns pairwise interactions between item names/categories and colors found in names. FeatureHasher has 65,536 dimensions. Item/outfit IDs, prices, likes, outfit titles, and split labels are not features. Personal wardrobe inference supplements names with explicit color and pattern attributes. A small legacy alias dictionary partly normalizes older non-English names, but distribution shift from English Polyvore product names remains possible.

Each original outfit receives one substitution using another item of the same category from the same split. Unchanged examples, known original outfits, and duplicate contrasting examples are excluded. **Substitutions are noisy contrastive labels**, not proof that the resulting outfits look bad. Neither personal wardrobes nor user photos are training data.

Seed: 42. Validation AUC by C: 1 → 0.556658; 10 → 0.546531; 100 → 0.535512. C=1 was selected before test evaluation. Environment: Python 3.15.2, NumPy 2.5.4, scikit-learn 1.9.1; the artifact includes an environment lock.

## Results

| Evaluation | Examples | Model AUC | Color baseline AUC |
| --- | ---: | ---: | ---: |
| Validation original/substituted | 1,522 | 0.556658 | 0.504699 |
| Held-out test original/substituted | 3,144 | 0.551372 | 0.510752 |
| Official compatibility, app-supported subset | 38 | 0.701538 | 0.506154 |

The offline baseline averages color compatibility using colors actually found in names; missing colors use neutral score 0.5. Both systems evaluate the same examples. Style or weather labels are not invented to run the full app baseline, so this baseline differs from the UI baseline.

Of 7,076 official compatibility questions, only 38 remain: 25 positive and 13 negative. Filtering rejects 6,978 for unsupported/missing metadata, 59 for invalid app structure, and 1 duplicate. Accessories are not removed while keeping a question label, because the removed item might determine incompatibility. **The small subset AUC does not represent the full benchmark.**

None of 3,076 original FITB questions retains the full question and all answer choices after current category filtering. FITB accuracy is `null`. No replacement number or alternate task is presented as the original benchmark.

## Interpretation and limits

The main AUC of 0.5514 is only slightly above 0.5 and the color baseline. Confidence intervals, multiple seeds, and systematic manual assessment are not available. This does not establish a reliable personal stylist. Original outfits provide weak compatibility signals; fashion is dated and biased. Without photos, image-to-metadata agreement and visual features cannot be verified. Personal item names and manual labels may differ substantially from source product metadata.

The app transforms the learned margin into up to 60 points and adds up to 40 baseline points, then applies repetition/diversity penalties. Reported AUC evaluates the metadata classifier alone, **not the app's combined 60/40 ranking formula**. Scores are uncalibrated and are not probabilities of looking good. Users can switch to the rule baseline, inspect outfits, and save feedback.

## Reproduce and try

```bash
source .venv/bin/activate
python -m scripts.train_metadata --download
python -m unittest discover -v
python -m streamlit run app.py
```

Model weights, metrics, and held-out examples are in `artifacts/polyvore-metadata-v1/`. Numeric JSON is loaded without Internet pickle deserialization. Open **Test AI → Outfit evaluation** to inspect examples or score items from your wardrobe. **Outfits** ranks with the selected engine while retaining availability and required-item constraints.
