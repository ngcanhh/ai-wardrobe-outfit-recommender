# ML and agent roadmap

## Implemented milestones

**2026-12-09:** real-photo clothing recognition using a frozen MobileNetV3 backbone and a trained classification head. See the [vision report](VISION_REPORT.md). Fashion Product Images supports category recognition, not outfit compatibility. Image recognition is implemented; an agent and outfit compatibility learned from outfit images remain future work.

**2026-11-18:** downloaded pinned xthan Polyvore metadata, audited item IDs/splits, trained logistic regression, and integrated its artifact. See the [metadata report](TRAINING_REPORT.md) and [JSON metrics](training-report.json). This model uses metadata rather than original photos or image embeddings.

The following records earlier source research and future design. It does not claim that every proposed capability is implemented or every source is currently accessible.

## Dataset choices

| Source | Role and observed structure | Access and rights considerations |
| --- | --- | --- |
| [mvasil/fashion-compatibility](https://github.com/mvasil/fashion-compatibility) | Candidate for compatibility/FITB; research implementation and dataset links. | Its BSD-3-Clause code license does not automatically license every photo. The old PyTorch environment should not be copied directly into this app. |
| [Author-linked Hugging Face dataset](https://huggingface.co/datasets/mvasil/polyvore-outfits/tree/main) | Earlier listing included disjoint/nondisjoint data and item metadata; packaging may differ from legacy archives. | The surveyed listing declared CC-BY-4.0 and gated access requiring login/terms acceptance and account information. File contents and complete image rights were not audited. |
| [xthan/polyvore-dataset](https://github.com/xthan/polyvore-dataset) | Separate Polyvore version using `train/valid/test_no_dup.json`, `set_id`, item indices, and `SetID_ItemIndex` questions. Selected for the implemented metadata experiment. | Apache-2.0 repository; photo rights need separate checks. The README reports dead original URLs and points to an unofficial Kaggle mirror. Do not mix its IDs with mvasil IDs. |
| [DeepFashion Attribute Prediction](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) | Categories, attributes, bounding boxes, and dataset splits; not inherently outfit compatibility labels. | [DeepFashion terms](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html) restrict use to non-commercial research and restrict redistribution. Images were not downloaded/audited in the survey. |
| [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) | Product categories and photos; now used for the implemented classifier. | The later vision experiment recorded the source MIT declaration, pinned mirror, shard checksums, sampling audit, and limitations. See the vision report rather than treating earlier survey uncertainty as the final status. |

## Audit before future training

The [legacy mvasil loader](https://raw.githubusercontent.com/mvasil/fashion-compatibility/master/polyvore_outfits.py) resolves question `(set_id, index)` to item IDs and then metadata/semantic category. Legacy files include train/validation/test JSON, compatibility questions, and fill-in-the-blank JSON. Confirm the actual downloaded packaging before relying on this layout.

Record a manifest and report covering:

1. Source, pinned version, splits, download date, inspected terms, and image access. Keep unlicensed datasets or restricted images out of Git.
2. String IDs with a dataset/version namespace and explicit question → set/index → item → metadata → photo mapping. Do not join by row order or guessed filenames.
3. Duplicate IDs, orphan references, missing/corrupt photos, unknown categories, and invalid labels, with counts and rejection rates.
4. Cross-split item overlaps and content hashes. Verify disjointness rather than relying on a split name; different-ID duplicate photos can leak information.
5. Manual samples checking image/category agreement, collages, backgrounds, and accessories, with recorded decisions.
6. Locked checksums before experiments. Subsample by documented seed and report retained coverage.

## Small image compatibility pipeline

Start with an audited subset and a compact frozen pretrained encoder, such as MobileNet or ResNet18. Use CPU or supported MPS. Check Python/wheel compatibility before adding dependencies; a separate stable ML environment may be appropriate on other machines.

Extract colors only from inspected crops or masks. Crops can still contain background; abstain on unsuitable masks. Cache features by image checksum plus backbone/preprocessing version. A new garment should require one feature extraction rather than full model retraining.

For compatibility, try category-aware pair features pooled with mean/min and a small logistic regression or MLP. Keep general compatibility separate from personal preferences. Existing outfits are weak positives. Same-category substitutions can create contrastive examples, but avoid known original outfits and document noisy labels. Training sampling must use only training information.

Save weights, feature schema, category mapping, preprocessing/backbone version, manifest hash, seed, configuration, dependency versions, and validation metrics. Load only trusted project artifacts; avoid arbitrary pickle/checkpoint deserialization.

## Fair evaluation

- Keep train/validation/test separate. Tune on validation and freeze choices before testing. Verify that training and negative generation do not use held-out items or outfits.
- Compare model and baseline on the same evaluation manifest, questions, labels, and missing-feature policy. Use ROC-AUC for compatibility, possibly PR-AUC for imbalance; evaluate FITB by ranking all answer options with a predefined tie policy.
- Do not invent style/weather attributes absent from source data to run the full UI baseline. Document an offline baseline using available features and report subset coverage.
- Save seeds. When feasible, run multiple seeds and report variation or query/outfit bootstrap intervals. Do not treat dependent pairs as independent examples.
- Inspect wins and failures, including wearable synthetic negatives. Report source era, bias, weak labels, and the difference between studio photos and personal wardrobes.
- Do not interpret AUC or logits as universal taste or percentages of looking good. Paper results are not project measurements.

## Integration and future agent

The implemented `TrainedScorer` shares the baseline protocol and validates schema/artifacts. Show the trained model/version only after successful loading; explain baseline fallback. Hard filters and outfit generation stay ahead of scoring, so models cannot suggest unavailable or unowned clothes.

A future agent could use restricted tools to read wardrobe/history, normalize a request, and call the recommender. “An outfit for school with top A01” maps to `occasion=school`, `required_id=A01`. Ask about ambiguous references or contradictions rather than inventing item IDs. Wardrobe/history changes should be explicit user actions.

Recognition suggestions remain reviewable before saving. Read the wardrobe from SQLite when tools run; do not fine-tune an LLM to memorize personal clothes. Adding one item should not require retraining an LLM or compatibility model.
