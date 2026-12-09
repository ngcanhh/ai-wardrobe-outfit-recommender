# AI Wardrobe & Outfit Recommender

A local Python, Streamlit, and SQLite app for managing clothes you own, recognizing clothing photos, and recommending up to three outfits. The interface and documentation are in English.

Includes computer vision trained on real product photos, automatic Open-Meteo weather for **Hanoi, Singapore, and Stockholm**, generated clothing IDs, photo storage, wear history, and feedback. Personal photos stay on your computer and are not used for training. Fit and formality are absent from the current interface and recommendation rules.

## Open the app on this Mac

Double-click **Start AI Wardrobe.command** in the project folder. Keep its Terminal window open while using the app. The app opens in your default browser at [http://127.0.0.1:8501](http://127.0.0.1:8501). Safari or Chrome works; there is no separate app to install. Press **Control+C** in Terminal to stop it.

The launcher uses the existing `.venv` environment and downloads the verified official backbone if missing. For a fresh clone, complete setup below first. If macOS prevents opening the launcher, use the Terminal command below. Read the [step-by-step user guide](docs/USER_GUIDE.md).

## First-time setup

Tested on Apple Silicon, macOS 26.6, Python 3.15.2, PyTorch 2.15.0, torchvision 0.29.2, and OpenCV 5.1.0.95. Pinned dependencies reflect this machine. Intel Macs or older macOS/Python versions may require compatible package versions.

```bash
git clone https://github.com/ngcanhh/ai-wardrobe-outfit-recommender.git
cd ai-wardrobe-outfit-recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.download_models
python -m streamlit run app.py
```

For an existing installation, run from the project folder:

```bash
./.venv/bin/python -m streamlit run app.py
```

If port 8501 is busy, append `--server.port 8502` and visit [http://127.0.0.1:8502](http://127.0.0.1:8502).

Trained heads and reports are in `artifacts/`. On a fresh clone, `scripts.download_models` downloads the official MobileNetV3 backbone (about 10 MB) and verifies its full SHA256 against the model configuration. It does not retrain or download a dataset. The backbone and embedding cache are excluded from Git. Recognition and recommendations work offline after setup; weather requires Internet. No weather API key is configured for current personal, non-commercial use.

## Add clothes and photos

1. Choose **Personal wardrobe → Wardrobe → Add item**.
2. Upload one JPEG, PNG, or WebP photo, up to 8 MB and 25 megapixels. Use good light and a simple background.
3. Review the suggested category, color, and name. Inspect the foreground mask if the color looks wrong, and correct suggestions before saving.
4. Choose a status and at least one style. Secondary color, pattern, notes, and suitable weather tags are under **Additional details**.
5. Click **Add to wardrobe**. An ID is generated on save.

| Category | Example ID |
| --- | --- |
| Top | `A0001` |
| Pants | `Q0001` |
| Skirt | `V0001` |
| Dress | `D0001` |
| Shoes | `G0001` |
| Jacket | `K0001` |

IDs stay fixed after edits, are never reused after deletion, and are allocated atomically in SQLite. Legacy IDs such as `A01` remain readable. You can add items without photos. Legacy fit and formality fields remain readable in old data but do not affect filtering or scoring.

Pillow validates photos, corrects EXIF orientation, resizes to at most 1600 pixels, and saves JPEG without metadata after form confirmation. Removed photo files remain available for history snapshots; automatic cleanup is not implemented.

## Get outfits with weather

Open **Outfits** and select **Hanoi**, **Singapore**, or **Stockholm**. Current Open-Meteo conditions are fetched automatically and applied as a weather tag. Only the selected city coordinates are sent; the current interface does not use GPS or IP lookup.

Temperature, feels-like temperature, conditions, and observation time appear in the city timezone. Each city has a separate cache for up to 30 minutes. Use **Refresh weather**, or **Enter weather manually** if the API fails. Model timestamps more than three hours old are rejected. Failures are shown explicitly rather than replaced with invented weather.

App-specific tags use feels-like temperature: below 20 °C → Cold; at least 28 °C → Hot; otherwise → Mild. Rain codes or precipitation take precedence as Rainy; snow codes map to Cold. One tag cannot describe simultaneous cold and rain. Cold weather defaults to allowing an optional jacket.

Choose an occasion, preferred style, and any required item, then click **Find my outfits →**. Supported structures are top + pants/skirt + shoes, or dress + shoes, plus at most one jacket. Only available items in your wardrobe are used. Missing items and conflicts are explained. Clothing weather tags remain manual because a photo cannot reliably determine warmth or water resistance. Strict weather filtering excludes untagged items too.

Source: [Open-Meteo documentation](https://open-meteo.com/en/docs). Current conditions are model estimates, not an all-day forecast or a measurement at your home. See the [API terms](https://open-meteo.com/en/terms) before commercial use.

## Test AI and save history

- **Test AI → Image recognition:** try your own photo or one of 21 public held-out photos. Samples are not automatically added to your wardrobe. Expand **Real-image training and test results** for metrics and limitations.
- **Test AI → Outfit evaluation:** inspect real Polyvore metadata examples or compare a valid wardrobe outfit with the rule baseline. Switch engines in the sidebar.
- Below a recommendation, save feedback, a note, or **I wore this outfit** with a date. Only dated wear records affect repetition penalties. Feedback does not automatically retrain a model.
- **History:** edit or delete records. Snapshots retain names, photos, attributes, and weather from save time.
- **Sample wardrobe:** try 12 fictional items in a separate database. These are not training data and do not mix with your personal wardrobe. Deleted sample items do not return on every rerun.

## Trained computer vision

Photos come from [Fashion Product Images (Small), Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), using the [ashraq Hugging Face mirror](https://huggingface.co/datasets/ashraq/fashion-product-images-small) pinned to `3859c76db2f6f3d3b9a3863345e3ccdbff75879d`. Original Kaggle metadata declares MIT, version 1. Source information and checksums are recorded in the report. This dataset is separate from Polyvore.

Two Parquet shards contain 44,072 rows with embedded RGB images. Sampling and deduplication retained **2,383 real images** across six clothing categories and an Other class:

| Split | Images |
| --- | ---: |
| Train | 1,429 |
| Validation | 477 |
| Held-out test | 477 |

A frozen ImageNet-pretrained **MobileNetV3 Small** produces 576-dimensional embeddings. A supervised logistic regression head is trained on real photos; C is selected on validation before test evaluation. This trains the head rather than fine-tuning the entire CNN.

| Classifier | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MobileNetV3 + trained head | 0.9329 | 0.9150 |
| Majority-class baseline | 0.1677 | 0.0410 |

No product ID, exact RGB hash, or equal perceptual hash overlaps across splits. Image bytes and metadata share a Parquet row; most paths are null, so an independent filename-to-ID join was not verified. Near-duplicates with different hashes may remain. ImageNet pretraining overlap and performance on independent personal photos were not evaluated.

These are category recognition metrics, not outfit compatibility accuracy. Source photos are small studio images, often 60×80 pixels; phone-photo results may be worse. Colors come separately from GrabCut and palette matching, not the trained classification head. Masks may contain skin, people, or background; review them. The Other class does not guarantee detection of every unsupported image. Model scores are uncalibrated.

See the [vision report](docs/VISION_REPORT.md), [JSON metrics](docs/vision-report.json), and `artifacts/vision-v1/`.

## Reproduce training

```bash
source .venv/bin/activate
python -m scripts.train_vision --download --per-class 400
```

The first run downloads about 272 MB of shards and the official backbone. The pipeline checks source/license metadata, hashes, invalid photos, and duplicates before splitting. Seed 42 controls sampling; skirts and jackets have fewer available images. Omit `--download` when data and backbone are already present.

Outputs include the JSON head, verified backbone loaded with `weights_only=True`, per-image split/hash manifest, embeddings, report, requirements lock, and held-out gallery. Arbitrary Internet pickle files are not loaded. Missing or invalid models produce explicit messages while manual entry stays available.

The separate outfit metadata model was trained on **11,645 original xthan Polyvore outfits**:

```bash
python -m scripts.train_metadata --download
```

It learns names and categories, not image compatibility. Test AUC on 3,144 original/substituted examples is **0.5514**, versus **0.5108** for the offline color baseline: a small improvement. Substituted outfits are noisy contrastive labels, not proof that combinations look bad. Fashion Product Images has no outfit compatibility labels. See the [metadata report](docs/TRAINING_REPORT.md).

## Ranking and limitations

Baseline weights: color 25, style 25, occasion from style 25, weather 15, pattern 10. Neutral preference uses color 20 + neutrals 5. Metadata ML combines up to 60 learned points and 40 baseline points before history/diversity penalties. Engine names record rule context version 2.

Exact recent outfit repeats lose 20 points; recently worn items lose up to 10. Recent outfits can be excluded entirely. Up to three distinct base outfits are selected with diversity penalties up to 15. Changing only the jacket does not create a new base outfit. Scores may be negative and are not calibrated measures of appearance. Search examines at most the first 50,000 combinations in ID order and reports when limited.

There is no conversational agent, chatbot, dedicated multi-item semantic segmentation, or compatibility model trained on outfit images. Adding clothes does not require retraining a model or LLM.

## Tests and local data

```bash
python -m unittest discover -v
```

Tests use isolated databases and mocked weather APIs. Coverage includes held-out photos, offline models, hash splits, foreground color extraction, photo review/save, concurrent IDs, three-city caching, API failures, availability, conflicts, and history. Run the model downloader before vision tests. Reconstructing test accuracy from cached embeddings is skipped on fresh clones until training generates that cache. AppTest may print harmless `missing ScriptRunContext` warnings.

| Path | Contents |
| --- | --- |
| `data/wardrobe.sqlite3` | Personal wardrobe and history |
| `data/demo.sqlite3` | Separate sample wardrobe and history |
| `data/uploads/` | Personal photos |
| `data/raw/` | Downloaded public datasets |
| `artifacts/vision-v1/` | Vision model and reports |
| `artifacts/polyvore-metadata-v1/` | Outfit metadata model and reports |
| `wardrobe/` | Storage, models, ranking, weather, vision, and UI |
| `scripts/` | Model downloader and training pipelines |

To back up, stop the app and copy the entire `data/` directory, including any `-wal`/`-shm` files, plus `artifacts/`. Do not copy only a live SQLite file while writes are in progress. Personal data, secrets, raw datasets, and virtual environments are excluded from Git.

Configuration: `WARDROBE_DATA_DIR`, `WARDROBE_MODEL_DIR`, `WARDROBE_VISION_DIR`, and `WARDROBE_TIMEZONE`. Dates default to `Asia/Ho_Chi_Minh`. The app binds to `127.0.0.1` for one local user. Login, cloud sync, and multi-user access controls are not implemented. GitHub hosts the source code; it is not a deployed app.
