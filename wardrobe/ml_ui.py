"""Model selection and a small, transparent playground for the user."""
import json
from pathlib import Path

import streamlit as st

from wardrobe.models import Request, valid_structure
from wardrobe.scoring import BaselineScorer
from wardrobe.trained import TrainedScorer


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_ns: int) -> TrainedScorer:
    return TrainedScorer(Path(path))


def available_model(directory: Path):
    path = directory / "model.json"
    if not path.is_file():
        return None, "No model artifact found. Run the training pipeline before selecting ML."
    try:
        return load_model(str(path), path.stat().st_mtime_ns), None
    except (OSError, ValueError, KeyError, ImportError) as error:
        return None, f"Could not load the model; using the baseline. Details: {error}"


def model_test_page(repo, directory: Path, model, render_item, show_title=True):
    if show_title:
        st.title("Test AI")
    if model is None:
        st.info("No model is loaded. See the training instructions in the README.")
        return
    st.success(f"Trained model: {model.name}")
    st.caption("This outfit ranker learns from Polyvore item names and categories. A separate computer vision model handles image recognition. Classification accuracy does not measure outfit compatibility.")
    report_path = directory / "report.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        st.warning("Could not read the evaluation report. Estimated metrics are not shown.")
        report = None
    if report:
        metadata = report["metadata"]
        st.write(f"Trained on **{metadata['train_positive_outfits']:,} original outfits**, with **{metadata['train_examples']:,} total examples** including same-category substitutions. Validation and test sets are held out, with no overlapping item IDs in the metadata audit.")
        official = report["official_compatibility_subset"]
        fitb = report["official_fitb_subset"]
        rows = []
        contrastive = report["contrastive_evaluation"]["test"]
        if contrastive["n"] and contrastive["model_auc"] is not None:
            rows.append({"Evaluation": "AUC · original / substituted outfits · held-out test",
                         "Examples": contrastive["n"], "Model": round(contrastive["model_auc"], 4), "Color baseline": round(contrastive["baseline_color_auc"], 4)})
        if official["n"] and official["model_auc"] is not None:
            rows.append({"Evaluation": "Compatibility AUC · official benchmark subset",
                         "Examples": official["n"], "Model": round(official["model_auc"], 4), "Color baseline": round(official["baseline_color_auc"], 4)})
        if fitb["retained"]:
            rows.append({"Evaluation": "Fill-in-the-blank accuracy · official subset",
                         "Examples": fitb["retained"], "Model": round(fitb["model_accuracy"], 4), "Color baseline": round(fitb["baseline_color_accuracy"], 4)})
        if rows:
            st.table(rows)
        if not fitb["retained"]:
            st.info("FITB accuracy is unavailable: no question retains all options after category filtering. No replacement accuracy is reported.")
        st.caption("Only questions whose items are all supported and form valid outfits are retained. Accessories are not removed while keeping the original label. These are subset results. The offline color baseline differs from the full app baseline.")
        if official["n"] < 100:
            st.caption(f"The official subset has only {official['n']} examples, too few for strong conclusions. Also review the original/substituted test results and inspect real outfits.")
        st.warning("Incompatibility labels may include wearable combinations. Metrics do not show that the model understands personal taste or objectively measures appearance. App scores also include occasion and weather rules.")
        with st.expander("View the full audit, configuration, and results"):
            st.json(report)
    st.subheader("Test your own wardrobe")
    items = repo.list_items()
    if not items:
        st.info("Open Wardrobe → Add item to upload a photo and review its details, or choose Sample wardrobe.")
    else:
        by_id = {item.id: item for item in items}
        with st.form("test-my-outfit"):
            ids = st.multiselect("Items to evaluate", list(by_id), format_func=lambda key: f"{key} · {by_id[key].name}")
            if st.form_submit_button("Compare model and baseline"):
                outfit = tuple(by_id[key] for key in ids)
                if not valid_structure(outfit):
                    st.error("Select a top, pants or skirt, and shoes, or a dress and shoes. You may add one jacket.")
                elif any(item.status != "clean" for item in outfit):
                    st.error("Some items are in the laundry or unavailable. Only ready-to-wear outfits can be evaluated.")
                else:
                    for column, item in zip(st.columns(len(outfit)), outfit):
                        with column:
                            render_item(item, compact=True)
                    request = Request()
                    learned = model.score(outfit, request)
                    baseline = BaselineScorer().score(outfit, request)
                    st.table([{"Scorer": model.name, "Ranking score": round(learned.total, 1)},
                              {"Scorer": "Rules baseline", "Ranking score": round(baseline.total, 1)}])
                    st.caption("These scores are uncalibrated. This compares individual outfits without history or diversity penalties and without weather. Use Outfits to test the full ranking process.")
    examples_path = directory / "examples.json"
    if examples_path.is_file():
        st.subheader("Explore real held-out examples")
        examples = json.loads(examples_path.read_text())
        if examples:
            index = st.selectbox("Held-out test example", range(len(examples)), format_func=lambda index: f"Example {index + 1}")
            sample = examples[index]
            st.table([{"Category": item["category"], "Polyvore name": item["name"]} for item in sample["items"]])
            st.write("Source label: " + ("compatible outfit according to the dataset" if sample["source_label"] else "contrasting outfit labeled incompatible by the dataset (noisy label)"))
            st.caption(f"Model margin: {sample['model_margin']:.3f} · color baseline: {sample['baseline_color_score']:.3f}. This is real metadata; downloadable images are not included with this source.")
