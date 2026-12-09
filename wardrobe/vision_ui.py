"""Photo upload/review and real held-out CV samples, all processed locally."""
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import streamlit as st

from wardrobe.catalog import CATEGORIES, COLORS
from wardrobe.images import normalize_image
from wardrobe.vision import VisionModel, VisionPrediction

LABELS = {**CATEGORIES, "other": "Other / unsupported item"}


@st.cache_resource(show_spinner=False)
def _load(directory: str, modified: int, backbone_modified: int):
    return VisionModel(Path(directory))


def available_vision(directory: Path):
    try:
        path = directory / "model.json"
        backbone = directory / "backbone.pth"
        if not path.is_file() or not backbone.is_file():
            return None, "No vision model found. You can still add photos and choose item details manually."
        import cv2  # validate optional native runtime before claiming photo support
        return _load(str(directory), path.stat().st_mtime_ns, backbone.stat().st_mtime_ns), None
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        return None, f"Could not load image recognition: {error}. You can enter item details manually."


@st.cache_data(show_spinner=False, max_entries=16)
def analyse_photo(raw: bytes, model_fingerprint: str, _model) -> VisionPrediction:
    return _model.predict(Image.open(BytesIO(raw)).convert("RGB"))


def show_prediction(prediction: VisionPrediction, detailed=False):
    st.success(f"Suggested category: {LABELS[prediction.category]}"
               + (f" · Suggested color: {COLORS[prediction.primary_color]}" if prediction.primary_color else ""))
    if prediction.warning:
        st.warning(prediction.warning)
    st.caption("Review these suggestions before saving. The model was trained on real product photos; complex backgrounds or multiple items may cause errors.")
    with st.expander("Inspect the color mask and alternative predictions", expanded=detailed):
        if prediction.mask_preview:
            st.image(prediction.mask_preview, caption="Foreground region used for color extraction. Correct the color manually if the mask includes a person or background.", width=240)
        st.table([{"Category": LABELS[label], "Model score (uncalibrated)": round(value, 3)} for label, value in prediction.alternatives])
        st.caption("Scores describe category predictions, not outfit quality. GrabCut is a separate foreground extraction algorithm; it does not semantically segment clothing.")


def vision_test_page(model, directory: Path):
    st.subheader("Clothing image recognition")
    if model is None:
        st.info("No vision model is loaded. See the setup and training instructions in the README.")
        return
    st.caption("Photos are processed locally. Photograph one item, laid flat or on a hanger, against a simple background with good lighting.")
    uploaded = st.file_uploader("Try your own photo", type=["jpg", "jpeg", "png", "webp"], key="vision-test-upload")
    if uploaded:
        try:
            raw = normalize_image(uploaded.getvalue())
            st.image(raw, width=240)
            with st.spinner("Analyzing photo…"):
                prediction = analyse_photo(raw, model.fingerprint, model)
            show_prediction(prediction, detailed=True)
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Could not analyze the photo: {error}")
    try:
        report = json.loads((directory / "report.json").read_text())
    except (OSError, ValueError):
        st.info("Could not read the vision evaluation report. Estimated metrics are not shown.")
        return
    with st.expander("Real-image training and test results"):
        st.write(f"{report['audit']['retained']:,} real product photos, split by item ID and image hash into train/validation/test sets, seed 42.")
        st.table([{"Classifier": "MobileNetV3 + trained classification head", "Test accuracy": round(report["test_accuracy"], 4), "Test macro F1": round(report["test_macro_f1"], 4)},
                  {"Classifier": "Majority-class baseline", "Test accuracy": round(report["majority_baseline_accuracy"], 4), "Test macro F1": round(report["majority_baseline_macro_f1"], 4)}])
        st.caption("Category recognition on small studio photos. These metrics do not measure outfit compatibility or performance on personal photos with complex backgrounds.")
        st.json(report)
    try:
        gallery = json.loads((directory / "test-gallery.json").read_text())
    except (OSError, ValueError):
        st.info("No test image gallery is loaded.")
        return
    if gallery:
        st.subheader("Real photos from the held-out test set")
        index = st.selectbox("Select a test photo", range(len(gallery)), format_func=lambda i: f"{LABELS[gallery[i]['label']]} · {gallery[i]['id']}")
        sample = gallery[index]
        raw = (directory / sample["filename"]).read_bytes()
        st.image(raw, width=200, caption=f"Source label: {LABELS[sample['label']]} · ID {sample['id']} · public dataset sample")
        show_prediction(analyse_photo(raw, model.fingerprint, model))
    st.caption("Training/test images: Fashion Product Images (Small), Param Aggarwal; ashraq mirror on Hugging Face. The source declares an MIT license. Your personal photos are not used for training.")
