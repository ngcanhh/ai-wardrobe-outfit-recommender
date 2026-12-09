"""Run with: python -m streamlit run app.py"""
from collections import Counter
from hashlib import sha256
import html
import json
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st

from wardrobe.catalog import CATEGORIES, COLORS, COLOR_HEX, OCCASIONS, PATTERNS, STATUSES, STYLES, WEATHERS
from wardrobe.clock import today
from wardrobe.demo import demo_items
from wardrobe.images import normalize_image, save_image
from wardrobe.models import Item, Request
from wardrobe.ml_ui import available_model, model_test_page
from wardrobe.recommender import recommend
from wardrobe.scoring import BaselineScorer
from wardrobe.storage import Repository
from wardrobe.weather import CurrentWeather
from wardrobe.weather_ui import weather_caption, weather_panel
from wardrobe.vision_ui import analyse_photo, available_vision, show_prediction, vision_test_page

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WARDROBE_DATA_DIR", ROOT / "data"))
UPLOADS = DATA / "uploads"
MODEL_DIR = Path(os.environ.get("WARDROBE_MODEL_DIR", ROOT / "artifacts/polyvore-metadata-v1"))
VISION_DIR = Path(os.environ.get("WARDROBE_VISION_DIR", ROOT / "artifacts/vision-v1"))
FEEDBACK = {None: "Not rated", 1: "Like", 0: "Neutral", -1: "Dislike"}

st.set_page_config(page_title="AI Wardrobe · Your wardrobe", page_icon="👕", layout="wide")
st.markdown("""<style>
    .block-container {max-width: 1240px; padding-top: 4.8rem;}
    h1, h2, h3 {letter-spacing: -.035em;}
    [data-testid="stMetric"] {background: #EFEEE8; border-radius: 12px; padding: 14px 18px;}
    .wardrobe-cover {height: 138px; border-radius: 10px; display: flex; align-items: center;
        justify-content: center; font-size: 42px; border: 1px solid #20342a12; margin-bottom: 12px;}
    .eyebrow {font-size: 12px; letter-spacing: .15em; color: #57735F; font-weight: 600;}
</style>""", unsafe_allow_html=True)


def flash(message: str):
    st.session_state["flash"] = message
    st.rerun()


def option(label, values, current=None, **kwargs):
    keys = list(values)
    return st.selectbox(label, keys, index=keys.index(current) if current in keys else 0,
                        format_func=lambda key: values[key], **kwargs)


def show_item(item: Item, compact=False):
    if item.image_name and (UPLOADS / item.image_name).is_file():
        st.image(str(UPLOADS / item.image_name), width="stretch")
    else:
        icons = {"top": "👕", "pants": "👖", "skirt": "▱", "dress": "👗", "shoes": "👟", "jacket": "🧥"}
        # Only trusted catalog colors and symbols are interpolated here.
        st.markdown(f'<div class="wardrobe-cover" style="background:{COLOR_HEX[item.primary_color]}25">{icons[item.category]}</div>', unsafe_allow_html=True)
        st.caption("No photo · illustration")
    st.markdown(f"**{html.escape(item.id)} · {html.escape(item.name)}**")
    st.caption(f"{CATEGORIES[item.category]} · {COLORS[item.primary_color]}"
               + (f" / {COLORS[item.secondary_color]}" if item.secondary_color else ""))
    if not compact:
        st.caption(PATTERNS[item.pattern])
        st.caption(" · ".join(STYLES[value] for value in item.styles))
        st.caption(STATUSES[item.status])


def wardrobe_fingerprint(repo: Repository) -> str:
    value = {"items": [item.to_dict() for item in repo.list_items()],
             "history": [{"ids": wear.item_ids, "date": str(wear.worn_on)} for wear in repo.wear_history()],
             "today": str(today())}
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def item_form(repo: Repository, existing: Item | None = None, vision_model=None):
    generation = st.session_state.get("new-item-generation", 0)
    identity = existing.id if existing else f"new-{generation}"
    photo = st.file_uploader("Clothing photo · up to 8 MB", type=["jpg", "jpeg", "png", "webp"], key=f"photo-{identity}")
    prediction = None
    raw = None
    if photo:
        try:
            raw = normalize_image(photo.getvalue())
            st.image(raw, width=240, caption="This photo will be stored locally")
            if vision_model:
                with st.spinner("Identifying the category and extracting foreground colors…"):
                    prediction = analyse_photo(raw, vision_model.fingerprint, vision_model)
                show_prediction(prediction)
            else:
                st.info("Image recognition is unavailable. You can still select the category and color manually.")
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Could not read the photo: {error}")
            return
    elif existing and existing.image_name and (UPLOADS / existing.image_name).is_file():
        st.image(str(UPLOADS / existing.image_name), width=180, caption="Current photo")
    suggested_category = prediction.category if prediction and prediction.category in CATEGORIES else None
    suggested_color = prediction.primary_color if prediction else None
    category_default = suggested_category if raw else existing.category if existing else None
    color_default = suggested_color if raw else existing.primary_color if existing else None
    name_default = existing.name if existing else (f"{COLORS.get(suggested_color, '')} {CATEGORIES[suggested_category].lower()}".strip() if suggested_category else "")
    # New photo → new widget namespace; previous manual corrections remain stable
    # on ordinary reruns, and a different photo receives fresh suggestions.
    revision = sha256(raw).hexdigest()[:12] if raw else sha256(json.dumps(existing.to_dict(), sort_keys=True).encode()).hexdigest()[:12] if existing else "empty"
    with st.form(f"item-{identity}-{revision}"):
        st.text_input("Clothing ID", value=existing.id if existing else "Generated on save: A / Q / V / D / G / K", disabled=True)
        name = st.text_input("Item name", value=name_default, max_chars=120)
        left, right = st.columns(2)
        with left:
            category = option("Category", {None: "Select a category", **CATEGORIES}, category_default)
            primary = option("Primary color", {None: "Select a primary color", **COLORS}, color_default)
        with right:
            status = option("Status", STATUSES, existing.status if existing else "clean")
            styles = st.multiselect("Style", list(STYLES), default=list(existing.styles) if existing else ["casual"], format_func=STYLES.get)
        with st.expander("Additional details"):
            secondary_default = prediction.secondary_color if raw and prediction else existing.secondary_color if existing and not raw else None
            secondary = option("Secondary color", {None: "None", **COLORS}, secondary_default)
            pattern = option("Pattern", PATTERNS, existing.pattern if existing else "solid")
            weather = st.multiselect("Suitable weather", list(WEATHERS), default=list(existing.weather) if existing else [], format_func=WEATHERS.get, help="Leave blank if unknown. Image recognition cannot measure warmth or water resistance.")
            notes = st.text_area("Notes", value=existing.notes if existing else "", max_chars=2000)
            remove_photo = st.checkbox("Remove current photo", disabled=not existing or not existing.image_name)
        if st.form_submit_button("Save changes" if existing else "Add to wardrobe", type="primary"):
            try:
                if category is None or primary is None:
                    raise ValueError("Review and select a category and primary color before saving.")
                vision = existing.vision if existing and not raw and not remove_photo else None
                if prediction:
                    vision = {"model_id": prediction.model_id, "category": prediction.category,
                              "suggestions": list(prediction.alternatives), "primary_color": prediction.primary_color,
                              "foreground_fraction": prediction.foreground_fraction}
                attributes = dict(name=name.strip(), category=category, primary_color=primary, secondary_color=secondary,
                                  pattern=pattern, styles=tuple(styles), weather=tuple(weather), status=status,
                                  notes=notes.strip(), image_name=None if remove_photo else existing.image_name if existing else None, vision=vision)
                # Validate first; only then persist photo and generate an ID.
                Item.from_dict({**attributes, "id": existing.id if existing else "VALIDATE"})
                if raw:
                    attributes["image_name"] = save_image(photo.getvalue(), UPLOADS)
                if existing:
                    item = Item.from_dict({**attributes, "id": existing.id})
                    repo.update_item(item)
                else:
                    item = repo.add_item_auto(attributes)
                    st.session_state["new-item-generation"] = generation + 1
                flash(f"Saved {item.id} · {item.name}.")
            except ValueError as error:
                st.error(str(error))


def wardrobe_page(repo: Repository, vision_model=None):
    st.title("Your wardrobe")
    st.write("Add photos of your clothes, review their details, and track what is ready to wear.")
    st.caption("Upload one item for category and color suggestions. Review the suggestions before saving; clothing IDs are generated automatically. Personal photos stay on your computer and are not used for training.")
    items = repo.list_items()
    browse, add, edit = st.tabs(["Collection", "Add item", "Edit / delete"])
    with browse:
        a, b, c = st.columns(3)
        category = option("Filter by category", {None: "All categories", **CATEGORIES}, key="browse-category")
        with a:
            search = st.text_input("Search by name or ID", key="browse-search")
        with b:
            status = option("Filter by status", {None: "All statuses", **STATUSES}, key="browse-status")
        with c:
            st.caption(f"{len(items)} items in your wardrobe · {sum(item.status == 'clean' for item in items)} ready to wear")
        visible = [item for item in items if (not category or item.category == category)
                   and (not status or item.status == status)
                   and (not search or search.casefold() in f"{item.id} {item.name}".casefold())]
        only_photos = st.checkbox("Only show items with photos")
        if only_photos:
            visible = [item for item in visible if item.image_name and (UPLOADS / item.image_name).is_file()]
        if not visible:
            st.info("No matching items. Open the Add item tab, or choose Sample wardrobe in the sidebar.")
        counts = Counter(item_id for wear in repo.wear_history() for item_id in wear.item_ids)
        for offset in range(0, len(visible), 3):
            for column, item in zip(st.columns(3), visible[offset:offset + 3]):
                with column, st.container(border=True):
                    show_item(item)
                    st.caption(f"Worn {counts[item.id]} times")
    with add:
        item_form(repo, vision_model=vision_model)
    with edit:
        if items:
            chosen = st.selectbox("Select an item to edit", items, format_func=lambda item: f"{item.id} · {item.name}", key="edit-item")
            item_form(repo, chosen, vision_model)
            with st.expander("Delete an item"):
                st.caption("History keeps the name, details, and photo recorded when you saved it. Photo files are retained for history.")
                confirmed = st.checkbox(f"Delete {chosen.id} from wardrobe", key=f"delete-confirm-{chosen.id}")
                if st.button("Delete item", disabled=not confirmed, key=f"delete-{chosen.id}"):
                    repo.delete_item(chosen.id)
                    flash(f"Deleted {chosen.id}.")
        else:
            st.info("Add an item before editing.")


def request_form(items: list[Item], result_key: str, use_api: bool = False,
                 reading: CurrentWeather | None = None) -> Request | None:
    labels = {item.id: f"{item.id} · {item.name} ({STATUSES[item.status]})" for item in items}
    with st.form("recommend-request"):
        a, b, c = st.columns(3)
        with a:
            occasion = option("Occasion", OCCASIONS, "school")
            if use_api:
                weather = reading.tag if reading else None
                st.text_input("Weather from API", value=WEATHERS.get(weather, "No data available"), disabled=True)
            else:
                weather = option("Manual weather", {None: "Not specified", **WEATHERS})
            style = option("Preferred style", {None: "Any", **STYLES})
        with b:
            required = option("Required item", {None: "No required item", **labels})
            silhouette = option("Outfit structure", {"any": "Any", "separates": "Top + pants/skirt + shoes", "dress": "Dress + shoes"})
            layer = option("Jacket", {"none": "None", "optional": "Optional", "required": "Required"}, "optional" if weather == "cold" else "none")
        with c:
            neutrals = st.checkbox("Prefer neutral colors", help="A soft preference; other colors are still allowed.")
            avoid = st.checkbox("Avoid recent outfits", help="Exclude outfits with exactly the same item IDs. Otherwise, reduce their scores.")
            days = st.number_input("History window (days)", min_value=1, max_value=90, value=7)
        with st.expander("Additional requirements"):
            excluded = st.multiselect("Exclude these items", list(labels), format_func=labels.get)
            strict_weather = st.checkbox("Require matching weather tags", help="Items without weather tags are also excluded. Select a weather condition first.")
        submitted = st.form_submit_button("Find my outfits →", type="primary")
        if submitted:
            try:
                if use_api and (reading is None or not reading.is_fresh()):
                    raise ValueError("No valid API weather is available. Refresh the weather or switch to manual entry.")
                return Request(occasion=occasion, weather=weather, desired_style=style, required_id=required,
                               excluded_ids=tuple(excluded), silhouette=silhouette, layer_mode=layer,
                               prefer_neutrals=neutrals, avoid_recent=avoid, recent_days=int(days),
                               strict_weather=strict_weather,
                               weather_context=reading.context() if use_api and reading else None)
            except ValueError as error:
                st.session_state.pop(result_key, None)
                st.error(str(error))
    return None


def recommend_page(repo: Repository, mode: str, scorer):
    st.markdown('<div class="eyebrow">STYLE YOUR OWN WARDROBE</div>', unsafe_allow_html=True)
    st.title("What will you wear today?")
    st.write("Find combinations from your wardrobe, with an explanation for each suggestion.")
    st.button("＋ Add clothes and photos", on_click=lambda: st.session_state.update(page="Wardrobe"))
    st.caption("Metadata ML recommendations · experimental" if scorer.name.startswith("polyvore") else "Rule-based recommendations")
    items = repo.list_items()
    a, b, c = st.columns(3)
    a.metric("Wardrobe items", len(items))
    b.metric("Ready to wear", sum(item.status == "clean" for item in items))
    c.metric("Wear records", len(repo.wear_history()))
    st.subheader("Tell us about your day")
    if not items:
        st.info("Your wardrobe is empty. Open Wardrobe to add a top, pants or skirt, and shoes, or a dress and shoes. Choose Sample wardrobe to try it now.")
    key = f"result-{mode}"
    use_api, reading = weather_panel(key)
    request = request_form(items, key, use_api, reading)
    if request:
        result = recommend(items, request, repo.wear_history(), scorer=scorer, today=today())
        st.session_state[key] = {"result": result, "request": request,
                                 "fingerprint": wardrobe_fingerprint(repo), "token": uuid4().hex, "engine": scorer.name}
    saved = st.session_state.get(key)
    if not saved:
        return
    if saved.get("engine", "baseline-rules-v1") != scorer.name:
        st.info("The recommendation engine changed. Generate new outfits to compare results.")
        return
    saved_weather_context = getattr(saved["request"], "weather_context", None)
    if (use_api != bool(saved_weather_context)
            or use_api and (reading is None or reading.context() != saved_weather_context)):
        st.info("The weather source or reading changed. Get valid weather and generate new recommendations before saving.")
        return
    stale = saved["fingerprint"] != wardrobe_fingerprint(repo)
    if stale:
        st.warning("Your wardrobe or wear history changed. Click Find my outfits to refresh recommendations before saving.")
        return
    result = saved["result"]
    for message in result.messages:
        st.info(message)
    if not result.outfits:
        return
    st.subheader("Your recommendations")
    request = saved["request"]
    st.caption(f"{OCCASIONS[request.occasion]} · {WEATHERS.get(request.weather, 'Weather not selected')} · {result.candidate_count} combinations considered · {request.recent_days}-day history")
    if saved_weather_context:
        st.caption(weather_caption(saved_weather_context))
    st.caption("Ranking scores include repetition and diversity penalties and may be negative. Scores are uncalibrated and do not measure the probability of looking good.")
    for rank, outfit in enumerate(result.outfits, 1):
        with st.container(border=True):
            st.subheader(f"{rank:02d} · Outfit {' + '.join(item.id for item in outfit.items)}")
            st.markdown(f"**Ranking score: {outfit.score:.1f}** · `{outfit.engine}`")
            for column, item in zip(st.columns(len(outfit.items)), outfit.items):
                with column:
                    show_item(item, compact=True)
            for reason in outfit.reasons:
                st.write("• " + reason)
            with st.expander("View score breakdown"):
                st.table([{"Component": label, "Score": round(value, 2)} for label, value in outfit.components.items()])
            token = f"{saved['token']}-{rank}"
            if st.session_state.get(f"logged-{token}"):
                st.success("Saved. You can edit feedback or the wear date in History.")
                continue
            with st.form(f"feedback-{token}"):
                a, b, c = st.columns(3)
                with a:
                    feedback = option("Your feedback", FEEDBACK)
                with b:
                    worn = st.checkbox("I wore this outfit")
                with c:
                    worn_on = st.date_input("Wear date (if worn)", value=today(), max_value=today())
                note = st.text_input("Feedback notes", max_chars=2000)
                if st.form_submit_button("Save feedback / wear record"):
                    try:
                        repo.save_log(outfit, request, feedback, note, worn_on if worn else None, token)
                        st.session_state[f"logged-{token}"] = True
                        # A wear changes ranking; invalidate results on the following rerun.
                        flash("Wear record saved. Generate new recommendations to include this wear in ranking." if worn else "Feedback saved. Feedback does not automatically retrain the model.")
                    except ValueError as error:
                        st.error(str(error))


def history_page(repo: Repository):
    st.title("Wear history & feedback")
    st.write("Only records with a wear date affect repetition penalties. Feedback is saved for future personalization.")
    logs = repo.list_logs()
    if not logs:
        st.info("No history yet. Save a wear record or feedback from the Outfits page.")
    for entry in logs:
        names = " + ".join(item.id for item in entry["items"])
        label = f"{entry['worn_on'] or 'Not worn'} · {names} · {FEEDBACK[entry['feedback']]}"
        with st.expander(label):
            st.caption(f"{entry['engine']} · original score {entry['score']:.1f} · {OCCASIONS[entry['request']['occasion']]}")
            if context := entry["request"].get("weather_context"):
                st.caption(weather_caption(context))
            st.caption("The details and photos below are snapshots from when this record was saved. Items may have since been edited or deleted.")
            for column, item in zip(st.columns(len(entry["items"])), entry["items"]):
                with column:
                    show_item(item, compact=True)
            with st.form(f"history-{entry['id']}"):
                feedback = option("Feedback", FEEDBACK, entry["feedback"])
                worn = st.checkbox("Worn", value=entry["worn_on"] is not None)
                worn_on = st.date_input("Wear date", value=entry["worn_on"] or today(), max_value=today())
                note = st.text_area("Notes", value=entry["note"], max_chars=2000)
                if st.form_submit_button("Update history"):
                    try:
                        repo.update_log(entry["id"], feedback, note, worn_on if worn else None)
                        flash("History updated.")
                    except ValueError as error:
                        st.error(str(error))
            confirmed = st.checkbox("Confirm deletion of this record", key=f"log-confirm-{entry['id']}")
            if st.button("Delete record", key=f"log-delete-{entry['id']}", disabled=not confirmed):
                repo.delete_log(entry["id"])
                flash("History record deleted.")


def about_page(scorer):
    st.title("How recommendations work")
    st.subheader("Quick start")
    st.markdown("""
1. Choose **Sample wardrobe** in the sidebar to try the app, or **Personal wardrobe** for your clothes.
2. Open **Wardrobe → Add item**, upload one photo, review its category and color, and save.
3. Open **Outfits**, select a city and occasion, and click **Find my outfits →**.
4. Save feedback or a wear date below an outfit. Review saved records in **History**.

Use **Test AI** to try recognition without saving a photo. To open the app next time, double-click **Start AI Wardrobe.command** in the project folder and keep its Terminal window open.
""")
    st.subheader("Ranking process")
    st.info(f"Current engine: {scorer.name}. Switch between the trained model and rules baseline in the sidebar.")
    st.markdown("""
1. **Filter requirements:** use clean, available items from your wardrobe. Keep the required item and exclude unwanted items. Matching weather tags can be made mandatory.
2. **Build valid outfits:** combine a top, pants or a skirt, and shoes, or a dress and shoes. Add at most one jacket according to your choice.
3. **Score the baseline:** color (25), style (25), occasion based on style (25), weather (15), and pattern (10). With neutral preference enabled, color gets 20 points and neutrals get 5. Fit and formality are not used.
4. **Reduce repetition:** deduct 20 points for an exact outfit repeat in your history window, plus up to 10 for recently worn items. You can also exclude recent outfits completely.
5. **Keep suggestions varied:** return up to 3 outfits, deducting up to 15 points for overlap with earlier suggestions. Changing only the jacket does not count as a new outfit.

These weights are design choices, not a measured standard of appearance. The vision model suggests a category; GrabCut suggests colors from the foreground. Review the suggestions before saving. Set weather tags yourself because photos cannot reliably measure warmth or water resistance.

**Two separate ML tasks:** a frozen pretrained MobileNetV3 with a head trained on real photos recognizes clothing categories. The Polyvore metadata model learns from item names and categories; its score combines up to 60 learned points and 40 rule points before repetition and diversity penalties. Fashion Product Images has no outfit compatibility labels. Image classification accuracy therefore does not measure recommendation quality. Test AI includes held-out samples and real evaluation reports for both tasks. A conversational agent is not implemented; no LLM is trained to remember your wardrobe.
""")
    st.caption("Uploaded photos are stored locally and are not sent to an AI service. This app is designed for one user on a personal computer.")


def main():
    model, model_error = available_model(MODEL_DIR)
    vision_model, vision_error = available_vision(VISION_DIR)
    with st.sidebar:
        st.markdown("## 👕 AI Wardrobe")
        st.caption("Wear what you own.")
        mode = st.radio("Wardrobe source", ["personal", "demo"], format_func=lambda value: {"personal": "Personal wardrobe", "demo": "Sample wardrobe"}[value], key="mode")
        choices = ["model", "baseline"] if model else ["baseline"]
        chosen_engine = st.selectbox("Recommendation engine", choices, format_func=lambda value: {"model": "Trained ML · experimental", "baseline": "Rules baseline"}[value], key="scorer-mode")
        st.divider()
        scorer = model if chosen_engine == "model" and model else BaselineScorer()
        st.caption(f"Current engine: {scorer.name}")
        st.caption("Image recognition: ready locally" if vision_model else vision_error)
        if model_error:
            st.caption(model_error)
        st.caption("Your data and photos are stored locally in data/.")
    page = st.radio("Navigation", ["Outfits", "Wardrobe", "Test AI", "History", "How it works"], horizontal=True, key="page")
    repo = Repository(DATA / ("demo.sqlite3" if mode == "demo" else "wardrobe.sqlite3"))
    if mode == "demo":
        repo.seed_demo(demo_items())
        st.warning("SAMPLE WARDROBE · 12 manually created items for trying the app. Changes here only affect sample data.")
    if message := st.session_state.pop("flash", None):
        st.success(message)
    if page == "Outfits":
        recommend_page(repo, mode, scorer)
    elif page == "Wardrobe":
        wardrobe_page(repo, vision_model)
    elif page == "History":
        history_page(repo)
    elif page == "Test AI":
        st.title("Test AI")
        images_tab, outfits_tab = st.tabs(["Image recognition", "Outfit evaluation"])
        with images_tab:
            vision_test_page(vision_model, VISION_DIR)
        with outfits_tab:
            model_test_page(repo, MODEL_DIR, model, show_item, show_title=False)
    else:
        about_page(scorer)


if __name__ == "__main__":
    main()
