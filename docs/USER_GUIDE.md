# Using AI Wardrobe on your Mac

## Open and close

1. Open the project folder in Finder.
2. Double-click **Start AI Wardrobe.command**. Terminal starts the server and your default browser opens the app.
3. If the browser does not open, visit [http://127.0.0.1:8501](http://127.0.0.1:8501) in Safari or Chrome.
4. Keep Terminal open while using the app. Press **Control+C** there when finished.

No separate app installation is needed. The GitHub page contains project files; it does not run the app. On this Mac, the Python environment and models are already installed. For a fresh clone, follow [First-time setup](../README.md#first-time-setup).

If macOS prevents opening the launcher, open Terminal, type `cd ` with a trailing space, drag the project folder from Finder into Terminal, and press Return. Run:

```bash
./.venv/bin/python -m streamlit run app.py
```

If port 8501 is busy, check whether the app is already running. Otherwise add `--server.port 8502` and open [http://127.0.0.1:8502](http://127.0.0.1:8502).

## Try a sample first

Choose **Sample wardrobe** under **Wardrobe source** in the sidebar. Open **Outfits**, select a city and occasion, and click **Find my outfits →**. The 12 fictional items use a separate database, so your personal wardrobe is unaffected.

## Add your clothes

1. Switch to **Personal wardrobe** in the sidebar.
2. Open **Wardrobe → Add item**.
3. Upload one photo, up to 8 MB, in JPEG, PNG, or WebP format. Lay the item flat or hang it against a simple background with good lighting.
4. Review the category and primary color, correct them if needed, and enter a useful name such as “White cotton T-shirt”. Suggestions are not saved automatically.
5. Choose **Clean · ready to wear**, **In laundry**, or **Unavailable**, and at least one style.
6. Optionally open **Additional details** for secondary color, pattern, suitable weather, and notes. Leave weather blank if unsure; the photo model cannot measure warmth.
7. Click **Add to wardrobe**. The app generates a permanent ID such as `A0001`.

Add at least a top, pants or a skirt, and shoes, or a dress and shoes. Jackets are optional. You can also add items without photos by entering the details manually.

Use **Collection** to browse and filter. Use **Edit / delete** to change or delete an item. Photos stay on your computer and are not sent to an AI API or used for training. History retains saved snapshots.

## Choose an outfit

1. Open **Outfits**.
2. Select **Hanoi**, **Singapore**, or **Stockholm**. Weather is fetched automatically. Use **Refresh weather** if needed. If the API fails, check **Enter weather manually** and select a condition.
3. Choose an **Occasion**, and optionally a **Preferred style** or **Required item**.
4. Choose the outfit structure and jacket preference. Other preferences are optional. Requiring matching weather tags excludes both mismatched and untagged items.
5. Click **Find my outfits →**. Review up to three combinations, their photos, and explanations.

Only clean, available items are used. If no outfit is possible, follow the explanation: you may need shoes, another required item, or fewer restrictions. Scores rank combinations and do not measure a probability of looking good.

## Save and review

Below an outfit, choose feedback, add a note, or check **I wore this outfit** and set the date. Click **Save feedback / wear record**. Open **History** to edit or delete records later. Only dated wear records affect repetition penalties. Feedback does not automatically retrain the model.

## Test the AI

Open **Test AI → Image recognition** to try a photo without saving or choose a public held-out test image. Expand **Real-image training and test results** for metrics. Recognition can be wrong, especially with people, clutter, or multiple items.

Open **Test AI → Outfit evaluation** to compare a valid outfit with the rules baseline or inspect real Polyvore metadata examples. Recognition and ranking are separate models and evaluations.

## Keep your data

Your wardrobe and uploads live under `data/`. Stop the app before copying the whole directory for backup. Personal data is excluded from GitHub. Internet is needed for weather and first-time dependency/model downloads; recognition and recommendations run locally after setup.
