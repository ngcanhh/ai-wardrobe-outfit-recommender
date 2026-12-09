#!/bin/zsh
set -e
cd -- "${0:A:h}"

if [[ ! -x .venv/bin/python ]]; then
    print "The Python environment is missing. Follow First-time setup in README.md."
    read -r "reply?Press Return to close. "
    exit 1
fi

print "Starting AI Wardrobe. Keep this Terminal window open."
print "App: http://127.0.0.1:8501 — press Control+C here to stop."
if ! .venv/bin/python -m scripts.download_models; then
    print "Model setup failed. Check your Internet connection and try again."
    read -r "reply?Press Return to close. "
    exit 1
fi

# Open the browser only after the server is ready. Headless mode avoids
# Streamlit's first-run email prompt; the app still opens in a normal browser.
(
    .venv/bin/python - <<'PY'
import subprocess
import time
from urllib.request import urlopen

for _ in range(60):
    try:
        with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=1) as response:
            ready = response.status == 200
        if ready:
            subprocess.run(["open", "http://127.0.0.1:8501"], check=False)
            break
    except OSError:
        pass
    time.sleep(0.25)
PY
) &
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
