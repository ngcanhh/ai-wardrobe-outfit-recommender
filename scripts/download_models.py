"""Restore the official pretrained backbone after cloning, without retraining.

Run: python -m scripts.download_models
The trained classification head remains versioned in this repository.
"""
from hashlib import sha256
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

import certifi

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "artifacts/vision-v1"
BACKBONE_URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"


def main():
    config = json.loads((DIRECTORY / "model.json").read_text())
    expected = config["backbone_sha256"]
    path = DIRECTORY / "backbone.pth"
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
        print("Backbone already present and SHA256 verified; no training needed.")
        return
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(BACKBONE_URL, context=context, timeout=90) as response:
        content = response.read(20_000_001)
    if len(content) > 20_000_000 or sha256(content).hexdigest() != expected:
        raise ValueError("Backbone size or SHA256 mismatch; refusing to install it.")
    temporary = path.with_suffix(".download")
    temporary.write_bytes(content)
    temporary.replace(path)
    print("Downloaded official MobileNetV3 backbone and verified SHA256; ready to run.")


if __name__ == "__main__":
    main()
