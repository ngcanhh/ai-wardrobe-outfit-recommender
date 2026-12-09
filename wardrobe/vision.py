"""Local photo analysis: trained type classifier plus inspectable foreground color.

The CNN backbone is frozen. A supervised head is trained on real product photos;
neither outfit compatibility nor taste is learned from the classification labels.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from wardrobe.catalog import COLOR_HEX

VISION_VERSION = "mobilenet-v3-small-type-v1"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def prepare_image(image: Image.Image):
    import torch
    rgb = ImageOps.pad(image.convert("RGB"), (224, 224), method=Image.Resampling.BILINEAR, color="white")
    array = np.asarray(rgb, dtype=np.float32) / 255
    array = (array - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def build_backbone(checkpoint: Path):
    import torch
    from torchvision.models import mobilenet_v3_small
    torch.set_num_threads(2)
    model = mobilenet_v3_small(weights=None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.classifier = torch.nn.Identity()
    return model.eval()


def image_embedding(backbone, images: list[Image.Image]) -> np.ndarray:
    import torch
    with torch.inference_mode():
        batch = torch.stack([prepare_image(image) for image in images])
        values = backbone(batch).cpu().numpy()
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


@dataclass(frozen=True)
class VisionPrediction:
    category: str
    alternatives: tuple[tuple[str, float], ...]
    primary_color: str | None
    secondary_color: str | None
    foreground_fraction: float | None
    mask_preview: bytes | None
    warning: str | None
    model_id: str


def foreground_colors(image: Image.Image):
    """GrabCut foreground, not a semantic clothing mask; user must check preview."""
    import cv2
    rgb = np.asarray(ImageOps.contain(image.convert("RGB"), (320, 320)))
    height, width = rgb.shape[:2]
    if min(height, width) < 24:
        return None, None, None, None, "This photo is too small for foreground color extraction. Choose the color manually."
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((height, width), dtype=np.uint8)
    margin_x, margin_y = max(1, width // 25), max(1, height // 25)
    try:
        cv2.setRNGSeed(42)
        cv2.grabCut(bgr, mask, (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y),
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4, cv2.GC_INIT_WITH_RECT)
        foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        if count <= 1:
            raise ValueError("empty foreground")
        foreground = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fraction = float(foreground.mean())
        if not 0.025 <= fraction <= 0.92:
            raise ValueError("foreground area outside bounds")
        pixels = rgb[foreground]
        lab = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
        names = list(COLOR_HEX)
        palette = np.array([[int(COLOR_HEX[name][i:i + 2], 16) for i in (1, 3, 5)] for name in names], dtype=np.uint8)
        palette_lab = cv2.cvtColor(palette.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
        choices = np.argmin(((lab[:, None] - palette_lab[None, :]) ** 2).sum(axis=2), axis=1)
        counts = np.bincount(choices, minlength=len(names))
        order = np.argsort(-counts)
        primary = names[order[0]]
        secondary = names[order[1]] if counts[order[1]] / len(pixels) >= 0.18 else None
        preview = np.full_like(rgb, 245)
        preview[foreground] = rgb[foreground]
        buffer = BytesIO()
        Image.fromarray(preview).save(buffer, format="JPEG", quality=85)
        return primary, secondary, fraction, buffer.getvalue(), None
    except (cv2.error, ValueError):
        return None, None, None, None, "Could not isolate a reliable foreground region. Choose the color manually."


class VisionModel:
    def __init__(self, directory: Path):
        self.directory = directory
        payload = json.loads((directory / "model.json").read_text())
        self.fingerprint = sha256((directory / "model.json").read_bytes()).hexdigest()
        if payload.get("feature_version") != VISION_VERSION:
            raise ValueError("The vision model preprocessing version does not match.")
        checkpoint = directory / "backbone.pth"
        if sha256(checkpoint.read_bytes()).hexdigest() != payload["backbone_sha256"]:
            raise ValueError("Backbone checksum mismatch. Image recognition is unavailable.")
        self.classes = tuple(payload["classes"])
        self.weights = np.array(payload["weights"], dtype=float)
        self.intercept = np.array(payload["intercept"], dtype=float)
        if (self.weights.shape != (len(self.classes), 576) or self.intercept.shape != (len(self.classes),)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.intercept).all()
                or set(self.classes) != {"top", "pants", "skirt", "dress", "shoes", "jacket", "other"}):
            raise ValueError("Invalid vision model weights or labels.")
        self.model_id = payload["model_id"]
        self.backbone = build_backbone(checkpoint)

    def predict(self, image: Image.Image) -> VisionPrediction:
        embedding = image_embedding(self.backbone, [image])[0]
        logits = self.weights @ embedding + self.intercept
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        order = np.argsort(-scores)
        primary, secondary, fraction, preview, warning = foreground_colors(image)
        if self.classes[order[0]] == "other":
            warning = "The model predicts an unsupported item. Review the result or try another photo."
        elif scores[order[0]] < 0.55:
            warning = "The category prediction is uncertain. Review the category before saving."
        return VisionPrediction(self.classes[order[0]], tuple((self.classes[i], float(scores[i])) for i in order[:3]),
                                primary, secondary, fraction, preview, warning, self.model_id)
