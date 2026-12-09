"""Decode real images, remove metadata, normalize orientation, store by hash."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000


def normalize_image(raw: bytes) -> bytes:
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Photo size must be between 1 byte and 8 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Only JPEG, PNG, and WebP are supported.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Photos must be at most 25 megapixels. Resize the photo before uploading.")
                image = ImageOps.exif_transpose(source)
                image.thumbnail((1600, 1600))
                rgba = image.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, "white")
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                output = BytesIO()
                canvas.save(output, format="JPEG", quality=88)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("Could not read the photo, or the photo is too large. Try another JPEG, PNG, or WebP.") from error
    return output.getvalue()


def save_image(raw: bytes, directory: Path) -> str:
    content = normalize_image(raw)
    name = sha256(content).hexdigest() + ".jpg"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.exists():
        path.write_bytes(content)
    return name
