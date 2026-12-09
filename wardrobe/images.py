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
        raise ValueError("Ảnh phải có dung lượng từ 1 byte đến 8 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Chỉ hỗ trợ JPEG, PNG hoặc WebP.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Ảnh tối đa 25 triệu pixel; hãy giảm kích thước trước khi tải lên.")
                image = ImageOps.exif_transpose(source)
                image.thumbnail((1600, 1600))
                rgba = image.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, "white")
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                output = BytesIO()
                canvas.save(output, format="JPEG", quality=88)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("Không đọc được ảnh hoặc ảnh quá lớn. Hãy thử JPEG/PNG/WebP khác.") from error
    return output.getvalue()


def save_image(raw: bytes, directory: Path) -> str:
    content = normalize_image(raw)
    name = sha256(content).hexdigest() + ".jpg"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.exists():
        path.write_bytes(content)
    return name
