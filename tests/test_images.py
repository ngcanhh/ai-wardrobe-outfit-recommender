from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image
from wardrobe.images import save_image


class ImageTests(TestCase):
    def test_photo_is_normalized_deduplicated_and_keeps_no_exif(self):
        image = Image.new("RGBA", (2200, 1100), (200, 40, 20, 128))
        data = BytesIO()
        image.save(data, format="PNG")
        with TemporaryDirectory() as directory:
            name = save_image(data.getvalue(), Path(directory))
            self.assertEqual(name, save_image(data.getvalue(), Path(directory)))
            self.assertEqual(len(list(Path(directory).glob("*.jpg"))), 1)
            with Image.open(Path(directory) / name) as output:
                self.assertEqual(output.size, (1600, 800))
                self.assertEqual(output.mode, "RGB")
                self.assertFalse(output.getexif())

    def test_invalid_bytes_and_oversize_are_rejected(self):
        with TemporaryDirectory() as directory:
            for data in (b"", b"not really an image", b"x" * (8 * 1024 * 1024 + 1)):
                with self.assertRaises(ValueError):
                    save_image(data, Path(directory))
            self.assertFalse(list(Path(directory).iterdir()))
