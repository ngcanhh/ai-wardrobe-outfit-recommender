"""Real Streamlit form flows against isolated DBs; no API network in tests."""
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from streamlit.testing.v1 import AppTest
from wardrobe.storage import Repository
from wardrobe.weather import WeatherError, parse_current
from tests.test_weather import payload

ROOT = Path(__file__).resolve().parents[1]


def widget(elements, label, index=0):
    return [element for element in elements if element.label == label][index]


class AppTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        environ = patch.dict(os.environ, {"WARDROBE_DATA_DIR": self.temp.name,
            "WARDROBE_MODEL_DIR": str(Path(self.temp.name) / "model"),
            "WARDROBE_VISION_DIR": str(Path(self.temp.name) / "vision")})
        environ.start()
        self.addCleanup(environ.stop)
        def current(city):
            return parse_current(payload(datetime.now(timezone.utc)), city)
        weather_patch = patch("wardrobe.weather_ui.current_weather", side_effect=current)
        self.weather_mock = weather_patch.start()
        self.addCleanup(weather_patch.stop)
        self.at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.at.checkbox(key="weather-manual").check().run()

    def assert_no_exception(self):
        self.assertEqual(list(self.at.exception), [])

    def open_demo(self):
        self.at.radio(key="mode").set_value("demo").run()

    def test_personal_crud_auto_ids_and_removed_fields(self):
        at = self.at
        at.radio(key="page").set_value("Tủ đồ").run()
        self.assertTrue(widget(at.text_input, "Mã quần áo").disabled)
        self.assertFalse([entry for entry in at.selectbox if entry.label == "Kiểu dáng"])
        self.assertFalse(at.slider)
        widget(at.text_input, "Tên món đồ").set_value("Áo của tôi")
        widget(at.selectbox, "Loại đồ").set_value("top")
        widget(at.selectbox, "Màu chính").set_value("white")
        widget(at.button, "Thêm vào tủ").click().run()
        self.assert_no_exception()
        repo = Repository(Path(self.temp.name) / "wardrobe.sqlite3")
        self.assertEqual(repo.list_items()[0].id, "A0001")
        widget(at.text_input, "Tên món đồ", 1).set_value("Áo đã sửa")
        widget(at.button, "Lưu thay đổi").click().run()
        self.assertEqual(repo.list_items()[0].name, "Áo đã sửa")
        self.assertEqual(repo.list_items()[0].id, "A0001")
        widget(at.checkbox, "Xóa A0001 khỏi tủ").check().run()
        widget(at.button, "Xóa món").click().run()
        self.assert_no_exception()
        self.assertFalse(repo.list_items())

    def test_demo_feedback_and_wear_history(self):
        at = self.at
        self.open_demo()
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        self.assertEqual(len([h for h in at.subheader if "Outfit" in h.value]), 3)
        widget(at.selectbox, "Cảm nhận của bạn").set_value(1)
        widget(at.button, "Lưu phản hồi / lần mặc").click().run()
        repo = Repository(Path(self.temp.name) / "demo.sqlite3")
        self.assertFalse(repo.wear_history())
        at.radio(key="page").set_value("Lịch sử").run()
        widget(at.checkbox, "Đã mặc").check()
        widget(at.button, "Cập nhật lịch sử").click().run()
        self.assertEqual(len(repo.wear_history()), 1)
        at.radio(key="page").set_value("Phối đồ").run()
        self.assertTrue(any("đã thay đổi" in message.value for message in at.warning))
        self.assert_no_exception()
        self.assertFalse(Repository(Path(self.temp.name) / "wardrobe.sqlite3").list_items())

    def test_conflicts_and_missing_weather_do_not_relax_constraints(self):
        at = self.at
        self.open_demo()
        widget(at.selectbox, "Món bắt buộc").set_value("A03")
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        self.assertTrue(any("Món bắt buộc A03" in message.value for message in at.info))
        self.assertFalse([h for h in at.subheader if "Outfit" in h.value])
        widget(at.selectbox, "Món bắt buộc").set_value(None)
        widget(at.checkbox, "Chỉ dùng món có nhãn khớp thời tiết").check()
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        self.assertTrue(any("Cần chọn thời tiết" in error.value for error in at.error))
        self.assertFalse(any("trang trọng" in entry.label.lower() for entry in at.checkbox))
        self.assert_no_exception()

    def test_three_city_api_selection_cache_and_snapshot(self):
        at = self.at
        self.open_demo()
        at.checkbox(key="weather-manual").uncheck().run()
        cities = at.selectbox(key="weather-city-option")
        self.assertEqual(cities.options, ["Hà Nội", "Singapore", "Stockholm"])
        self.assertEqual(self.weather_mock.call_count, 1)
        for key in ("singapore", "stockholm", "hanoi"):
            at.selectbox(key="weather-city-option").set_value(key).run()
        self.assertEqual(self.weather_mock.call_count, 3)
        self.assertEqual(widget(at.text_input, "Thời tiết từ API").value, "Nóng")
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        widget(at.selectbox, "Cảm nhận của bạn").set_value(1)
        widget(at.button, "Lưu phản hồi / lần mặc").click().run()
        context = Repository(Path(self.temp.name) / "demo.sqlite3").list_logs()[0]["request"]["weather_context"]
        self.assertEqual(context["source"], "Open-Meteo")
        self.assertIn("Hà Nội", context["location"])
        self.assert_no_exception()

    def test_api_refresh_failure_clears_stale_reading_and_manual_still_works(self):
        at = self.at
        self.open_demo()
        at.checkbox(key="weather-manual").uncheck().run()
        with patch("wardrobe.weather_ui.current_weather", side_effect=WeatherError("Mất kết nối API")):
            widget(at.button, "Cập nhật thời tiết").click().run()
        self.assertTrue(any("Mất kết nối" in error.value for error in at.warning))
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        self.assertFalse([h for h in at.subheader if "Outfit" in h.value])
        self.assertTrue(any("Chưa có thời tiết API hợp lệ" in e.value for e in at.error))
        at.checkbox(key="weather-manual").check().run()
        widget(at.selectbox, "Thời tiết nhập tay").set_value("mild")
        widget(at.button, "Tìm outfit cho tôi →").click().run()
        self.assertTrue([h for h in at.subheader if "Outfit" in h.value])
        self.assert_no_exception()

    def test_real_models_and_heldout_photo_gallery(self):
        directory = ROOT / "artifacts/vision-v1"
        if not (directory / "model.json").exists() or not (directory / "backbone.pth").exists():
            self.skipTest("Run python -m scripts.download_models first")
        with patch.dict(os.environ, {"WARDROBE_MODEL_DIR": str(ROOT / "artifacts/polyvore-metadata-v1"), "WARDROBE_VISION_DIR": str(directory)}):
            at = self.at.run()
            self.open_demo()
            at.radio(key="page").set_value("Thử model ML").run()
            self.assert_no_exception()
            self.assertTrue(any("Ảnh thật" in h.value for h in at.subheader))
            self.assertTrue(at.table)
            widget(at.multiselect, "Các món muốn kiểm tra").set_value(["A01", "Q01", "G01"])
            widget(at.button, "So sánh model với baseline").click().run()
            self.assert_no_exception()

    def test_real_photo_upload_prediction_and_auto_id_save(self):
        directory = ROOT / "artifacts/vision-v1"
        if not (directory / "model.json").exists() or not (directory / "backbone.pth").exists():
            self.skipTest("Run python -m scripts.download_models first")
        import streamlit as st
        original_uploader = st.file_uploader
        gallery = json.loads((directory / "test-gallery.json").read_text())
        raw = (directory / gallery[0]["filename"]).read_bytes()
        def upload(label, *args, **kwargs):
            return BytesIO(raw) if kwargs.get("key") == "photo-new-0" else original_uploader(label, *args, **kwargs)
        with patch.dict(os.environ, {"WARDROBE_VISION_DIR": str(directory)}), patch("streamlit.file_uploader", side_effect=upload):
            at = self.at
            at.radio(key="page").set_value("Tủ đồ").run()
            self.assert_no_exception()
            self.assertTrue(any("Loại đề xuất" in entry.value for entry in at.success))
            widget(at.text_input, "Tên món đồ").set_value("Ảnh test thật từ nguồn công khai")
            widget(at.selectbox, "Loại đồ").set_value("dress")
            widget(at.selectbox, "Màu chính").set_value("black")
            widget(at.button, "Thêm vào tủ").click().run()
            self.assert_no_exception()
        item = Repository(Path(self.temp.name) / "wardrobe.sqlite3").list_items()[0]
        self.assertEqual(item.id, "D0001")
        self.assertTrue((Path(self.temp.name) / "uploads" / item.image_name).is_file())
        self.assertEqual(item.vision["model_id"], "vision-mobilenet-v3-small-v1")
