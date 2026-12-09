from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from wardrobe.clock import today
from wardrobe.demo import demo_items
from wardrobe.models import Item, Request
from wardrobe.recommender import recommend
from wardrobe.storage import Repository
from tests.test_recommender import small_closet


class StorageTests(TestCase):
    def test_auto_ids_are_unique_and_not_reused_after_delete(self):
        attrs = dict(name="Top", category="top", primary_color="white")
        first = self.repo.add_item_auto(attrs)
        self.assertEqual(first.id, "A0002")  # legacy A01 already exists
        self.repo.delete_item(first.id)
        self.assertEqual(self.repo.add_item_auto(attrs).id, "A0003")
        self.assertEqual(self.repo.add_item_auto({**attrs, "category": "dress"}).id, "D0001")

    def test_parallel_id_allocation_is_atomic(self):
        from concurrent.futures import ThreadPoolExecutor
        attrs = dict(name="Top", category="top", primary_color="white")
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(lambda _: self.repo.add_item_auto(attrs).id, range(8)))
        self.assertEqual(len(set(ids)), 8)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Repository(Path(self.temp.name) / "wardrobe.sqlite3")
        for item in small_closet():
            self.repo.add_item(item)

    def outfit(self):
        return recommend(self.repo.list_items(), Request()).outfits[0]

    def test_crud_persists_across_connections(self):
        item = replace(self.repo.list_items()[0], name="Updated top", secondary_color="blue", weather=("hot",))
        self.repo.update_item(item)
        reopened = Repository(self.repo.path)
        self.assertIn(item, reopened.list_items())
        self.repo.delete_item(item.id)
        self.assertNotIn(item.id, [value.id for value in reopened.list_items()])

    def test_duplicate_id_and_update_missing_fail(self):
        with self.assertRaises(ValueError):
            self.repo.add_item(small_closet()[0])
        with self.assertRaises(ValueError):
            self.repo.update_item(replace(small_closet()[0], id="MISSING"))

    def test_history_snapshot_survives_edit_and_delete(self):
        outfit = self.outfit()
        log_id = self.repo.save_log(outfit, Request(), feedback=1, worn_on=today())
        self.repo.update_item(replace(outfit.items[0], name="Another name"))
        self.repo.delete_item(outfit.items[1].id)
        entry = self.repo.list_logs()[0]
        self.assertEqual(entry["id"], log_id)
        self.assertEqual(entry["items"], list(outfit.items))
        self.assertEqual(entry["feedback"], 1)
        self.assertEqual(len(self.repo.wear_history()), 1)

    def test_feedback_alone_is_not_a_wear(self):
        log_id = self.repo.save_log(self.outfit(), Request(), feedback=-1)
        self.assertFalse(self.repo.wear_history())
        self.repo.update_log(log_id, 1, "Comfortable when tried on", today())
        self.assertEqual(len(self.repo.wear_history()), 1)
        self.repo.update_log(log_id, 0, "Remove wear date", None)
        self.assertFalse(self.repo.wear_history())
        self.repo.delete_log(log_id)
        self.assertFalse(self.repo.list_logs())

    def test_duplicate_wear_same_day_is_prevented(self):
        outfit = self.outfit()
        self.repo.save_log(outfit, Request(), worn_on=today())
        with self.assertRaises(ValueError):
            self.repo.save_log(outfit, Request(), worn_on=today())
        self.assertEqual(len(self.repo.wear_history()), 1)

    def test_double_submission_token_is_idempotently_rejected(self):
        outfit = self.outfit()
        self.repo.save_log(outfit, Request(), feedback=1, token="same")
        with self.assertRaises(ValueError):
            self.repo.save_log(outfit, Request(), feedback=1, token="same")
        self.assertEqual(len(self.repo.list_logs()), 1)

    def test_stale_result_cannot_be_saved(self):
        outfit = self.outfit()
        for change in ("rename", "laundry", "delete"):
            with self.subTest(change=change):
                item = outfit.items[0]
                if change == "delete":
                    self.repo.delete_item(item.id)
                else:
                    self.repo.update_item(replace(item, **({"name": "Other"} if change == "rename" else {"status": "laundry"})))
                with self.assertRaises(ValueError):
                    self.repo.save_log(outfit, Request(), feedback=1)
                self.assertFalse(self.repo.list_logs())
                if change == "delete":
                    self.repo.add_item(item)
                else:
                    self.repo.update_item(item)

    def test_future_and_empty_log_are_rejected(self):
        with self.assertRaises(ValueError):
            self.repo.save_log(self.outfit(), Request(), worn_on=today() + timedelta(days=1))
        with self.assertRaises(ValueError):
            self.repo.save_log(self.outfit(), Request())

    def test_demo_is_separate_and_does_not_reseed_deleted_items(self):
        demo = Repository(Path(self.temp.name) / "demo.sqlite3")
        demo.seed_demo(demo_items())
        demo.delete_item("A01")
        demo.seed_demo(demo_items())
        self.assertEqual(len(demo.list_items()), 11)
        self.assertEqual(len(self.repo.list_items()), 3)

    def test_item_rejects_unsafe_path_and_bad_attributes(self):
        for args in ({"image_name": "../../example.jpg"}, {"id": "../bad"}, {"name": " "},
                     {"formality": 9}, {"styles": ()}, {"weather": ("invalid",)}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                replace(small_closet()[0], **args)
