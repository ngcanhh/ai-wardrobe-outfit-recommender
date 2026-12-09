from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from scripts.train_metadata import contrastive_examples, official_compatibility
from wardrobe.demo import demo_items
from wardrobe.ml_features import Garment, feature_dict, from_item
from wardrobe.models import Request
from wardrobe.recommender import recommend
from wardrobe.trained import TrainedScorer

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts/polyvore-metadata-v1/model.json"


class DataPipelineTests(TestCase):
    def test_corruption_changes_exactly_one_item_of_the_same_category(self):
        outfits = [tuple(from_item(item) for item in outfit) for outfit in (
            [demo_items()[0], demo_items()[3], demo_items()[8]],
            [demo_items()[1], demo_items()[4], demo_items()[9]])]
        examples, labels = contrastive_examples(outfits, 42)
        self.assertEqual(list(labels), [1, 0, 1, 0])
        for original, changed in zip(examples[::2], examples[1::2]):
            self.assertEqual([item.category for item in original], [item.category for item in changed])
            self.assertEqual(sum(a.uid != b.uid for a, b in zip(original, changed)), 1)
            self.assertNotIn(changed, outfits)
        repeated, repeated_labels = contrastive_examples(outfits, 42)
        self.assertEqual(repeated, examples)
        self.assertEqual(list(repeated_labels), list(labels))

    def test_official_evaluation_never_removes_an_unsupported_corrupted_item(self):
        garments = tuple(from_item(item) for item in (demo_items()[0], demo_items()[3], demo_items()[8]))
        refs = {"x_1": garments[0], "x_2": garments[1], "x_3": garments[2], "x_4": None}
        splits = dict.fromkeys(refs, "test")
        examples, labels, audit = official_compatibility(["1 x_1 x_2 x_3", "0 x_1 x_2 x_3 x_4"], refs, splits)
        self.assertEqual(len(examples), 1)
        self.assertEqual(list(labels), [1])
        self.assertEqual(audit["excluded"]["unsupported_or_missing_item"], 1)
        splits["x_1"] = "train"
        with self.assertRaises(ValueError):
            official_compatibility(["1 x_1 x_2 x_3"], refs, splits)

    def test_ids_order_and_likes_are_not_model_features(self):
        items = tuple(from_item(item) for item in (demo_items()[0], demo_items()[3], demo_items()[8]))
        changed_ids = tuple(replace(item, uid="different-" + item.uid) for item in items)
        self.assertEqual(feature_dict(items), feature_dict(changed_ids))
        self.assertEqual(feature_dict(items), feature_dict(tuple(reversed(items))))

    def test_unknown_color_is_not_fabricated_as_a_neutral(self):
        from scripts.train_metadata import garment
        item = garment({"categoryid": 11, "name": "cotton shirt", "image": "http://example.org/?tid=1"})
        self.assertEqual(item.colors, ())
        self.assertIsNone(garment({"categoryid": 11, "name": "", "image": "http://example.org/?tid=2"}))


@skipUnless(ARTIFACT.is_file(), "Train the real model to run artifact integration tests")
class TrainedModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = TrainedScorer(ARTIFACT)

    def test_real_artifact_inference_and_hard_constraints(self):
        result = recommend(demo_items(), Request(required_id="A01"), scorer=self.scorer)
        self.assertTrue(result.outfits)
        for outfit in result.outfits:
            self.assertIn("A01", outfit.signature)
            self.assertEqual(outfit.engine, self.scorer.name)
            self.assertAlmostEqual(outfit.score, sum(outfit.components.values()), places=1)
            self.assertTrue(all(item.status == "clean" for item in outfit.items))
        blocked = recommend(demo_items(), Request(required_id="A03"), scorer=self.scorer)
        self.assertFalse(blocked.outfits)

    def test_new_ids_do_not_require_retraining(self):
        items = tuple(item for item in demo_items() if item.id in {"A01", "Q01", "G01"})
        renamed_ids = tuple(replace(item, id="NEW_" + item.id) for item in items)
        self.assertAlmostEqual(self.scorer.margin(items), self.scorer.margin(renamed_ids))

    def test_schema_mismatch_fails_instead_of_faking_an_ml_result(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"feature_version": "unknown", "hash_dim": 3}))
            with self.assertRaises(ValueError):
                TrainedScorer(path)

    def test_report_has_real_counts_and_no_fabricated_fitb_score(self):
        report = json.loads((ARTIFACT.parent / "report.json").read_text())
        self.assertEqual(report["metadata"]["archive_sha256"], self.scorer.metadata["archive_sha256"])
        self.assertGreater(report["metadata"]["train_examples"], 0)
        self.assertTrue(all(value == 0 for value in report["audit"]["item_overlap"].values()))
        if report["official_fitb_subset"]["retained"] == 0:
            self.assertIsNone(report["official_fitb_subset"]["model_accuracy"])
