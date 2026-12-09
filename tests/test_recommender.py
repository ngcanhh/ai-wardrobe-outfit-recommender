from dataclasses import replace
from datetime import date, timedelta
from unittest import TestCase
from unittest.mock import patch

from wardrobe.demo import demo_items
from wardrobe.models import Item, Request, Score, Wear, valid_structure
from wardrobe.recommender import core, recommend

DAY = date(2026, 11, 14)


def small_closet():
    return [Item("A01", "White top", "top", "white"), Item("Q01", "Black pants", "pants", "black"),
            Item("G01", "White shoes", "shoes", "white")]


class RecommendationTests(TestCase):
    def test_only_owned_available_items_in_three_distinct_outfits(self):
        items = demo_items()
        result = recommend(items, Request(), today=DAY)
        self.assertEqual(len(result.outfits), 3)
        self.assertEqual(len({outfit.signature for outfit in result.outfits}), 3)
        self.assertEqual(len({core(outfit) for outfit in result.outfits}), 3)
        for outfit in result.outfits:
            self.assertTrue(valid_structure(outfit.items))
            for item in outfit.items:
                self.assertIn(item, items)
                self.assertEqual(item.status, "clean")

    def test_laundry_cannot_complete_outfit(self):
        items = small_closet()
        items[0] = replace(items[0], status="laundry")
        result = recommend(items, Request(), today=DAY)
        self.assertFalse(result.outfits)
        self.assertIn("No valid outfit", result.messages[0])

    def test_dress_and_shoes_suffice_without_top_or_bottom(self):
        items = [Item("D01", "Dress", "dress", "red"), small_closet()[-1]]
        result = recommend(items, Request(), today=DAY)
        self.assertEqual(len(result.outfits), 1)
        self.assertEqual(result.outfits[0].signature, ("D01", "G01"))

    def test_missing_shoes_is_explained(self):
        result = recommend(small_closet()[:-1], Request(), today=DAY)
        self.assertFalse(result.outfits)
        self.assertIn("missing shoes", result.messages[0])

    def test_empty_wardrobe_does_not_invent_items(self):
        result = recommend([], Request(), today=DAY)
        self.assertFalse(result.outfits)
        self.assertTrue(result.messages)

    def test_anchor_present_in_every_result(self):
        for item_id in ("A01", "Q02", "V01", "D01", "G02", "K01"):
            with self.subTest(item_id=item_id):
                result = recommend(demo_items(), Request(required_id=item_id, layer_mode="optional"), today=DAY)
                self.assertTrue(result.outfits)
                self.assertTrue(all(item_id in outfit.signature for outfit in result.outfits))

    def test_conflicts_have_no_silent_relaxation(self):
        requests = [Request(required_id="MISSING"), Request(required_id="A03"), Request(required_id="G03"),
                    Request(required_id="A01", excluded_ids=("A01",)),
                    Request(required_id="D01", silhouette="separates"),
                    Request(required_id="A01", silhouette="dress"), Request(required_id="K01")]
        for request in requests:
            with self.subTest(request=request):
                result = recommend(demo_items(), request, today=DAY)
                self.assertFalse(result.outfits)
                self.assertTrue(result.messages)

    def test_excluded_items_never_appear(self):
        result = recommend(demo_items(), Request(excluded_ids=("G01", "D01")), today=DAY)
        self.assertTrue(result.outfits)
        self.assertTrue(all(not {"G01", "D01"} & set(outfit.signature) for outfit in result.outfits))

    def test_unknown_weather_allowed_soft_but_rejected_strict(self):
        self.assertTrue(recommend(small_closet(), Request(weather="rain"), today=DAY).outfits)
        strict = recommend(small_closet(), Request(weather="rain", strict_weather=True), today=DAY)
        self.assertFalse(strict.outfits)
        with self.assertRaises(ValueError):
            Request(strict_weather=True)

    def test_strict_constraints_can_rule_out_forced_item(self):
        result = recommend(demo_items(), Request(required_id="A01", occasion="office", strict_formality=True), today=DAY)
        self.assertTrue(result.outfits)  # deprecated formality filtering is ignored
        result = recommend(demo_items(), Request(required_id="A01", weather="cold", strict_weather=True), today=DAY)
        self.assertFalse(result.outfits)

    def test_styles_and_neutral_preference_are_soft(self):
        items = [replace(item, primary_color="red", styles=("casual",)) for item in small_closet()]
        result = recommend(items, Request(desired_style="smart", prefer_neutrals=True), today=DAY)
        self.assertEqual(len(result.outfits), 1)

    def test_jacket_only_variations_do_not_fill_three_slots(self):
        items = small_closet() + [Item("K01", "Jacket", "jacket", "black"), Item("K02", "Jacket 2", "jacket", "white")]
        result = recommend(items, Request(layer_mode="optional"), today=DAY)
        self.assertEqual(len(result.outfits), 1)

    def test_required_layer_is_not_dropped_when_missing(self):
        result = recommend(small_closet(), Request(layer_mode="required"), today=DAY)
        self.assertFalse(result.outfits)
        self.assertIn("missing a jacket", result.messages[0])

    def test_recent_penalty_and_hard_repeat_filter(self):
        items = small_closet()
        plain = recommend(items, Request(), today=DAY).outfits[0]
        history = [Wear(plain.signature, DAY)]
        penalized = recommend(items, Request(), history, today=DAY).outfits[0]
        self.assertAlmostEqual(plain.score - penalized.score, 30)
        blocked = recommend(items, Request(avoid_recent=True), history, today=DAY)
        self.assertFalse(blocked.outfits)
        self.assertIn("already worn", blocked.messages[0])

    def test_history_window_inclusive_and_ignores_future(self):
        items = small_closet()
        ids = tuple(item.id for item in items)
        request = Request(avoid_recent=True, recent_days=7)
        self.assertFalse(recommend(items, request, [Wear(ids, DAY - timedelta(days=6))], today=DAY).outfits)
        for when in (DAY - timedelta(days=7), DAY + timedelta(days=1)):
            self.assertTrue(recommend(items, request, [Wear(ids, when)], today=DAY).outfits)

    def test_scorer_can_be_replaced_without_changing_generation(self):
        class PreferDress:
            name = "test-scorer"

            def score(self, items, request):
                value = 99 if any(item.category == "dress" for item in items) else 1
                return Score(value, {"test": value}, ("Test scorer",))

        result = recommend(demo_items(), Request(limit=1), scorer=PreferDress(), today=DAY)
        self.assertEqual(result.outfits[0].engine, "test-scorer")
        self.assertTrue(any(item.category == "dress" for item in result.outfits[0].items))

    def test_score_components_match_displayed_score_and_are_deterministic(self):
        result = recommend(demo_items(), Request(prefer_neutrals=True), today=DAY)
        self.assertEqual(result, recommend(list(reversed(demo_items())), Request(prefer_neutrals=True), today=DAY))
        for outfit in result.outfits:
            self.assertAlmostEqual(outfit.score, sum(outfit.components.values()), places=1)

    def test_candidate_cap_is_reported(self):
        with patch("wardrobe.recommender.MAX_CANDIDATES", 2):
            result = recommend(demo_items(), Request(), today=DAY)
        self.assertEqual(result.candidate_count, 2)
        self.assertTrue(any("only the first" in message for message in result.messages))

    def test_duplicate_ids_are_rejected(self):
        result = recommend(small_closet() + [small_closet()[0]], Request(), today=DAY)
        self.assertFalse(result.outfits)
        self.assertIn("duplicate IDs", result.messages[0])
