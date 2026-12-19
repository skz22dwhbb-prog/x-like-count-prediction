"""Pointwise metrics, leakage checks and the private-input-free report audit."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from likecount import counts
from likecount.dataset import synthetic


def published():
    return json.loads(counts.REPORT.read_text(encoding="utf-8"))


class CountTests(unittest.TestCase):
    def test_closed_factor_two_interval_and_zero(self):
        result = counts.summarize([0, 0, 4, 4, 4, 4, 3], [0, 1, 2, 8, 1, 9, 1])
        self.assertEqual(result["within_factor2"], 3)
        self.assertEqual(result["within_factor2_rate"], 3 / 7)
        self.assertEqual(result["mae"], 17 / 7)
        self.assertEqual(result["median_ae"], 2)
        self.assertEqual(result["sum_abs_error_outside_center"], 15)
        for actual, predicted in [([], []), ([1], [0, 1]), ([-1], [1])]:
            with self.assertRaises(ValueError):
                counts.summarize(actual, predicted)

    def test_even_and_singleton_medians(self):
        result = counts.summarize([0, 0, 0, 0], [3, 1000, 0, 2])
        self.assertEqual(result["median_ae"], 2.5)
        self.assertEqual(result["sum_abs_error_outside_center"], 1000)
        self.assertEqual(result["predicted_at_least_1000"], 1)
        self.assertEqual(counts.summarize([3], [1])["sum_abs_error_outside_center"], 0)

    def test_integer_predictions(self):
        raw = np.array([-1, 0, np.log1p(0.6), np.log1p(12.4)])
        self.assertEqual(counts.to_counts(raw), [0, 0, 1, 12])
        with self.assertRaises(ValueError):
            counts.to_counts(np.array([np.nan]))

    def test_published_and_corrupted_aggregates(self):
        report = published()
        counts.audit(report)
        self.assertEqual(report["evaluation"]["posts"], 751)
        self.assertEqual(report["models"]["full"]["within_factor2"], 204)
        self.assertEqual(report["models"]["median"]["median_ae"], 17)
        self.assertEqual(report["models"]["mlp"]["predicted_at_least_1000"], 2)
        for k in (
            "mae",
            "sum_abs_error",
            "median_ae",
            "sum_abs_error_outside_center",
            "within_factor2_rate",
            "within_factor2",
            "predicted_at_least_1000",
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                report = published()
                report["models"]["full"][k] += 1
                counts.audit(report)

    def test_tfidf_never_fits_on_test_text(self):
        x = ["猫の話です", "犬の話です", "今日は雨です"]
        y = np.array([17, 6, 51])
        first = counts.tfidf_scores(x, ["猫の話"], y)
        expanded = counts.tfidf_scores(x, ["猫の話"] + ["犬の話"] * 20, y)
        self.assertAlmostEqual(first[0], expanded[0])

    def test_all_rows_even_if_no_author_has_two_posts(self):
        d = synthetic()
        d = replace(d, author=d.key, y=np.where(d.new, 0, d.y))

        # Isolate the aggregation path, including the order of averaging and rounding.
        def predict_mlp(kind, x, y, groups, z, seed):
            return np.full(len(z), np.log(32) if seed == 42 else 0.0)

        with patch.object(counts, "fit_scores", side_effect=predict_mlp) as learner:
            result = counts.evaluate(d, "custom")
        self.assertEqual(learner.call_count, 5)
        self.assertEqual(result["evaluation"]["authors"], 48)
        self.assertEqual(result["evaluation"]["posts"], 48)
        self.assertEqual(result["models"]["mlp"]["max_prediction"], 1)
        self.assertEqual(result["models"]["mlp"]["sum_abs_error"], 48)
        self.assertNotIn("tfidf", result["models"])

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional")
    def test_changing_test_labels_does_not_change_any_prediction(self):
        d = synthetic()
        texts = [f"架空の投稿{i}番" for i in range(len(d.y))]
        with patch.object(counts, "SEEDS", (42,)):
            _, _, before = counts.predict(d, texts)
            _, _, after = counts.predict(replace(d, y=np.where(d.new, 999, d.y)), texts)
        self.assertEqual(before, after)
