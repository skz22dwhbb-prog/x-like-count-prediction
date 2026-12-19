"""Pointwise metrics, leakage checks and the private-input-free report audit."""

import json
import re
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from likecount import counts
from likecount.dataset import load_custom, synthetic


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

    def test_published_six_only(self):
        expected = {"median", "tfidf", "gemma", "full", "elastic_net", "mlp"}
        report = published()
        self.assertEqual(set(report["models"]), expected)
        report["models"]["extra"] = report["models"]["median"]
        with self.assertRaises(ValueError):
            counts.audit(report)
        del report["models"]["extra"]
        del report["models"]["tfidf"]
        with self.assertRaises(ValueError):
            counts.audit(report)

    def test_published_parameters(self):
        path = counts.REPORT.parents[1] / "web/weights.json"
        weights = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(set(weights), set(counts.MODELS) | {"scale"})
        self.assertEqual(weights["median"], published()["training"]["median_likes"])
        for name in ("gemma", "full", "elastic_net"):
            self.assertEqual(set(weights[name]), {"coef", "intercept"})
            self.assertEqual(len(weights[name]["coef"]), 768 if name == "gemma" else 1562)
        self.assertEqual(len(weights["scale"]["mean"]), 26)
        self.assertEqual(len(weights["scale"]["divisor"]), 26)
        self.assertGreater(min(weights["scale"]["divisor"]), 0)
        self.assertEqual(set(weights["tfidf"]), {"terms", "intercept"})
        terms = weights["tfidf"]["terms"]
        self.assertEqual(len(terms), 59253)
        self.assertTrue(list(terms) == sorted(terms), "Vocabulary must be in digest order")
        self.assertTrue(all(re.fullmatch("[0-9a-f]{32}", key) for key in terms))
        self.assertTrue(all(len(pair) == 2 for pair in terms.values()))
        self.assertEqual(set(weights["mlp"]), {"mean", "std", "runs"})
        self.assertEqual(len(weights["mlp"]["runs"]), 5)
        for run in weights["mlp"]["runs"]:
            self.assertEqual(set(run), {"w1", "b1", "w2", "b2"})
            self.assertEqual(np.shape(run["w1"]), (32, 1562))
            self.assertEqual(np.shape(run["b1"]), (32,))
            self.assertEqual(np.shape(run["w2"]), (32,))
            self.assertTrue(np.isfinite(run["b2"]))

    def test_all_authors_eligible_and_custom_roundtrip(self):
        d = synthetic()
        d = replace(d, author=d.key, y=np.where(d.new, 0, d.y))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.npz"
            np.savez(path, **vars(d))
            restored = load_custom(path)
            np.testing.assert_array_equal(restored.texts, d.texts)

        # The last step converts log(2) back to exactly one like.
        with patch("likecount.models.fit_mlp", return_value=(np.full(48, np.log(2)), {})):
            result, _ = counts.evaluate(restored, "custom")
        self.assertEqual(result["evaluation"]["authors"], 48)
        self.assertEqual(result["evaluation"]["posts"], 48)
        self.assertEqual(result["models"]["mlp"]["max_prediction"], 1)
        self.assertEqual(result["models"]["mlp"]["sum_abs_error"], 48)
        self.assertEqual(set(result["models"]), set(counts.MODELS))

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional")
    def test_changing_evaluation_labels_or_rows_does_not_change_weights(self):
        d = synthetic()
        with patch("likecount.models.SEEDS", (42,)):
            before, weights = counts.predict(d)
            after, _ = counts.predict(replace(d, y=np.where(d.new, 999, d.y)))
            texts = np.where(d.new, "評価専用の文章", d.texts)
            matrix = d.X.copy()
            matrix[d.new, 0] += 0.1
            _, changed = counts.predict(replace(d, texts=texts, X=matrix))
        self.assertEqual(before, after)
        self.assertTrue(weights == changed, "Evaluation rows leaked into fitted parameters")
