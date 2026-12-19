"""Check the frozen comparison and exercise the same pipeline on invented posts."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from likecount import ranking
from likecount.dataset import synthetic


def published():
    return json.loads(ranking.REPORT.read_text(encoding="utf-8"))


class RankingAuditTests(unittest.TestCase):
    def test_published_comparison(self):
        report = published()
        ranking.audit(report)
        self.assertEqual(report["seeds"], list(range(42, 47)))
        self.assertEqual(report["evaluation"]["both_text"], 141)
        points = {"ridge": 134, "elastic_net": 148, "pairwise": 139, "mlp": 134, "ranknet": 132}
        for name, correct in points.items():
            model = report["models"][name]
            self.assertAlmostEqual(model["accuracy"], correct / 237)
            self.assertAlmostEqual(model["difference"], (correct - points["ridge"]) / 237)
        counts = report["models"]["elastic_net"]["counts"]
        self.assertAlmostEqual(counts["rounded_accuracy"], 147 / 237)

    def test_invalid_metadata_and_metrics(self):
        for path, value in [
            (("training", "posts"), 508),
            (("evaluation", "candidates"), 254),
            (("models", "ranknet", "counts"), {}),
            (("models", "mlp", "seed_accuracy"), [0.5] * 4),
            (("models", "ranknet", "seed_accuracy", 0), 1.01),
            (("models", "ridge", "counts", "mae"), -1),
            (("models", "mlp", "counts", "median_ae"), float("nan")),
            (("models", "elastic_net", "counts", "rounded_accuracy"), -0.01),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                report = published()
                target = report
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                ranking.audit(report)

    def test_joint_table_and_paired_interval_are_checked(self):
        report = published()
        report["models"]["ranknet"]["both_text"]["scores"][0][0] += 1
        with self.assertRaises(ValueError):
            ranking.audit(report)
        report = published()
        report["models"]["pairwise"]["ci95"][0] += 0.01
        with self.assertRaises((AssertionError, ValueError)):
            ranking.audit(report)
        # A valid table with the right total must still use the same Ridge outcomes.
        report = published()
        report["models"]["pairwise"].update(
            ranking.paired_comparison([[0, 0, 0], [0, 0, 0], [0, 0, 237]])
        )
        with self.assertRaises((AssertionError, ValueError)):
            ranking.audit(report)


class RankingIntegrationTests(unittest.TestCase):
    def test_score_average_precedes_ranking_and_count_rounding(self):
        data = synthetic()
        te = np.flatnonzero(data.new)
        # One observed tie. The third post cannot replace either selected candidate.
        y = data.y.copy()
        y[te] = np.tile([3, 1, 7], 16)
        y[te[0]] = 1
        x = data.X.copy()
        x[te, 781:784] = 0
        x[te, 794:] = 0
        x[te[-3], 781:784] = [1, 0, 1]
        x[te[-3], 794] = 1
        data = replace(data, X=x, y=y)
        correct = np.tile([0.2, 0.1, 0.4], 16)
        wrong = np.tile([0.1, 0.2, 0.4], 16)
        # The mean score predicts the right order despite four incorrect seeds.
        runs = {
            "ridge": [correct],
            "elastic_net": [correct],
            "pairwise": [np.zeros(len(te))],
            "mlp": [correct] * 5,
            "ranknet": [wrong] * 4 + [np.tile([1.0, 0.0, 0.4], 16)],
        }
        info = {"posts": 96, "authors": 32, "pairs": 96, "paired_authors": 32}
        with patch.object(ranking, "train", return_value=(te, info, runs)):
            result = ranking.evaluate(data, "synthetic")
            with self.assertRaisesRegex(ValueError, "untied"):
                ranking.evaluate(replace(data, y=np.zeros_like(y)), "synthetic")
        self.assertEqual(
            result["evaluation"],
            {"posts": 48, "authors": 16, "candidates": 16, "pairs": 15, "both_text": 14},
        )
        models = result["models"]
        self.assertEqual(models["ranknet"]["seed_accuracy"], [0, 0, 0, 0, 1])
        self.assertEqual(models["ranknet"]["accuracy"], 1)
        self.assertEqual(models["pairwise"]["accuracy"], 0.5)
        self.assertNotIn("counts", models["pairwise"])
        self.assertEqual(models["ridge"]["accuracy"], 1)
        self.assertEqual(models["ridge"]["counts"]["rounded_accuracy"], 0.5)
        self.assertAlmostEqual(models["ridge"]["counts"]["mae"], y[te].mean())

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional")
    def test_changing_test_outcomes_leaves_all_fitted_scores_unchanged(self):
        data = synthetic()
        y = data.y.copy()
        y[data.new] = 9999
        with patch.object(ranking, "SEEDS", (42,)):
            te, info, runs = ranking.train(data)
            other_te, other_info, other_runs = ranking.train(replace(data, y=y))
        np.testing.assert_array_equal(te, np.flatnonzero(data.new))
        np.testing.assert_array_equal(other_te, te)
        self.assertEqual(info, other_info)
        self.assertEqual(info["posts"], 96)
        self.assertEqual(set(runs), {"ridge", "elastic_net", "pairwise", "mlp", "ranknet"})
        for name, scores in runs.items():
            with self.subTest(model=name):
                np.testing.assert_array_equal(scores, other_runs[name])
