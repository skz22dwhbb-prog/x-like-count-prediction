import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from likecount.dataset import load_custom, synthetic
from likecount.metrics import compare
from likecount.models import predict, splits, transform
from likecount.study import audit, evaluate, read_report


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()

    def test_disjoint_authors(self):
        d = self.data
        for discovery in (True, False):
            for train, test in splits(d, discovery):
                self.assertFalse(set(d.author[train]) & set(d.author[test]))
                self.assertFalse(d.new[train].any())
                self.assertTrue((d.new[test] == (not discovery)).all())

    def test_invalid_split_and_identity(self):
        d = self.data
        author = d.author.copy()
        author[-1] = author[0].upper()
        key = d.key.copy()
        key[-1] = key[0]
        for changes in (
            {"author": author},
            {"key": key},
            {"X": d.X[:, :-1]},
            {"age": d.age * 0},
            {"y": d.y - 2000},
            {"X": d.X * np.nan},
        ):
            with self.assertRaises(ValueError):
                replace(d, **changes)

    def test_selection_before_scoring(self):
        d = self.data
        # Pick 50h and 43h, not 77h. Neither label changes nor row order can affect that.
        idx = np.array([2, 0, 1])
        np.testing.assert_array_equal(d.candidates(idx), [[1, 0]])
        np.testing.assert_array_equal(replace(d, y=d.y[::-1]).candidates(idx), [[1, 0]])
        ages = d.age.copy()
        ages[:3] = [47, 49, 62]
        np.testing.assert_array_equal(replace(d, age=ages).candidates(idx), [[0, 1]])

    def test_scaling_scope_and_block_size(self):
        x = self.data.X.copy()
        x[:3, 768] = [2, 4, 10]
        blocks = transform(x, [0, 1], [2])
        a, b = blocks["judge"]
        np.testing.assert_allclose(a[:, 0], np.array([-1, 1]) / np.sqrt(8))
        self.assertAlmostEqual(b[0, 0], 7 / np.sqrt(8))
        np.testing.assert_array_equal(blocks["gemma"][0], x[:2, :768])

    def test_test_labels_cannot_change_predictions(self):
        d = self.data
        y = d.y.copy()
        y[d.new] = 9999
        expected = predict(d)[1]
        actual = predict(replace(d, y=y))[1]
        for name in expected:
            np.testing.assert_array_equal(expected[name], actual[name])

    def test_no_evaluable_pair(self):
        d = self.data
        y = d.y.copy()
        y[d.new] = 1
        with self.assertRaisesRegex(ValueError, "distinct-outcome"):
            evaluate(replace(d, y=y), label="synthetic")

    def test_custom_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generated.npz"
            np.savez(path, **vars(self.data))
            data = load_custom(path)
        result = evaluate(data, label="custom")
        self.assertEqual(result["n_authors"], 16)
        self.assertEqual(result["candidate_pairs"], 16)
        result["primary"]["table"][0][1] += 1
        with self.assertRaises((AssertionError, ValueError)):
            audit(result)

    def test_mixed_sign_flip_exact(self):
        observed = [1, 1, 0.5, 0.5, -0.5]
        values = [abs(np.dot(sign, observed)) for sign in product([-1, 1], repeat=5)]
        brute = np.mean(np.array(values) >= abs(sum(observed)))
        result = compare([[0, 1, 0], [2, 1, 0], [2, 0, 0]])
        self.assertEqual(result["p_two_sided"], brute)

    def test_study_aggregate(self):
        report = read_report(Path(__file__).resolve().parents[1] / "reports/holdout.json")
        p = report["primary"]
        self.assertEqual(p["n"], 237)
        self.assertAlmostEqual(p["full"], 134 / 237)
        self.assertAlmostEqual(p["without_judge"], 127 / 237)
        self.assertEqual(p["decision"], "inconclusive")
        self.assertAlmostEqual(p["p_two_sided"], 0.317228427369006)
