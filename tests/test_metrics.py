import unittest

import numpy as np

from likecount.metrics import compare, pair_points, top_overlap


class MetricTests(unittest.TestCase):
    def test_half_credit_and_reversal(self):
        y = np.array([8, 3, 0, 1, 5, 3])
        pred = np.array([9, 3, 8, 8, 4, 6])
        pairs = np.arange(6).reshape(-1, 2)
        for ab in (pairs, pairs[:, ::-1]):
            np.testing.assert_array_equal(pair_points(y, pred, ab), [1, 0.5, 0])

    def test_true_ties_must_be_filtered(self):
        with self.assertRaises(ValueError):
            pair_points(np.ones(2), np.ones(2), np.array([[0, 1]]))

    def test_symmetric_sign_flip(self):
        matrix = [[0, 0, 0], [0, 0, 0], [5, 0, 0]]
        result = compare(matrix)
        self.assertEqual(result["p_two_sided"], 2 / 32)
        self.assertEqual(result["ci95"], [1, 1])
        self.assertEqual(compare(np.transpose(matrix))["delta"], -1)
        self.assertEqual(compare(np.eye(3, dtype=int))["p_two_sided"], 1)

    def test_top_boundary(self):
        self.assertAlmostEqual(top_overlap(np.arange(10), np.zeros(10)), 0.1)

    def test_bad_inputs(self):
        for table in (np.zeros((3, 3)), np.eye(2), np.full((3, 3), -1), np.full((3, 3), 0.2)):
            with self.assertRaises(ValueError):
                compare(table)
