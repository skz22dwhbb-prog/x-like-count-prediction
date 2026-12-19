"""Supervised fitting on synthetic authors; no private sample needed."""

import unittest
from importlib.util import find_spec

import numpy as np

from likecount.learners import fit_pairwise, fit_scores, make_pairs


class PairTests(unittest.TestCase):
    def test_all_within_author_pairs_and_weights(self):
        y = np.array([4, 10, 3, 10, 99, 9, 20])
        groups = np.array(list("abababc"))
        winners, losers, weights = make_pairs(y, groups)
        expected = {(0, 2), (4, 0), (4, 2), (1, 5), (3, 5)}
        self.assertEqual(len(winners), len(expected))
        self.assertEqual(set(zip(winners, losers, strict=True)), expected)
        for author in ("a", "b"):
            self.assertAlmostEqual(weights[groups[winners] == author].sum(), 1.0)
        self.assertEqual(len(make_pairs([0, 0, 1], ["a", "a", "b"])[0]), 0)

    def test_invalid_input(self):
        for labels, authors in (([1, 2], ["a"]), ([np.nan], ["a"]), ([-2], ["a"])):
            with self.assertRaises(ValueError):
                make_pairs(labels, authors)
        for kind in ("pairwise", "ranknet", "other"):
            with self.assertRaises(ValueError):
                fit_scores(kind, [[1], [2]], [42, 42], ["a", "a"], [[1]])

    def test_linear_ignores_author_offsets_and_counts_scale(self):
        x = np.array([[1, -10], [-1, -10], [0, 3], [2, 3]])
        groups = ["a", "a", "b", "b"]
        test = np.array([[2, 0], [2, 10], [1, 10], [-1, 10]])
        scores = fit_scores("pairwise", x, [3, 1, 600, 700], groups, test)
        self.assertEqual(scores.shape, (4,))
        self.assertAlmostEqual(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertAlmostEqual(scores[2], -scores[3])
        model = fit_pairwise(x, [3, 1, 600, 700], groups)
        np.testing.assert_allclose(test @ model.coef_[0], scores)
        changed = fit_scores("pairwise", x, [2, 1, 0, 1], groups, test)
        np.testing.assert_allclose(scores, changed)

    def test_half_weight_for_each_orientation(self):
        # At the optimum of 0.5*w^2 + log(1+exp(-w)), w = 1/(1+exp(w)).
        (score,) = fit_scores("pairwise", [[1], [0]], [9, 1], ["a", "a"], [[1]])
        self.assertAlmostEqual(score, 1 / (1 + np.exp(score)), places=3)


@unittest.skipUnless(find_spec("torch") is not None, "PyTorch is optional")
class NeuralTests(unittest.TestCase):
    def test_learning_reproducibility_and_rng(self):
        import torch

        state = torch.random.get_rng_state()
        threads = torch.get_num_threads()
        x = np.tile([[-1.0], [1.0]], (12, 1))
        y = np.tile([1, 99], 12)
        groups = np.repeat(np.arange(12), 2)
        for kind in ("ranknet", "mlp"):
            test = [[1.0], [-1.0], [1.0]]
            first = fit_scores(kind, x, y, groups, test)
            repeated = fit_scores(kind, x, y, groups, test)
            self.assertEqual(first.shape, (3,))
            self.assertGreater(first[0], first[1])
            self.assertAlmostEqual(first[0], first[2])
            np.testing.assert_array_equal(first, repeated)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), threads)

    def test_mlp_constant_target(self):
        scores = fit_scores("mlp", [[-1], [1]], [99, 99], ["a", "b"], [[-2], [2]])
        np.testing.assert_allclose(scores, np.log(100))
