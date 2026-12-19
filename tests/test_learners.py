"""Check the export format with small examples that need no study data."""

import hashlib
import json
import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from likecount.dataset import synthetic
from likecount.learners import fit_mlp
from likecount.models import standardize, tfidf_scores


class FeatureTests(unittest.TestCase):
    def test_tfidf_training_vocabulary_and_digest(self):
        def key(s):
            return hashlib.sha256(s.encode("utf-8")).hexdigest()[:32]

        a, b = ["猫🐈", "Ａa"], ["猫🐈", "未知"]
        target = np.log1p([3, 15])
        pred, params = tfidf_scores(a, b, target)
        self.assertEqual(set(params["terms"]), {key("猫🐈"), key("aa")})
        idf, coef = params["terms"][key("猫🐈")]
        self.assertAlmostEqual(idf, 1 + np.log(3 / 2))
        self.assertAlmostEqual(pred[0], params["intercept"] + coef)
        self.assertAlmostEqual(pred[1], params["intercept"])
        self.assertNotIn("猫", json.dumps(params, ensure_ascii=False))

    def test_standardize_only_middle_columns_using_training_rows(self):
        data = np.zeros((3, 1562))
        data[:, 768:794] = np.array([[1], [3], [4]])
        data[:, 0] = 1
        data[:, -1] = 2
        x, z, params = standardize(data, [0, 1], [2])
        div = np.sqrt(np.repeat([8, 5, 3, 2, 8], [8, 5, 3, 2, 8]))
        np.testing.assert_allclose(params["mean"], [2] * 26)
        np.testing.assert_allclose(params["divisor"], div)
        np.testing.assert_allclose(x[0, 768:794], -1 / div)
        np.testing.assert_allclose(z[0, 768:794], 2 / div)
        self.assertEqual(z[0, 0], 1)
        self.assertEqual(z[0, -1], 2)

    def test_dataset_rejects_cross_split_author_and_missing_text(self):
        d = synthetic()
        names = d.author.copy()
        names[-1] = names[0].upper()
        with self.assertRaises(ValueError):
            replace(d, author=names)
        with self.assertRaises(ValueError):
            replace(d, texts=d.texts[:-1])


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class NeuralTests(unittest.TestCase):
    def test_weights_reconstruct_each_run_and_restore_rng(self):
        import torch

        state = torch.random.get_rng_state()
        threads = torch.get_num_threads()
        x = np.tile([[-1.0], [1.0]], (12, 1))
        target = np.log1p(np.tile([1, 99], 12))
        z = np.array([[1.0], [-1.0], [1.0]])
        scores, params = fit_mlp(x, target, z, [42, 43])
        self.assertEqual(len(params["runs"]), 2)
        self.assertGreater(scores[0], scores[1])
        self.assertAlmostEqual(scores[0], scores[2])
        raw = []
        for run in params["runs"]:
            layer = np.maximum(0, z @ np.array(run["w1"]).T + run["b1"])
            raw.append(layer @ run["w2"] + run["b2"])
        restored = np.mean(raw, axis=0) * params["std"] + params["mean"]
        np.testing.assert_allclose(scores, restored, atol=1e-6)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), threads)

    def test_mlp_constant_target(self):
        scores, _ = fit_mlp([[-1], [1]], np.log1p([99, 99]), [[-2], [2]], [42])
        np.testing.assert_allclose(scores, np.log(100))
