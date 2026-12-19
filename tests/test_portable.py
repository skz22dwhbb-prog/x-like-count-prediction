"""Check the portable count regressor using invented examples."""

import json
import shutil
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from likecount.dataset import synthetic
from likecount.portable import build, style, summarize

ROOT = Path(__file__).resolve().parents[1]


class PortableTests(unittest.TestCase):
    def test_count_boundaries(self):
        summary = summarize(np.array([0, 4, 4, 4]), np.array([0, 2, 8, 9]))
        self.assertEqual(summary["within_factor2"], 3)
        self.assertEqual(summary["within_factor2_rate"], 0.75)
        self.assertEqual(summary["mae"], 2.75)
        self.assertEqual(summary["median_ae"], 3)

    def test_style(self):
        s = "　あア猫Ａ１、。！？「」… 😺\r\n。 "
        np.testing.assert_allclose(
            style(s), [18, 1, 2, 1, 1, 1, 1, 1, 1 / 18, 1 / 18, 1 / 18, 2 / 18, 1 / 18, 1]
        )
        with self.assertRaises(ValueError):
            style(" \n　")

    def test_holdout_labels_and_text_do_not_change_weights(self):
        d = synthetic()
        x = d.X.copy()
        x[:, 781:784] = 0
        x[:, 794:] = 0
        x[-1, 781] = x[-1, 783] = x[-1, 794] = 1
        texts = ["桜が満開！", "開花。", "いつ咲く？"] * 48
        d = replace(d, X=x)
        before = build(d, texts)
        self.assertEqual(before["training"]["posts"], 96)
        self.assertEqual(before["evaluation"]["posts"], 47)
        y = d.y.copy()
        y[d.new] = 821
        for i in np.flatnonzero(d.new):
            texts[i] = "水" * 81
        after = build(replace(d, y=y), texts)
        for field in ["mean", "scale", "coef", "intercept"]:
            np.testing.assert_allclose(before[field], after[field])
        self.assertNotEqual(before["evaluation"], after["evaluation"])

    def test_no_records_in_export(self):
        js = (ROOT / "web/model.js").read_text(encoding="utf-8")
        model = json.loads(js.removeprefix("globalThis.LikeCountModel = ").removesuffix(";\n"))
        self.assertEqual(
            set(model), {"training", "evaluation", "mean", "scale", "coef", "intercept"}
        )
        self.assertEqual(model["training"]["posts"], 368)
        self.assertEqual(model["evaluation"]["posts"], 572)
        self.assertEqual(model["evaluation"]["ridge"]["within_factor2"], 127)
        for field in ["mean", "scale", "coef"]:
            self.assertEqual(len(model[field]), 14)
            self.assertTrue(np.isfinite(model[field]).all())

    @unittest.skipUnless(shutil.which("node"), "Install Node for JavaScript parity checks")
    def test_javascript_parity(self):
        text = "　桜の季節、ねこが「窓」に座った！🐱\r\n…？"
        js = """
        require('./web/model.js');
        require('./web/score.js');
        const result = LikeCount.predict(require('fs').readFileSync(0,'utf8'));
        console.log(JSON.stringify([LikeCountModel, result]));
        """
        p = subprocess.run(
            ["node", "-e", js], input=text, cwd=ROOT, check=True, capture_output=True, text=True
        )
        model, result = json.loads(p.stdout)
        x = np.array(style(text))
        np.testing.assert_allclose(x, [f["value"] for f in result["features"]])
        z = (x - model["mean"]) / model["scale"]
        log = float(z @ model["coef"]) + model["intercept"]
        self.assertAlmostEqual(log, result["log"])
        self.assertEqual(result["count"], max(0, np.rint(np.expm1(log))))
