"""Offline exporter and browser checks using invented inputs only."""

import json
import shutil
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from postrank.dataset import synthetic
from postrank.portable import build, style

ROOT = Path(__file__).resolve().parents[1]


class PortableTests(unittest.TestCase):
    def test_style_is_normalized_and_codepoint_based(self):
        # The cat emoji is one code point. The ellipsis expands to three periods.
        x = "　あア猫Ａ１、。！？「」… 😺\r\n。 "
        np.testing.assert_allclose(
            style(x), [18, 1, 2, 1, 1, 1, 1, 1, 1 / 18, 1 / 18, 1 / 18, 2 / 18, 1 / 18, 1]
        )
        with self.assertRaises(ValueError):
            style(" \n　")

    def test_training_scope_and_pair_selection(self):
        d = synthetic()
        x = d.X.copy()
        x[:, 781:784] = 0
        x[-3, 781] = 1  # first two were selected; do not substitute the third
        x[-3, 783] = 1
        x[-3, 794] = 1
        y = np.tile([4, 1, 2], len(x) // 3)
        y[-6] = 1  # drop observed tie
        data = replace(d, X=x, y=y)
        texts = ["桜が満開！", "開花。", "いつ咲く？"] * (len(x) // 3)
        models = build(data, texts)
        self.assertEqual(models["training"]["posts"], 96)
        self.assertEqual(models["training"]["pairs"], 96)
        self.assertEqual(models["training"]["pairedAuthors"], 32)
        self.assertEqual(models["style"]["metrics"]["n"], 14)
        self.assertEqual(models["style"]["metrics"]["accuracy"], 1)
        for i in np.flatnonzero(data.new):
            texts[i] = "花が咲く" * 50
        y[data.new] += 400
        changed = build(replace(data, y=y), texts)
        for mode in ("style", "rated"):
            for name in ("mean", "scale", "coef"):
                np.testing.assert_allclose(changed[mode][name], models[mode][name])
        self.assertEqual(changed["style"]["metrics"]["ties"], 14)
        self.assertEqual(changed["style"]["metrics"]["accuracy"], 0.5)

    def test_export_contains_no_post_rows(self):
        script = (ROOT / "web/model.js").read_text(encoding="utf-8")
        model = json.loads(script.removeprefix("globalThis.PostRankModel = ").removesuffix(";\n"))
        self.assertEqual(set(model), {"style", "rated", "training", "tolerance"})
        self.assertEqual(
            model["training"], {"posts": 368, "authors": 161, "pairedAuthors": 125, "pairs": 267}
        )
        for mode, n, correct in [("style", 14, 85), ("rated", 22, 87)]:
            entry = model[mode]
            self.assertEqual(set(entry), {"mean", "scale", "coef", "metrics"})
            for field in ["mean", "scale", "coef"]:
                self.assertEqual(len(entry[field]), n)
                self.assertTrue(np.isfinite(entry[field]).all())
            self.assertTrue(np.all(np.array(entry["scale"]) > 0))
            self.assertEqual(
                entry["metrics"],
                {"n": 141, "correct": correct, "ties": 0, "accuracy": correct / 141},
            )

    @unittest.skipUnless(shutil.which("node"), "Install Node to check JavaScript parity")
    def test_browser_parity(self):
        texts = ["　あア猫Ａ１、。！？「」… 😺\r\n。 ", "窓辺の猫が🐈\nコーヒーを見ている？"]
        ratings = [list(range(3, 11)), [2] * 8]
        code = """
            const assert = require("node:assert/strict");
            require("./web/model.js");
            require("./web/score.js");
            const {texts,ratings} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
            const compare = PostRank.compare;
            assert.equal(compare("猫", "鳥").winner, "tie");
            assert.equal(compare("猫？！", "猫?!").winner, "tie");
            assert.throws(() => compare(" ", texts[0]));
            assert.throws(() => compare(...texts, ratings[0]));
            assert.throws(() => compare(...texts, ratings[0], Array(8).fill(0)));
            const results = [compare(...texts), compare(...texts, ...ratings)];
            for (const result of results) {
                const reverse = compare(texts[1], texts[0],
                    ...(result.mode === "rated" ? [ratings[1], ratings[0]] : []));
                assert.equal(result.delta, -reverse.delta);
                assert.equal(result.scoreA, reverse.scoreB);
                assert.equal(result.winner, reverse.winner === "A" ? "B" : "A");
            }
            console.log(JSON.stringify({model: PostRankModel, results}));
        """
        process = subprocess.run(
            ["node", "-e", code],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            input=json.dumps({"texts": texts, "ratings": ratings}),
        )
        data = json.loads(process.stdout)
        for mode, result in zip(["style", "rated"], data["results"], strict=True):
            model = data["model"][mode]
            x = np.array([style(s) for s in texts])
            if mode == "rated":
                x = np.column_stack([x, ratings])
            raw = np.array([[v[t] for v in result["features"]] for t in ("a", "b")])
            np.testing.assert_allclose(x, raw, rtol=0, atol=1e-12)
            values = ((x - model["mean"]) / model["scale"]) * model["coef"]
            np.testing.assert_allclose(
                values.sum(axis=1), [result["scoreA"], result["scoreB"]], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                values[0] - values[1],
                [v["contribution"] for v in result["features"]],
                rtol=0,
                atol=1e-12,
            )
            self.assertAlmostEqual(values[0].sum() - values[1].sum(), result["delta"])
