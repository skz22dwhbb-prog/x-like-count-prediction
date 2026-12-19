"""Executable examples with invented posts and vectors."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np

from likecount.encoding import (
    Observation,
    Post,
    context_columns,
    decode_scores,
    embedding_prompt,
    encode,
    judge_body,
)


class EncodingTests(unittest.TestCase):
    def setUp(self):
        # UTC Friday 15:00 is Saturday 00:00 in Japan.
        self.at = datetime.fromisoformat("2024-01-05T15:00:30+00:00")
        self.post = Post("p", "A", "黒い猫だ", self.at)
        self.text = np.array([3, 4] + [0] * 766)
        self.inputs = {"text_vector": self.text, "scores": [1, 4, 7, 9, 2, 3, 5, 10]}

    def test_all_blocks_and_boundaries(self):
        target = replace(self.post, kind="image", attachments=6)
        panel = [
            Post("q", "B", "黒い猫！", self.at - timedelta(days=1)),
            Post("r", "C", "雪だるま", self.at - timedelta(minutes=1)),
            Post("s", "a", target.text, self.at - timedelta(hours=1)),
            Post("t", "B", target.text, self.at),
            Post("u", "C", target.text, self.at - timedelta(days=1, seconds=1)),
        ]
        before = self.at - timedelta(seconds=1)
        history = [
            Observation("j", "a", before, "ordinary", 0, 10),
            Observation("k", "A", before, "ordinary", 4, 30),
            Observation("l", "A", before, "ranked", 9, 99),
            Observation("m", "A", self.at, "ranked", 999, 999),
            Observation("n", "B", before, "ranked", 999, 999),
        ]
        row = encode(
            target, **self.inputs, history=history, panel=panel, image_vector=self.text[::-1]
        )
        self.assertEqual(row.shape, (1562,))
        np.testing.assert_allclose(row[:768], self.text / 5)
        np.testing.assert_array_equal(row[768:776], self.inputs["scores"])
        angle = 10 * np.pi / 7
        np.testing.assert_allclose(row[776:781], [0, 1, np.sin(angle), np.cos(angle), 1])
        np.testing.assert_array_equal(row[781:784], [1, 0, 4])
        np.testing.assert_allclose(row[784:786], [1 / np.sqrt(2), 0.5])
        np.testing.assert_allclose(
            row[786:794],
            [1, 2, np.log(3), np.log(21), 1, 1, np.log(10), np.log(100)],
        )
        np.testing.assert_allclose(row[794:], self.text[::-1] / 5)

    def test_missing_history_vs_observed_zero(self):
        row = encode(self.post, **self.inputs)
        np.testing.assert_array_equal(row[781:], 0)
        old = Observation("past", "A", self.at - timedelta(days=1), "ordinary", 0, 0)
        actual = context_columns(self.post, history=[old])
        np.testing.assert_array_equal(actual[-8:], [1, 1, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            context_columns(self.post, history=[old, old])
        with self.assertRaises(ValueError):
            context_columns(self.post, history=[replace(old, key="p")])

    def test_future_counts_cannot_change_a_row(self):
        future = Observation("later", "A", self.at + timedelta(seconds=1), "ordinary", 1, 2)
        expected = encode(self.post, **self.inputs)
        for obs in (future, replace(future, likes=10_000, views=1_000_000)):
            np.testing.assert_array_equal(encode(self.post, **self.inputs, history=[obs]), expected)
        with self.assertRaises(ValueError):
            replace(self.post, posted_at=self.at.replace(tzinfo=None))

    def test_panel_does_not_count_repeated_posts_or_empty_text_as_matches(self):
        other = Post("q", "b", "あ", self.at - timedelta(seconds=1))
        np.testing.assert_array_equal(context_columns(self.post, panel=[other])[8:10], [0, 0])
        with self.assertRaises(ValueError):
            context_columns(self.post, panel=[other, other])

    def test_blinding_and_score_order(self):
        text = "＠dummy　青い猫\n https://example.org/path"
        self.assertEqual(judge_body(text), "□　青い猫↵ □")
        self.assertEqual(embedding_prompt(text), "title: none | text: 青い猫")
        self.assertEqual(decode_scores("1479235A"), tuple(self.inputs["scores"]))
        for bad in ("14792350", "1479235", "14792351A"):
            with self.assertRaises(ValueError):
                decode_scores(bad)

    def test_invalid_and_missing_inputs_are_not_silent_zeros(self):
        for vec in (np.zeros(768), np.full(768, np.nan), np.ones(767), np.ones((1, 768))):
            with self.assertRaises(ValueError):
                encode(self.post, text_vector=vec, scores=self.inputs["scores"])
        for scores in ([4] * 7, [10.5] * 8, [0] * 8, [3.5] * 8):
            with self.assertRaises(ValueError):
                encode(self.post, text_vector=self.text, scores=scores)
        with self.assertRaises(ValueError):
            encode(replace(self.post, kind="image", attachments=1), **self.inputs)
        with self.assertRaises(ValueError):
            encode(self.post, **self.inputs, image_vector=self.text)


if __name__ == "__main__":
    unittest.main()
