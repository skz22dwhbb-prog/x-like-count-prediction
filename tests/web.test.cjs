"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
require("../web/model.js");
require("../web/score.js");
const { compare, axes, metrics } = globalThis.PostRank;

const a = "白猫が寝た。";
const b = "「会議に出ます」\n椅子に座ったのは猫だった😺";
const ratingsA = [10, 2, 3, 4, 5, 6, 7, 8];
const ratingsB = [1, 9, 8, 7, 6, 5, 4, 3];

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 1e-12, `${actual} differs from ${expected}`);
}

test("NFKC, line endings and Unicode code point counts match Python", () => {
  const raw = "　あア猫Ａ１、。！？「」… 😺\r\n。 ";
  const normalized = "あア猫A1、。!?「」... 😺\n。";
  const result = compare(raw, normalized);
  const expected = [18, 1, 2, 1, 1, 1, 1, 1, 1 / 18, 1 / 18, 1 / 18, 2 / 18, 1 / 18, 1];
  for (const key of ["a", "b"]) {
    assert.deepEqual(result.features.map((f) => f[key]), expected);
  }
  assert.equal(result.winner, "tie");
});

test("different words with identical features tie in either model", () => {
  for (const ratings of [[], [ratingsA, ratingsA]]) {
    const result = compare("猫", "鳥", ...ratings);
    assert.equal(result.delta, 0);
    assert.equal(result.winner, "tie");
  }
});

test("rejects empty posts and incomplete or invalid manual ratings", () => {
  assert.throws(() => compare("", b), RangeError);
  assert.throws(() => compare(a, "　 \r\n"), RangeError);
  assert.throws(() => compare(a, null), TypeError);
  assert.throws(() => compare(a, b, ratingsA), RangeError);
  assert.throws(() => compare(a, b, null, ratingsB), RangeError);
  for (const bad of [[], Array(8), ratingsA.slice(1), [...ratingsB, 3]]) {
    assert.throws(() => compare(a, b, ratingsA, bad), RangeError);
  }
  for (const value of [0, 11, 3.5, NaN, "4", null]) {
    assert.throws(() => compare(a, b, [value, ...ratingsA.slice(1)], ratingsB), RangeError);
  }
});

// Python reference on the invented drafts above, using the shipped parameters:
// x = np.array([style(text) + ratings for text, ratings in drafts])
// scores = ((x - mean) / scale) @ coef
test("style scores match the Python reference", () => {
  const result = compare(a, b);
  assert.equal(result.mode, "style");
  assert.equal(result.features.length, 14);
  assert.deepEqual(result.metrics, metrics("style"));
  close(result.scoreA, -0.8964802003713237);
  close(result.scoreB, -0.15516594773033926);
  close(result.delta, -0.7413142526409844);
  assert.equal(result.winner, "B");
});

test("eight manual ratings use the rated model in the documented axis order", () => {
  const result = compare(a, b, ratingsA, ratingsB);
  assert.equal(result.mode, "rated");
  assert.deepEqual(result.metrics, metrics("rated"));
  const ratings = result.features.slice(14);
  const keys = ["surprise", "relatability", "originality", "imagery",
    "wording", "brevity", "punchline", "shareability"];
  assert.deepEqual(axes.map((axis) => axis.key), keys);
  assert.deepEqual(ratings.map((f) => f.key), keys);
  assert.deepEqual(ratings.map((f) => f.a), ratingsA);
  assert.deepEqual(ratings.map((f) => f.b), ratingsB);
  close(result.scoreA, 1.4039752413283717);
  close(result.scoreB, -1.6586562633834354);
  close(result.delta, 3.062631504711807);
  close(ratings[0].contribution, 2.337079905429422);
  close(ratings[5].contribution, -0.16973275796968723);
  assert.equal(result.winner, "A");
});

test("signed contributions sum to A minus B and reverse with the drafts", () => {
  for (const ratings of [[], [ratingsA, ratingsB]]) {
    const forward = compare(a, b, ...ratings);
    const reverse = compare(b, a, ...ratings.slice().reverse());
    close(forward.delta, forward.scoreA - forward.scoreB);
    close(forward.features.reduce((sum, f) => sum + f.contribution, 0), forward.delta);
    close(reverse.scoreA, forward.scoreB);
    close(reverse.scoreB, forward.scoreA);
    close(reverse.delta, -forward.delta);
    assert.equal(reverse.winner, forward.winner === "A" ? "B" : "A");
    forward.features.forEach((f, i) => {
      const swapped = reverse.features[i];
      assert.equal(swapped.key, f.key);
      assert.equal(swapped.a, f.b);
      assert.equal(swapped.b, f.a);
      close(swapped.contribution, -f.contribution);
    });
  }
});
