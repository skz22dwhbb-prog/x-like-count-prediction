"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
require("../web/model.js");
require("../web/score.js");
const { predict, error, roundLikes } = globalThis.LikeCount;

test("the fictional cat post traces back to its rounded count", () => {
  const result = predict("猫に新しいベッドを買った。\n猫は箱で寝た。");
  assert.equal(result.count, 9);
  assert.ok(Math.abs(result.log - 2.2865232413912784) < 1e-12);
  assert.equal(result.features.length, 14);
  const total = result.features.reduce((s, f) => s + f.effect, LikeCountModel.intercept);
  assert.ok(Math.abs(total - result.log) < 1e-12);
  assert.deepEqual(error(result.count, 80), { absolute: 71, within: false });
});
test("NFKC, line endings and astral symbols", () => {
  assert.deepEqual(predict("　猫？\r\nＡ"), predict("猫?\nA"));
  assert.equal(predict("猫🐈").features[0].value, 2);
});
test("nonnegative round-to-even count", () => {
  assert.deepEqual([-0.6, 0.5, 1.5, 2.5, 2.51].map(roundLikes), [0, 0, 2, 2, 3]);
  assert.throws(() => roundLikes(Infinity), RangeError);
});
test("observed-zero and factor-of-two boundaries", () => {
  assert.ok(error(0, 0).within);
  assert.ok(!error(1, 0).within);
  assert.ok(error(40, 80).within);
  assert.ok(error(160, 80).within);
  assert.ok(!error(161, 80).within);
});
test("reject blank text and invalid counts", () => {
  assert.throws(() => predict(" \n　"), RangeError);
  assert.throws(() => predict(null), TypeError);
  assert.throws(() => error(1, -1), RangeError);
  assert.throws(() => error(1, 1.5), RangeError);
});
