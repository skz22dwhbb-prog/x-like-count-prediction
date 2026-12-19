const {test} = require("node:test");
const assert = require("node:assert/strict");
const scores = require("../web/score.js");

test("本文の正規化、URLとユーザー名の除去", () => {
  assert.equal(scores.clean("＠demo　猫Ａ\n https://example.com"), "猫A");
});

test("学習側と同じ偶数丸め・負値の処理", () => {
  assert.equal(scores.roundCount(2.5), 2);
  assert.equal(scores.roundCount(3.5), 4);
  assert.equal(scores.roundCount(-2), 0);
  assert.throws(() => scores.roundCount(NaN));
});

test("文字TF-IDFは既知語だけで正規化し、繰り返しを数える", async () => {
  const digest = require("node:crypto").createHash("sha256").update("猫猫").digest("hex").slice(0,32);
  const other = require("node:crypto").createHash("sha256").update("猫犬").digest("hex").slice(0,32);
  const model = {intercept: 2, terms: {[digest]: [1, 3], [other]: [2, 5]}};
  assert.equal(await scores.tfidf("犬", model), 2);
  assert.ok(Math.abs(await scores.tfidf("猫猫猫犬", model) - (2 + 8 / Math.sqrt(2))) < 1e-10);
});

test("入力の列順と、画像や履歴がないケース", () => {
  const v = [3,4,...Array(766).fill(0)];
  const config = {day: 5, time: "00:00", ratings: Array(8).fill(5)};
  const x = scores.features(v, config);
  assert.equal(x.length, 1562);
  assert.deepEqual(x.slice(0,2), [0.6,0.8]);
  assert.deepEqual(x.slice(776,778), [0,1]);
  assert.equal(x[780], 1);
  assert.ok(x.slice(781).every(n => n === 0));
  const image = scores.features(v, {...config, image: v, count: 3, ordinary: [2,9,99]});
  assert.deepEqual(image.slice(781,784), [1,0,3]);
  assert.deepEqual(image.slice(786,790), [1,2,Math.log1p(9),Math.log1p(99)]);
  assert.deepEqual(image.slice(794,796), [0.6,0.8]);
  assert.throws(() => scores.features(v, {...config, ratings: [0]}));
  assert.throws(() => scores.features(v, {...config, count: 2}));
  assert.throws(() => scores.features(v, {...config, image: v.slice(1), count: 1}));
  assert.throws(() => scores.features(v, {...config, time: "24:01"}));
  assert.throws(() => scores.features(Array(768).fill(0), config));
});

test("配布する6方式で猫の例文を推論できる", async () => {
  const {embedding, text} = require("../web/sample.json");
  const weights = require("../web/weights.json");
  const row = scores.features(embedding, {ratings: Array(8).fill(5), day: 0, time: "20:00"});
  assert.deepEqual(await scores.predict(text, row, weights), {
    median: 19, tfidf: 25, gemma: 160, full: 34, elastic_net: 31, mlp: 55
  });
  const report = require("../reports/counts.json");
  assert.deepEqual(Object.keys(report.models), ["median","tfidf","gemma","full","elastic_net","mlp"]);
  assert.equal(weights.mlp.runs.length, 5);
  assert.equal(weights.median, report.training.median_likes);
  assert.ok(Object.keys(weights.tfidf.terms).every(t => /^[0-9a-f]{32}$/.test(t)));
});

test("実験レポートの図とCSVが公開集計の6方式に対応する", () => {
  const fs = require("node:fs");
  const html = fs.readFileSync(require.resolve("../web/report.html"), "utf8");
  const report = require("../reports/counts.json");
  const keys = Object.keys(report.models);
  assert.deepEqual(Array.from(html.matchAll(/data-scat="(\w+)"/g), m => m[1]), keys);
  const encoded = html.match(/data:text\/csv;charset=utf-8;base64,([^"]+)/)[1];
  const rows = Buffer.from(encoded, "base64").toString("utf8").trim().split(/\r?\n/).slice(1);
  assert.equal(rows.length, keys.length);
  for (const [i, key] of keys.entries()) {
    const result = report.models[key];
    const values = rows[i].split(",").slice(-8).map(Number);
    assert.deepEqual(values, [
      report.evaluation.posts, result.mae, result.median_ae,
      result.within_factor2, result.within_factor2_rate, result.sum_abs_error,
      result.max_prediction, result.predicted_at_least_1000
    ]);
  }
});
