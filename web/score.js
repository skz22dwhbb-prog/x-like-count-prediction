// Python の likecount/encoding.py と同じ列順。通信も学習も行わない。
"use strict";
const Likes = (() => {
  function clean(text) {
    return text.normalize("NFKC").replace(/https?:\/\/\S+|@[A-Za-z0-9_]+/gu, " ").trim();
  }

  function unit(v) {
    if (!v || v.length !== 768 || !Array.from(v).every(Number.isFinite))
      throw Error("768個の数値が入ったJSON配列を指定してください。");
    const length = Math.hypot(...v);
    if (!length || !Number.isFinite(length)) throw Error("ベクトルの長さが不正です。");
    return Array.from(v, n => n / length);
  }

  function history([n, likes, views] = [0, 0, 0]) {
    if (!Number.isInteger(n) || ![n, likes, views].every(v => Number.isFinite(v) && v >= 0)
        || (n === 0 && (likes || views))) throw Error("過去の投稿数と中央値を確認してください。");
    return [Number(n > 0), n, Math.log1p(likes), Math.log1p(views)];
  }

  function features(vector, options) {
    const {day, time, ratings, image, count = 0, trend = [0, 0], ordinary, popular} = options;
    if (!Number.isInteger(day) || day < 0 || day > 6 || !/^([01]\d|2[0-3]):[0-5]\d$/.test(time))
      throw Error("投稿予定の曜日と時刻を指定してください。");
    if (ratings.length !== 8 || !ratings.every(n => Number.isInteger(n) && 1 <= n && n <= 10))
      throw Error("8項目の点数はそれぞれ1〜10の整数で指定してください。");
    if (!Number.isInteger(count) || count < 0 || count > 4 || Boolean(image) !== (count > 0))
      throw Error("静止画の枚数と、1枚目の特徴量ファイルを両方指定してください。");
    if (trend.length !== 2 || !trend.every(x => Number.isFinite(x) && x >= 0 && x <= 1))
      throw Error("話題の一致度と割合は0〜1の範囲で指定してください。");
    const [hour, minute] = time.split(":").map(Number);
    const h = (hour + minute / 60) * Math.PI / 12, w = day * 2 * Math.PI / 7;
    return [
      ...unit(vector), ...ratings,
      Math.sin(h), Math.cos(h), Math.sin(w), Math.cos(w), Number(day >= 5),
      Number(Boolean(image)), 0, count, ...trend, ...history(ordinary), ...history(popular),
      ...(image ? unit(image) : Array(768).fill(0))
    ];
  }

  // 学習時と同じ2〜4文字。語彙の照合には平文を保存せず、ダイジェストの先頭16バイトを使う。
  async function tfidf(text, model) {
    const chars = Array.from(clean(text).toLowerCase().replace(/\s{2,}/gu, " "));
    const freq = new Map();
    for (let n = 2; n <= 4; n++) {
      for (let i = 0; i <= chars.length - n; i++) {
        const part = chars.slice(i, i + n).join("");
        freq.set(part, (freq.get(part) || 0) + 1);
      }
    }
    const encoder = new TextEncoder();
    const matches = await Promise.all(Array.from(freq, async ([part, times]) => {
      const digest = await crypto.subtle.digest("SHA-256", encoder.encode(part));
      const key = Array.from(new Uint8Array(digest, 0, 16), n => n.toString(16).padStart(2, "0")).join("");
      const term = model.terms[key];
      return term ? [times * term[0], term[1]] : [0, 0];
    }));
    let sum = 0, squares = 0;
    for (const [value, coef] of matches) {
      sum += coef * value;
      squares += value * value;
    }
    return model.intercept + (squares ? sum / Math.sqrt(squares) : 0);
  }

  function dot(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
  }

  function roundCount(x) {
    if (!Number.isFinite(x) || x > Number.MAX_SAFE_INTEGER)
      throw Error("予測が計算できる範囲を超えました。入力条件を確認してください。");
    const low = Math.floor(x);
    return Math.max(0, (x - low === 0.5 && low % 2 === 0) ? low : Math.round(x));
  }

  // 5回分の出力を対数空間で平均。推論時は Dropout をかけない。
  function neural(x, model) {
    const values = model.runs.map(run => {
      const hidden = run.w1.map((w, i) => Math.max(0, dot(w, x) + run.b1[i]));
      return (dot(run.w2, hidden) + run.b2) * model.std + model.mean;
    });
    return values.reduce((a, b) => a + b) / values.length;
  }

  async function predict(text, row, weights) {
    if (row.length !== 1562 || !row.every(Number.isFinite)) throw Error("入力の列を確認してください。");
    const x = Array.from(row);
    const {scale, median, gemma, full, elastic_net, mlp} = weights;
    for (let i = 0; i < 26; i++) x[i + 768] = (x[i + 768] - scale.mean[i]) / scale.divisor[i];
    const count = z => roundCount(Math.expm1(z));
    const linear = model => count(dot(model.coef, x) + model.intercept);
    return {
      median,
      tfidf: count(await tfidf(text, weights.tfidf)),
      gemma: linear(gemma),
      full: linear(full),
      elastic_net: linear(elastic_net),
      mlp: count(neural(x, mlp))
    };
  }

  return {clean, unit, features, tfidf, roundCount, predict};
})();
if (typeof module !== "undefined") module.exports = Likes;
