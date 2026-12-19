// No network, storage, text lookup or random scoring. Load model.js first.
(() => {
  "use strict";

  const model = globalThis.PostRankModel;
  if (!model) throw new Error("Load model.js first");

  const columns = [
    ["length", "文字数", "Characters", "count"],
    ["breaks", "改行数", "Line breaks", "count"],
    ["periods", "句点の数", "Japanese periods", "count"],
    ["commas", "読点の数", "Japanese commas", "count"],
    ["question", "疑問符", "Question mark", "flag"],
    ["exclamation", "感嘆符", "Exclamation mark", "flag"],
    ["quotes", "かぎ括弧", "Japanese quotes", "flag"],
    ["ellipsis", "三点リーダー", "Ellipsis", "flag"],
    ["hiragana", "ひらがなの割合", "Hiragana share", "ratio"],
    ["katakana", "カタカナの割合", "Katakana share", "ratio"],
    ["kanji", "漢字の割合", "Kanji share", "ratio"],
    ["latinDigits", "英数字の割合", "Latin letters and digits", "ratio"],
    ["spaces", "空白の割合", "Space share", "ratio"],
    ["lastPeriod", "末尾の句点", "Ends with 。", "flag"],
    ["surprise", "意外性", "Surprise", "rating"],
    ["relatability", "共感性", "Relatability", "rating"],
    ["originality", "独創性", "Originality", "rating"],
    ["imagery", "情景", "Vivid imagery", "rating"],
    ["wording", "言葉のセンス", "Wording", "rating"],
    ["brevity", "簡潔さ", "Concision", "rating"],
    ["punchline", "オチ", "Punchline", "rating"],
    ["shareability", "拡散意向", "Desire to share", "rating"],
  ].map(([key, label, labelEn, unit]) => Object.freeze({ key, label, labelEn, unit }));

  function style(text) {
    if (typeof text !== "string") throw new TypeError("Enter a post");
    const s = text.normalize("NFKC").replace(/\r\n?/g, "\n")
      .replace(/^[ \t\n\v\f\u0085\u2028\u2029\ufeff]+|[ \t\n\v\f\u0085\u2028\u2029\ufeff]+$/g, "");
    const n = Array.from(s).length;
    if (!n) throw new RangeError("Enter a nonempty post");
    const count = (regex) => (s.match(regex) || []).length;
    return [
      n, count(/\n/g), count(/。/g), count(/、/g),
      Number(s.includes("?")), Number(s.includes("!")),
      Number(/[「」『』]/u.test(s)), Number(s.includes("...")),
      count(/[ぁ-ゖ]/gu) / n, count(/[ァ-ヺー]/gu) / n,
      count(/[\u3400-\u4dbf\u4e00-\u9fff]/gu) / n, count(/[A-Za-z0-9]/g) / n,
      count(/[ \t]/g) / n, Number(s.endsWith("。")),
    ];
  }

  function metrics(mode = "style") {
    if (!["style", "rated"].includes(mode)) throw new RangeError("Unknown mode");
    return { ...model[mode].metrics };
  }

  function validateRatings(values) {
    if (!Array.isArray(values) || values.length !== 8 ||
        !Array.from(values).every((v) => Number.isInteger(v) && v >= 1 && v <= 10)) {
      throw new RangeError("Both posts need eight integer ratings from 1 to 10");
    }
    return values;
  }

  function compare(textA, textB, scoresA = null, scoresB = null) {
    const mode = scoresA === null && scoresB === null ? "style" : "rated";
    const x = style(textA);
    const y = style(textB);
    if (mode === "rated") {
      x.push(...validateRatings(scoresA));
      y.push(...validateRatings(scoresB));
    }
    const { mean, scale, coef } = model[mode];
    const score = (row) => row.reduce((sum, value, i) =>
      sum + (value - mean[i]) / scale[i] * coef[i], 0);
    const features = x.map((a, i) => ({
      ...columns[i], a, b: y[i], contribution: (a - y[i]) / scale[i] * coef[i],
    }));
    const delta = features.reduce((sum, item) => sum + item.contribution, 0);
    const winner = Math.abs(delta) <= model.tolerance ? "tie" : delta > 0 ? "A" : "B";
    return { mode, scoreA: score(x), scoreB: score(y), delta, winner, features, metrics: metrics(mode) };
  }

  globalThis.PostRank = Object.freeze({
    compare, metrics,
    axes: Object.freeze(columns.slice(-8)),
    training: Object.freeze({ ...model.training }),
  });
})();
