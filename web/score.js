// No network, storage, text lookup or random scoring. Load model.js first.
(() => {
  "use strict";

  const model = globalThis.LikeCountModel;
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

  // Match numpy.rint followed by clipping to nonnegative integers.
  function roundLikes(n) {
    if (!Number.isFinite(n) || n > Number.MAX_SAFE_INTEGER) {
      throw new RangeError("Estimate outside numerical range");
    }
    const k = Math.floor(n);
    return Math.max(0, n - k === 0.5 && k % 2 === 0 ? k : Math.round(n));
  }

  function predict(text) {
    const values = style(text);
    const features = values.map((value, i) => {
      const normalized = (value - model.mean[i]) / model.scale[i];
      const coefficient = model.coef[i];
      return { ...columns[i], value, normalized, coefficient, effect: normalized * coefficient };
    });
    const sum = features.reduce((total, f) => total + f.effect, 0);
    const log = model.intercept + sum;
    const raw = Math.expm1(log);
    return { features, sum, log, raw, count: roundLikes(raw) };
  }

  function error(count, observed) {
    if (![count, observed].every(v => Number.isSafeInteger(v) && v >= 0)) {
      throw new RangeError("Use nonnegative integer counts");
    }
    return {
      absolute: Math.abs(count - observed),
      within: observed / 2 <= count && count <= 2 * observed,
    };
  }

  globalThis.LikeCount = Object.freeze({ predict, error, roundLikes });
})();
