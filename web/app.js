(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const model = window.LikeCountModel;
  const { training, evaluation } = model;
  const fmt = n => n.toLocaleString("ja-JP");
  const pct = n => (100 * n).toFixed(1) + "%";
  const fix = n => n.toFixed(3).replace(/^-/, "−");
  const sample = "猫に新しいベッドを買った。\n猫は箱で寝た。";
  let count = null;

  function addRow(id, cells) {
    const tr = document.createElement("tr");
    cells.forEach((text, i) => {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = text;
      tr.append(cell);
    });
    $(id).append(tr);
  }

  function measure() {
    const v = $("actual").valueAsNumber;
    $("absolute").textContent = $("within").textContent = "—";
    $("hint").textContent = "実測値は誤差の計算にだけ使います。";
    if (count === null || !$("actual").value) return;
    if (!Number.isSafeInteger(v) || v < 0) {
      $("hint").textContent = "実測値には0以上の整数を入力してください。";
      return;
    }
    const e = LikeCount.error(count, v);
    $("absolute").textContent = fmt(e.absolute) + " 件";
    $("within").textContent = e.within ? "範囲内" : "範囲外";
    $("hint").textContent = "｜" + fmt(count) + " − " + fmt(v) + "｜＝ " +
      fmt(e.absolute) + " 件。予測が " + fmt(v / 2) + "〜" + fmt(2 * v) + " 件なら範囲内です。";
  }

  function render() {
    const text = $("post").value;
    count = null;
    $("features").replaceChildren();
    for (const key of ["prediction", "sum", "log", "feature"]) $(key).textContent = "—";
    $("inverse").textContent = $("length").textContent = "";
    $("status").textContent = "投稿本文を入力してください。";
    $("trace").hidden = true;
    if (text.normalize("NFKC").replace(/\u0085/g, "").trim()) {
      try {
        const r = LikeCount.predict(text);
        const n = r.features[0].value;
        count = r.count;
        $("prediction").textContent = fmt(count);
        $("length").textContent = "整形後 " + fmt(n) + " 文字";
        $("inverse").textContent = "exp(" + fix(r.log) + ") − 1 ≈ " + fix(r.raw);
        $("status").textContent = n > training.max_length
          ? "学習時の最長 " + training.max_length + " 文字を超えています。外挿に注意してください。"
          : "対数値を件数に戻し、最も近い整数に丸めて負の値を0にします。";
        $("feature").textContent = n + " 文字 → " + fix(r.features[0].normalized);
        $("sum").textContent = fix(r.sum);
        $("log").textContent = fix(model.intercept) + (r.sum < 0 ? " − " : " ＋ ") +
          fix(Math.abs(r.sum)) + " ≈ " + fix(r.log);
        for (const f of r.features) {
          addRow("features", [f.label, f.unit === "ratio" ? pct(f.value) : f.value,
            fix(f.normalized), fix(f.coefficient), fix(f.effect)]);
        }
        $("trace").hidden = false;
      } catch (err) {
        if (!(err instanceof RangeError)) throw err;
        $("status").textContent = "推定可能な数値の範囲を超えました。文章を短くしてください。";
      }
    }
    measure();
  }

  function setExample() {
    $("post").value = sample;
    $("actual").value = 80;
    render();
  }

  $("sample").textContent = "画像のない日本語投稿を使用。学習は" + training.authors + "人の" +
    training.posts + "件、評価は別の" + evaluation.authors + "人の" + evaluation.posts +
    "件です。いいね数は投稿後24〜168時間の観測時点の値です。";
  for (const [name, m] of [["14列のリッジ回帰", evaluation.ridge], ["学習側の中央値", evaluation.baseline]]) {
    addRow("metrics", [name, m.mae.toLocaleString("ja-JP", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " 件",
      fmt(m.median_ae) + " 件", fmt(m.within_factor2) + " 件（" + pct(m.within_factor2_rate) + "）"]);
  }
  $("actual").oninput = measure;
  $("post").oninput = () => { $("actual").value = ""; render(); };
  $("clear").onclick = () => {
    $("post").value = $("actual").value = "";
    render();
    $("post").focus();
  };
  $("example").onclick = setExample;
  setExample();
})();
