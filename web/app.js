(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const model = window.PostRank;
  const drafts = [$("A"), $("B")];
  const samples = [
    ["猫と箱", "Cat", "猫にベッドを買ってあげたのに、\nずっと段ボールの中で寝てる。", "猫用ベッド、届きました。\n\n「中身はそっちで使っていいよ」\nみたいな顔で、猫が箱に入ってる。"],
    ["早起き", "Morning", "今日は朝5時に起きて散歩しました。", "朝5時に起きた！\n散歩して、朝ごはん食べて、二度寝。\n起きたら昼だった。"],
    ["会議中", "Meeting", "会議中、猫がカメラの前に来ました。", "「いま画面に映った方、発言どうぞ」\n\n猫です。"],
  ];
  const i18n = {
    ja: {
      private: "端末内で計算", how: "仕組み", title: "どっちの投稿が伸びそう？",
      subtitle: "同じアカウントで出す2案を、文章の特徴から比べます。",
      examples: "例文", clear: "新しく書く", draft: "投稿案", copy: "コピー",
      copied: "コピーしました", select: "選択済み・手動でコピー", swap: "投稿案と採点を入れ替える",
      ratings: "自分で8項目を採点する", live: "入力に合わせて比較",
      ratingNote: "各案を1〜10点で採点してください。高いほど、その特徴が強いことを表します。初期値はすべて5点です。手動採点での精度は未検証です。",
      reset: "採点をすべて5に戻す", left: "A寄り", right: "B寄り", breakdown: "差を生んだ特徴",
      feature: "特徴", formula: "各行の寄与 ＝（Aの値 − Bの値）÷ 学習時の標準偏差 × 係数。プラスはA、マイナスはBに有利です。表示値は丸めています。",
      contribution: "寄与（A − B）", close: "閉じる", learn: "何を学習した？",
      learning: "日本語の文字だけの投稿368件から、同じ作者でいいね数に差がある267組を作りました。実際にいいねが多かった案のスコアが高くなるように、線形モデルの係数を学習しています。",
      read: "結果の読み方", explain: "全角と半角などの違いを整え、両端の空白を除いた後、文字数や句読点、文字種の割合など14項目を使います。バーの長さは、今回の2案で最も寄与が大きい項目を基準にしています。全項目の寄与を足した値がスコア差です。いいね数や勝つ確率には換算できません。",
      limit: "どこまで分かる？", limitations: "同じ話題の言い換えで成果が上がるかは分かりません。画像、時刻、話題や露出の差も扱えません。任意の8項目を加えると、過去のLLM採点で学習した別の係数を使います。アプリ内でLLMは動きません。",
      data: "入力した文章の扱い", handling: "このアプリは下書きや採点を外部へ送信せず、保存もしません。例文は架空です。例文の切り替えと「新しく書く」で入力内容と採点がリセットされます。",
      scope: "日本語のテキスト投稿向け。話題や画像、投稿時刻は考慮していません。",
      style: "文章の形式・14項目", rated: "文章の形式 ＋ 手動採点・22項目", tie: "同点です",
      same: "この特徴の組み合わせでは差がつきません。", empty: "2案を入力してください",
      start: "両方に文章を入れると、ここに比較結果が表示されます。",
      gap: "スコア差（A − B）", noPercent: "いいね数や確率とは異なります。", hide: "内訳を閉じる",
      manual: "手動採点での精度は未検証です。過去のLLM採点とは条件が異なります。",
      yes: "あり", no: "なし", unit: " 文字", placeholder: "ここに日本語の投稿案を入力",
    },
    en: {
      private: "Runs locally", how: "How it works", title: "Which post might do better?",
      subtitle: "Compare two Japanese drafts for the same account.",
      examples: "Try", clear: "Start fresh", draft: "Draft", copy: "Copy", copied: "Copied", select: "Selected · copy manually",
      swap: "Swap drafts and ratings", ratings: "Add 8 manual ratings", live: "Live comparison",
      ratingNote: "Rate each draft from 1 to 10. Higher ratings indicate stronger traits. All ratings start at 5. Performance with human ratings has not been measured.",
      reset: "Reset all ratings to 5", left: "Favors A", right: "Favors B", breakdown: "What made the difference",
      feature: "Feature", contribution: "Effect (A − B)", close: "Close",
      formula: "Each contribution equals (A − B) divided by the training standard deviation, multiplied by the learned weight. Positive values favor A. Display values are rounded.",
      learn: "How it learned", learning: "From 368 Japanese text posts, we formed 267 pairs where the same author's posts had different like counts. The linear model learned to give the more liked post a higher score.",
      read: "Reading the results", explain: "After normalizing Unicode and trimming whitespace, we measure 14 features like character count, punctuation and character types. Bars are relative to the largest contribution in this comparison. Summing all contributions gives the score gap. It cannot be converted to likes or a win probability.",
      limit: "Limits", limitations: "The test does not show that rewriting a post increases likes. Images, timing, topics and exposure are outside this model. Enabling ratings loads a second set of coefficients trained with historical LLM ratings. No LLM runs in the app.",
      data: "Your drafts", handling: "The app does not send or save your text or ratings. The examples are fictional. Picking an example or starting fresh replaces both drafts and resets the ratings.",
      scope: "Japanese text only. Topic, images and timing are outside this model.",
      style: "14 style features", rated: "14 style features + 8 ratings", tie: "It's a tie", same: "These features give both drafts the same score.",
      empty: "Enter two drafts", start: "Fill in both text boxes to see the comparison.", gap: "Gap (A − B)", noPercent: "The gap has no unit or probability interpretation.",
      hide: "Hide details", manual: "Performance with manual ratings is unknown. Historical tests used LLM ratings.",
      yes: "Yes", no: "No", unit: " chars", placeholder: "Enter a Japanese draft here",
    },
  };
  let en = false;
  let t = i18n.ja;
  const node = (tag, text, className) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
  };
  const nameOf = (item) => en ? item.labelEn : item.label;
  const sampleButtons = samples.map((sample) => {
    const btn = node("button");
    btn.onclick = () => fill(sample[2], sample[3]);
    $("examples").append(btn);
    return btn;
  });
  const axes = model.axes.map(() => {
    const row = node("div");
    const inputs = ["A", "B"].map((side) => {
      const label = node("label", side, side.toLowerCase());
      const input = node("select");
      for (let n = 1; n <= 10; n++) input.add(new Option(n, n));
      input.onchange = render;
      label.append(input);
      row.append(label);
      return input;
    });
    const title = node("span");
    row.prepend(title);
    $("axes").append(row);
    return { title, inputs };
  });

  function resetRatings() {
    axes.forEach(({ inputs }) => inputs.forEach((el) => { el.value = "5"; }));
  }
  function fill(a, b) {
    $("A").value = a;
    $("B").value = b;
    $("rated").checked = false;
    $("more").setAttribute("aria-expanded", "false");
    resetRatings();
    render();
  }
  function formatNumber(n) {
    return Number(n.toFixed(3)) === 0 && n !== 0 ? n.toExponential(1) : n.toFixed(3);
  }
  function value(n, unit) {
    if (unit === "flag") return n ? t.yes : t.no;
    if (unit === "ratio") return (n * 100).toFixed(1) + "%";
    return String(n);
  }
  function explain(features) {
    const all = [...features].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    const max = Math.abs(all[0].contribution);
    $("bars").replaceChildren();
    for (const f of all.slice(0, 4)) {
      const side = f.contribution > 0 ? "a" : f.contribution < 0 ? "b" : "neutral";
      const row = node("div", undefined, "row " + side);
      const track = node("div", undefined, "track");
      const bar = node("i");
      bar.style.width = (max ? Math.abs(f.contribution) / max * 50 : 0) + "%";
      track.append(bar);
      const number = (f.contribution > 0 ? "+" : "") + formatNumber(f.contribution);
      row.append(node("span", nameOf(f)), track, node("strong", number));
      $("bars").append(row);
    }
    const open = $("more").getAttribute("aria-expanded") === "true";
    $("raw").hidden = !open;
    $("more").firstElementChild.textContent = open ? t.hide :
      en ? `Show all ${all.length} features` : `全${all.length}項目の内訳を見る`;
    if (open) {
      const body = document.querySelector("tbody");
      body.replaceChildren();
      for (const f of all) {
        const tr = node("tr");
        const number = (f.contribution > 0 ? "+" : "") + formatNumber(f.contribution);
        tr.append(node("td", nameOf(f)), node("td", value(f.a, f.unit)), node("td", value(f.b, f.unit)),
          node("td", number, f.contribution > 0 ? "a" : f.contribution < 0 ? "b" : ""));
        body.append(tr);
      }
    }
    return nameOf(all[0]);
  }

  function render() {
    const rated = $("rated").checked;
    $("scales").hidden = !rated;
    const texts = drafts.map((el) => el.value);
    const stats = model.metrics();
    const rate = (100 * stats.accuracy).toFixed(1);
    $("note").textContent = rated ? t.manual : en ?
      `Held-out text pairs · ${stats.correct} of ${stats.n} correct (${rate}%).` :
      `別の作者での検証では${stats.n}組中${stats.correct}組が正解（${rate}%）。`;
    drafts.forEach((el) => {
      $("length" + el.id).textContent = Array.from(el.value).length + t.unit;
      document.querySelector(`[data-copy="${el.id}"]`).disabled = !el.value.trim();
    });
    sampleButtons.forEach((btn, i) => {
      btn.setAttribute("aria-pressed", String(samples[i][2] === texts[0] && samples[i][3] === texts[1]));
    });
    const empty = texts.some((s) => !s.trim() || !s.normalize("NFKC").replace(/\u0085/g, "").trim());
    $("mode").textContent = rated ? t.rated : t.style;
    $("results").classList.toggle("empty", empty);
    $("analysis").hidden = $("gap").hidden = empty;
    if (empty) {
      $("raw").hidden = true;
      $("winner").textContent = t.empty;
      $("reason").textContent = t.start;
      $("results").dataset.winner = "tie";
      return;
    }
    const ratings = rated ? [0, 1].map((i) => axes.map(({inputs}) => Number(inputs[i].value))) : [];
    const { winner, delta, features } = model.compare(...texts, ...ratings);
    const top = explain(features);
    $("results").dataset.winner = winner;
    $("winner").textContent = winner === "tie" ? t.tie :
      en ? `Draft ${winner} leads` : `投稿案${winner} が優勢`;
    $("reason").textContent = winner === "tie" ? t.same :
      en ? `“${top}” contributes the most to the difference.` : `最も差がついたのは「${top}」です。`;
    $("gap").replaceChildren(node("span", t.gap), node("strong", (winner === "A" ? "+" : "") + formatNumber(winner === "tie" ? 0 : delta)), node("small", t.noPercent));
  }

  function translate() {
    document.documentElement.lang = en ? "en" : "ja";
    document.title = en ? "PostRank · Compare drafts" : "PostRank · 投稿案を比較";
    t = en ? i18n.en : i18n.ja;
    document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = t[el.dataset.t]; });
    $("lang").textContent = en ? "日本語" : "EN";
    $("lang").lang = en ? "ja" : "en";
    $("guide").setAttribute("aria-label", t.how);
    $("swap").title = t.swap;
    $("swap").setAttribute("aria-label", t.swap);
    $("dismiss").setAttribute("aria-label", t.close);
    document.querySelectorAll("[data-copy]").forEach((btn) => btn.setAttribute("aria-label", t.copy + " " + btn.dataset.copy));
    drafts.forEach((el) => { el.placeholder = t.placeholder; });
    sampleButtons.forEach((el, i) => { el.textContent = samples[i][Number(en)]; });
    axes.forEach(({ title, inputs }, i) => {
      title.textContent = nameOf(model.axes[i]);
      inputs.forEach((input, j) => input.setAttribute("aria-label", title.textContent + " " + "AB"[j]));
    });
    render();
  }
  $("lang").onclick = () => { en = !en; translate(); };
  $("guide").onclick = () => $("info").showModal();
  $("dismiss").onclick = () => $("info").close();
  $("swap").onclick = () => {
    [$("A").value, $("B").value] = [$("B").value, $("A").value];
    axes.forEach(({ inputs: [a, b] }) => { [a.value, b.value] = [b.value, a.value]; });
    render();
  };
  $("clear").onclick = () => { fill("", ""); $("A").focus(); };
  $("reset").onclick = () => { resetRatings(); render(); };
  $("rated").onchange = render;
  $("more").onclick = () => {
    $("more").setAttribute("aria-expanded", String($("more").getAttribute("aria-expanded") !== "true"));
    render();
  };
  drafts.forEach((el) => { el.oninput = render; });
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.onclick = async () => {
      const el = $(btn.dataset.copy);
      const status = btn.querySelector("span");
      try {
        await navigator.clipboard.writeText(el.value);
        status.textContent = t.copied;
      } catch {
        el.focus();
        el.select();
        status.textContent = t.select;
      }
      setTimeout(() => { status.textContent = t.copy; }, 2000);
    };
  });
  fill(samples[0][2], samples[0][3]);
  translate();
})();
