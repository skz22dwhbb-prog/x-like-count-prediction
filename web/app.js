"use strict";
const $ = id => document.getElementById(id);
const axes = ["意外性", "共感性", "独創性", "情景", "言葉のセンス", "簡潔さ", "オチ", "拡散意向"];
const models = [
  ["median", "学習データの中央値", "常に同じ値"],
  ["tfidf", "文字TF-IDF ＋ リッジ回帰", "2〜4文字の並び"],
  ["gemma", "EmbeddingGemma ＋ リッジ回帰", "本文の意味"],
  ["full", "リッジ回帰", "全1,562列"],
  ["elastic_net", "Elastic Net", "全1,562列"],
  ["mlp", "MLP（PyTorch）", "全1,562列"]
];
let weights, sample;
const text = $("body");
const number = id => $(id).valueAsNumber;

function field(parent, id, label, min, max, initial, step = 1) {
  const tag = document.createElement("label");
  tag.textContent = label;
  const input = document.createElement("input");
  Object.assign(input, {type: "number", id, min, max, step, defaultValue: initial, required: true});
  tag.append(input);
  parent.append(tag);
}
axes.forEach((name, i) => field($("ratings"), "r" + i, name, 1, 10, 5));
for (const [id, name] of [["ordinary", "通常の投稿"], ["popular", "過去の人気投稿"]]) {
  const group = document.createElement("div");
  group.className = "trio";
  field(group, id + 0, name + "数", 0, id === "ordinary" ? 2 : 3, 0);
  field(group, id + 1, "いいね中央値", 0, 1e10, 0, 0.5);
  field(group, id + 2, "表示中央値", 0, 1e12, 0, 0.5);
  $("history").append(group);
}

function options() {
  const history = name => [0, 1, 2].map(i => number(name + i));
  return {
    day: $("day").selectedIndex, time: $("time").value, count: $("images").selectedIndex,
    ratings: axes.map((_, i) => number("r" + i)),
    ordinary: history("ordinary"), popular: history("popular"),
    trend: [number("similarity"), number("overlap")]
  };
}

function refresh() {
  const o = options();
  $("length").textContent = Array.from(text.value).length + "文字";
  $("imagefile").hidden = !o.count;
  if (!o.count) $("pixels").value = "";
  $("conditions").textContent = [
    o.ratings.every(n => n === 5) ? "採点は全て5点" : "採点を指定",
    o.ordinary[0] || o.popular[0] ? "履歴あり" : "履歴なし",
    o.trend.some(Boolean) ? "話題を指定" : "話題の参照なし",
    o.count ? "画像" + o.count + "枚" : "画像なし"
  ].join("、");
}

function message(s, error = false) {
  $("status").textContent = s;
  $("status").classList.toggle("error", error);
}

function draw(values = {}) {
  const max = Math.max(1, ...Object.values(values));
  $("chart").replaceChildren();
  for (const [name, method, feature] of models) {
    const value = values[name];
    const row = document.createElement("div");
    row.className = "method";
    const title = document.createElement("h3");
    title.textContent = method;
    const desc = document.createElement("small");
    desc.textContent = feature;
    const amount = document.createElement("strong");
    amount.textContent = value == null ? "—" : value.toLocaleString("ja-JP") + "件";
    const track = document.createElement("div");
    track.className = "track";
    const bar = document.createElement("div");
    bar.style.width = ((value || 0) / max * 100) + "%";
    track.append(bar);
    row.append(title, desc, amount, track);
    $("chart").append(row);
  }
}

async function readVector(file) {
  if (file.size > 100000) throw Error("特徴量ファイルは100 KB以下のJSONで指定してください。");
  let data;
  try { data = JSON.parse(await file.text()); }
  catch { throw Error("特徴量ファイルのJSON形式を確認してください。"); }
  if (!Array.isArray(data)) throw Error("特徴量には数値の配列を指定してください。");
  return Likes.unit(data);
}

async function run() {
  const cleaned = Likes.clean(text.value);
  if (!cleaned) {
    message("URLとユーザー名以外の本文を入力してください。", true);
    text.focus();
    return;
  }
  const input = options();
  const imported = $("vector").files[0];
  const example = !imported && text.value === sample.text;
  $("inputs").disabled = true;
  $("caption").textContent = example ? "猫の例文" : "入力した投稿";
  $("source").textContent = "";
  message("予測を計算中…");
  draw();
  let encoding = false;
  try {
    if (input.count && !$("pixels").files.length) throw Error("1枚目の画像ベクトルを指定してください。");
    if (input.count) input.image = await readVector($("pixels").files[0]);
    let embedding, source;
    if (imported) {
      embedding = await readVector(imported);
      source = "指定した本文ベクトル";
    } else if (example) {
      embedding = sample.embedding;
      source = "例文の保存済みベクトル（BF16）";
    } else {
      // The two methods that do not use EmbeddingGemma are available immediately.
      draw({median: weights.median, tfidf: Likes.roundCount(Math.expm1(await Likes.tfidf(text.value, weights.tfidf)))});
      encoding = true;
      embedding = await embedPost("title: none | text: " + cleaned, message);
      encoding = false;
      source = "ブラウザ版EmbeddingGemma（Q4）";
    }
    const row = Likes.features(embedding, input);
    draw(await Likes.predict(text.value, row, weights));
    $("source").textContent = source + "を使用。棒の長さは、この投稿の最大予測値を基準にしています。";
    message("");
  } catch (err) {
    message(encoding ? "本文の自動変換を完了できませんでした。通信環境や本文の長さを確認して再度お試しください。本文ベクトルの指定でも予測できます。" : err.message, true);
  } finally {
    $("inputs").disabled = false;
  }
}

function changed(event) {
  if (event.target === text) $("vector").value = "";
  refresh();
  draw();
  $("caption").textContent = "未計算";
  $("source").textContent = "";
  message("「6方式で予測する」を押すと、この投稿の予測が表示されます。");
}

function resetExample() {
  $("editor").reset();
  text.value = sample.text;
  $("settings").open = false;
  refresh();
  return run();
}

$("editor").addEventListener("input", changed);
$("editor").addEventListener("invalid", e => {
  if ($("settings").contains(e.target)) $("settings").open = true;
}, true);
$("editor").addEventListener("submit", e => {
  e.preventDefault();
  if ($("inputs").disabled) return;
  run();
  if (matchMedia("(max-width: 840px)").matches) $("title").scrollIntoView({block: "start"});
});
$("auto").onclick = e => { $("vector").value = ""; changed(e); };
$("example").onclick = resetExample;
$("clear").onclick = e => { text.value = ""; $("vector").value = ""; changed(e); text.focus(); };
$("retry").onclick = () => location.reload();
async function load(name) {
  const res = await fetch(name);
  if (!res.ok) throw Error(String(res.status));
  return res.json();
}
async function init() {
  try {
    if (!globalThis.crypto?.subtle) throw Error("HTTPS required");
    [weights, sample] = await Promise.all([load("weights.json"), load("sample.json")]);
    await resetExample();
  } catch {
    message("データを読み込めませんでした。GitHub Pagesか localhost で開き、通信を確認してください。", true);
    $("retry").hidden = false;
  }
}
init();
