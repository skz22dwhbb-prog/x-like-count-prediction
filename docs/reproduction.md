# 再現できる範囲とデータ形式

## 1. 公開ファイルだけで確認する

[README](../README.md) の仮想環境を作り、リポジトリのルートから実行する。macOSでPython 3.12と3.14を確認。GitHub Actionsにも同じテストを設定した。

```sh
python -m postrank audit
python -m postrank demo
python -m postrank.figure
python -m unittest discover -s tests -v
```

- `audit` は [旧集計](../reports/discovery.json) と [追試集計](../reports/holdout.json) を読む。各比較の3×3表は、1人につき最大1組とした二択で、どちらのモデルが何点だったかを残した集約データ。両モデルの正解率、その差、ブートストラップ区間、正確な両側検定、判定を再計算する。4つの条件別の表についても検算する。
- 正解率の差は「全特徴量 − 文章採点なし」。例として追試の行列の左下は、採点ありだけが正解した22人、右上は逆の17人を表す。予測同点も0.5点で反映する。1人1組なので同じ成績の人をまとめても、作者を復元抽出したときの差の分布を再現できる。
- MAE、全体順位相関や、抽出・採点の正確さはこの表から復元できない。個々の投稿が特定されるデータは同梱していない。
- `demo` は合成データを使う。架空の32作者96件で学習し、別の16作者48件で動作を確認する。ベクトルは乱数、採点も乱数、反応数は架空の作者人気・採点の一部・ノイズから生成する。実投稿の性能を主張するためのデータではない。
- `postrank.figure` は公開した2つの集計ファイルを検算し、READMEの図を再生成する。

## 2. 別のデータを使う

[encoding.py](../postrank/encoding.py) の [猫の例](feature-design.md) を使って1行ずつ組み立て、以下の配列を1つのNPZにまとめる。例では端末内で合成データをファイル化してから読み直す。Pythonオブジェクト配列やpickleは使わない。

```sh
python -c "import numpy as np; from postrank.dataset import synthetic; np.savez('example.npz', **vars(synthetic()))"
python -m postrank custom example.npz
```

| キー | 型と形 | 約束 |
|---|---|---|
| X | float64, (n, 1562) | 1行1投稿。ベクトルは長さ1、画像なしはゼロ。採点と背景情報は標準化の前の値 |
| y | int64, (n,) | 観測したいいね数。非負整数 |
| key | Unicode, (n,) | 1投稿に1つの一意なキー |
| author | Unicode, (n,) | 一貫した仮名でよい。学習側と評価側で同じ作者の使用は禁止 |
| age | float64, (n,) | 投稿から観測までの経過時間。24〜168時間。組の選定と副次評価のみに使う |
| new | bool, (n,) | Falseが学習用、Trueが評価用。評価には実測値が異なる同一作者のペアが最低1組必要 |

比較したい全投稿を同じ行順で格納する。1作者につき最大3件、同一本文を重複させず、履歴や参照母集団の時点を守る選定は入力作成側で行う。分割と検査は [dataset.py](../postrank/dataset.py) にある。`--discovery` を付けると旧データだけで作者別5分割を実行するため、旧作者が最低5人必要。

## 3. 固定スナップショットから再学習する場合

研究時の入力を持つ環境では、次の3ファイルを含むフォルダを指定する。中身は公開しない。[固定したSHA-256](protocol.md)と照合し、行・ID・作者・正解・ペアの対応を確認した後で学習する。

- `results/features.npz` に X、y、author、post_id、new、complete、blocks、dims
- `results/pairs.csv` に選定した行番号・ID・実測同点フラグ
- `data/sample_all.jsonl` に本文を含む投稿記録と観測時刻

```sh
python -m postrank study "$SNAPSHOT" --extended --out rerun-holdout.json
python -m postrank study "$SNAPSHOT" --discovery --extended --out rerun-discovery.json
python -m postrank audit rerun-holdout.json rerun-discovery.json
```

`--out` は既存ファイルを上書きしない。両方の実験に同じ訓練処理を使う。既定ではリッジ回帰とその特徴量別比較・中央値を計算する。`--extended` で残りの4モデルを加える。各モデルの設定は [models.py](../postrank/models.py) にまとめた。実験環境はmacOS arm64、Python 3.14、依存バージョンは [requirements.txt](../requirements.txt) を参照。乱数は42、計算ライブラリのスレッド数は学習中1に制限している。環境によって浮動小数点の丸めに差が出る場合がある。

`discovery` の見かけの改善には探索時の選択の影響がある。検定の出力が improved でも、その結果から選んだ仮説の確認は `holdout` の主評価のみで行う。

## 4. 順位学習とPyTorchの追加実験

ルートから実行する。[追加実験の集計](../reports/ranking.json)の検算は通常の依存関係だけで動く。全体と文字だけの部分集団について、リッジとの対応表から正解率・差・区間を再計算する。各シードの正解率や件数誤差は範囲を検査する。これらの元の値を再計算するには固定スナップショットが必要。

```sh
python -m postrank.ranking --audit
python -m pip install -r requirements-rank.txt
python -m postrank.ranking
```

最後の行は合成データで5手法を学習する。手元で作成したデータには `python -m postrank.ranking --custom example.npz` を使用する。順位学習に使える、同じ作者で実測同点でない組が学習側にも必要。

非公開入力を持つ場合の再学習は以下の通り。新しい出力名を指定する。後者は原文から14項目を数えるため、特徴行列だけでは実行できない。

```sh
python -m postrank.ranking --study "$SNAPSHOT" --out rerun-ranking.json
python -m postrank.portable "$SNAPSHOT" --out rerun-model.js
```

## 5. アプリを配布用にまとめる

[web](../web) の5ファイルを同じフォルダに置けば、index.htmlを直接開ける。1ファイルにまとめる場合はPythonの標準ライブラリだけで実行できる。配布物には集約された係数・平均・尺度・成績と、架空の例文を含める。

```sh
python -m postrank.bundle OUT.html
node --test tests/web.test.cjs
```

2行目はNode.jsの標準テスト機能を使う。Pythonのテストスイートでも、Node.jsがあれば同一の例文を両言語で処理し、スコアと寄与の一致を検査する。PyTorchやNode.jsがない場合、該当するテストだけをスキップする。
