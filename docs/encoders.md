# 自分の本文・画像を実験と同じ方法で数値にする

本文をブラウザで直接試すときは、この作業を省略できます。実験と同じBF16版のEmbeddingGemmaで本文を処理したいときや、静止画の内容を予測に加えたいときに使います。

次の例はMac用です。リポジトリ直下で、Python 3.12または3.14の仮想環境を有効にして実行してください。MacにはXcode Command Line Toolsが必要です。

```sh
python -m pip install numpy==2.3.5
```

## 静止画があるとき

添付する1枚目の画像を `photo.jpg` として用意します。本文用のツールをインストールする必要はありません。

```sh
python -m tools.encode image < photo.jpg > image.json
```

ブラウザで画像ベクトルとして `image.json` を選びます。[Apple Visionを呼び出す部分](../tools/vision.swift)では、画像から特徴を取り出す処理の版を `VNGenerateImageFeaturePrintRequestRevision2` に固定しています。実験ではXに掲載された縮小画像を使ったため、サイズや圧縮が異なると同じ写真でも値が変わることがあります。

## 本文をBF16で計算するとき

MacでHomebrewとOllamaを使う例です。Ollamaを起動し、[実験に使ったEmbeddingGemmaの配布ページ](https://ollama.com/library/embeddinggemma:300m-bf16)で利用条件を確認してから、初回に次を実行します。

```sh
brew install llama.cpp
python -m pip install gguf==0.19.0
ollama pull embeddinggemma:300m-bf16
```

投稿本文をUTF-8の `post.txt` に保存します。改行を含む場合もファイル全体で1投稿です。

```sh
python -m tools.encode text < post.txt > text.json
```

ブラウザにも同じ本文を入力し、本文ベクトルとして `text.json` を選びます。本文を編集したらこのコマンドも再実行します。

- [前処理](../likecount/encoding.py)は全角・半角などをNFKCでそろえ、URLとユーザー名を取り除き、先頭に `title: none | text: ` を付けます。
- [変換処理](../tools/encode.py)は `~/.ollama/models`（設定時は `OLLAMA_MODELS`）から約622 MBのモデル本体を探します。別の場所にある場合は `text` の後に `--model /path/to/model.gguf` を指定できます。実験と同じ重みかをSHA-256で確認し、層名などを変換した一時ファイルを作ります。処理中は追加で約622 MBの空き容量が必要です。
- [数値化](../tools/gemma.cpp)はCPUの1スレッドで行い、平均プーリングと学習済みの射影を適用します。特殊トークンも含めて2,048トークンまでです。動作確認にはllama.cppのbuild 12977（`1579b0254`）を使いました。ヘッダーやライブラリの版が異なると、コンパイルに失敗したり計算結果に差が出たりすることがあります。

## 出力を確かめる

どちらのJSONも長さを1にそろえた768個の数値の配列です。本文・画像は端末内で処理します。JSONには原文や画像そのものを含めませんが、内容に由来する情報は残るので、自分の手元に保管してください。

```sh
python -c 'import json,numpy as np,sys; x=np.array(json.load(sys.stdin)); print(x.shape, np.linalg.norm(x))' < image.json
```

先頭に `(768,)`、次に1に近い値が表示されます。本文を確認する場合は `image.json` を `text.json` に置き換えてください。
