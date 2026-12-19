// 本文はこの端末でトークン化・推論する。外から取得するのはライブラリと固定モデル。
(() => {
  const modelId = "onnx-community/embeddinggemma-300m-ONNX";
  const revision = "5090578d9565bb06545b4552f76e6bc2c93e4a66";
  let loading;

  async function load(onProgress) {
    onProgress("本文の数値化を準備中…");
    const { AutoTokenizer, AutoModel, env } = await import(
      "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js"
    );
    env.allowLocalModels = false;
    env.backends.onnx.wasm.numThreads = 1;

    let lastPercent = -1;
    const options = {
      revision,
      progress_callback({ status, file, loaded }) {
        if (status === "progress" && file.endsWith(".onnx_data")) {
          // 配布元によっては Content-Length ヘッダーが渡らないため、固定版のサイズを使う。
          const percent = Math.floor(100 * loaded / 196725760);
          if (percent === lastPercent) return;
          lastPercent = percent;
          onProgress(percent < 100 ? `本文モデルを読み込み中… ${percent}%` : "本文モデルを起動中…");
        }
      },
    };
    // 自動検出時に重みの取得失敗が呼び出し側へ伝わらないため、ファイル名を明示する。
    const weights = "model_q4.onnx_data";
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(modelId, options),
      AutoModel.from_pretrained(modelId, {
        ...options, dtype: "q4", device: "wasm",
        use_external_data_format: false,
        session_options: { externalData: [{ path: weights, data: "onnx/" + weights }] },
      }),
    ]);
    return { tokenizer, model };
  }

  globalThis.embedPost = async function (prompt, onProgress = () => {}) {
    loading ??= load(onProgress).catch(error => {
      loading = undefined;
      throw error;
    });
    const { tokenizer, model } = await loading;
    onProgress("本文を768個の数値に変換中…");
    const input = tokenizer(prompt);
    if (input.input_ids.size > 2048) throw new Error("本文が長すぎます。短くしてください。");
    const { sentence_embedding } = await model(input);
    const vector = Array.from(sentence_embedding.data);
    const norm = Math.hypot(...vector);
    if (vector.length !== 768 || !Number.isFinite(norm) || norm === 0) {
      throw new Error("本文の数値化に失敗しました。");
    }
    return vector.map(x => x / norm);
  };
})();
