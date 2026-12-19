"""自分の投稿を標準入力から読み、本文または画像の768次元ベクトルをJSONで返す。"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from likecount.encoding import embedding_prompt

HERE = Path(__file__).resolve().parent
SOURCE = "0800cbac9c2064dde519420e75e512a83cb360de3ad5df176185dc69652fc515"
CONVERTED = "b8a5b508617c03c7cfcef5cdf83e833145cd1e5a345aa3a1d23f166f7528c642"
ARCH = "gemma-embedding"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_model(source, folder):
    """学習時と同じ重みのまま、GGUFの層名と設定をllama.cpp用に変える。"""
    digest = sha256(source)
    if digest == CONVERTED:
        return source
    if digest != SOURCE:
        raise ValueError("実験時の embeddinggemma:300m-bf16 と異なるファイルです。")
    import gguf

    path = folder / "embeddinggemma.gguf"
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(path, ARCH)
    # 双方向注意と窓の適用パターンは、変換先のアーキテクチャ側で決まる。
    skip = {
        "general.architecture",
        "gemma3.attention.causal",
        "gemma3.attention.sliding_window_pattern",
    }
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in skip:
            continue
        key = name.replace("gemma3.", ARCH + ".", 1)
        writer.add_key_value(key, field.contents(), field.types[0], sub_type=field.types[-1])
    writer.add_float32(ARCH + ".rope.freq_base_swa", 10000.0)
    for key, size in [
        ("dense_2_feat_in", 768),
        ("dense_2_feat_out", 3072),
        ("dense_3_feat_in", 3072),
        ("dense_3_feat_out", 768),
    ]:
        writer.add_uint32(ARCH + "." + key, size)
    rename = {"dense.0.weight": "dense_2.weight", "dense.1.weight": "dense_3.weight"}
    for tensor in reader.tensors:
        name = rename.get(tensor.name, tensor.name)
        writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if sha256(path) != CONVERTED:
        raise ValueError("変換結果が実験時と異なります。gguf のバージョンを確認してください。")
    return path


def text_vector(body, source, folder):
    prompt = embedding_prompt(body)
    if prompt == embedding_prompt("") or "\0" in prompt:
        raise ValueError("空の本文やNULを含む本文は使えません。")
    llama = shutil.which("llama-embedding")
    if not llama:
        raise ValueError("llama.cpp の llama-embedding が必要です。")
    prefix = Path(llama).parent.parent
    model = prepare_model(source, folder)
    runner = folder / "gemma"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-I",
            prefix / "include",
            HERE / "gemma.cpp",
            "-L",
            prefix / "lib",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-o",
            runner,
        ],
        check=True,
    )
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"
    )
    result = subprocess.run([runner, model], input=prompt.encode(), env=env, capture_output=True)
    if result.returncode:
        raise ValueError(
            result.stderr.decode(errors="replace")[-600:] or "埋め込みに失敗しました。"
        )
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="kind", required=True)
    text = modes.add_parser("text", help="UTF-8の投稿本文")
    base = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    text.add_argument(
        "--model",
        type=Path,
        default=base / "blobs" / ("sha256-" + SOURCE),
        help="Ollamaのモデル本体または変換済みGGUFのパス",
    )
    modes.add_parser("image", help="1枚目の静止画（macOS）")
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            if args.kind == "text":
                raw = text_vector(sys.stdin.buffer.read().decode("utf-8"), args.model, Path(tmp))
            else:
                raw = subprocess.check_output(["swift", HERE / "vision.swift"])
        vector = np.frombuffer(raw, dtype=np.float32)
        # 研究時の本文は行列で行ごとに、画像は1枚ずつ長さを求めた。
        length = np.linalg.norm(vector, axis=0 if args.kind == "text" else None)
        if vector.shape != (768,) or not np.isfinite(length) or length <= 0:
            raise ValueError("長さが正で有限な768次元ベクトルが必要です。")
        print(json.dumps((vector / length).tolist(), allow_nan=False))
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n手順は docs/encoders.md を参照してください。\n")


if __name__ == "__main__":
    main()
