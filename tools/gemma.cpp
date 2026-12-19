// 標準入力のUTF-8本文1件に対し、最終射影後の768個のfloatを返す。
#include <ggml-backend.h>
#include <llama.h>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 2) throw std::runtime_error("Expected a GGUF path.");
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_embd_out(model) != 768)
        throw std::runtime_error("Expected EmbeddingGemma 300M.");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 2048;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    cp.embeddings = true;
    cp.offload_kqv = cp.op_offload = false;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("Cannot initialize llama.cpp.");
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) throw std::runtime_error("Cannot allocate a batch.");

    const auto *vocab = llama_model_get_vocab(model);
    std::string text(std::istreambuf_iterator<char>(std::cin), {});
    std::vector<llama_token> tokens(cp.n_ctx);
    int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
    if (n < 1) throw std::runtime_error("Tokenization failed or exceeded 2048 tokens.");
    for (llama_pos pos = 0; pos < n; ++pos) {
        auto i = llama_batch_ext_add_token(batch, 0, tokens[pos]);
        if (i < 0 || !llama_batch_ext_set_pos(batch, i, &pos) ||
            !llama_batch_ext_set_output_embd(batch, i, true))
            throw std::runtime_error("Cannot build a token batch.");
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch) != 0)
        throw std::runtime_error("Encoding failed.");
    const float *output = llama_get_embeddings_seq(ctx, 0);
    if (!output) throw std::runtime_error("No sentence embedding.");
    std::cout.write(reinterpret_cast<const char *>(output), 768 * sizeof(float));
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return std::cout ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
