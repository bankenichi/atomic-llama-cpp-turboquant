#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    // the layer's tensor if the vector acts after layer il, else nullptr
    // add mode: the direction d; project mode: u = d / sqrt(|d|), so that (h . u) u = |d| (h . v) v
    ggml_tensor * tensor_for(int il) const;

    // add mode, no mask: cur + d (the stock control vector)
    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    // cur holds n_streams rows per token (hyper-connection residual streams) of n_embd each, every row is steered
    // mask: F32 [n_tok] with 1 (steer) or 0 (leave) per token, nullptr = steer every token
    // add mode without a mask is the stock apply_to above
    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int il, int64_t n_streams, ggml_tensor * mask) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end,
            llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD);

    llama_cvec_mode get_mode() const { return mode; }

    // per-sequence switch (llama_set_adapter_cvec_seq): the graphs build a per-token mask once this is on
    bool per_seq() const { return seq_switch; }
    // returns true if this call turned the per-sequence mask on (the graphs must be reserved again)
    bool set_seq(llama_seq_id seq_id, bool enabled);
    bool seq_enabled(llama_seq_id seq_id) const;

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
    std::vector<bool>          nonzero; // per layer: the row has a direction (project mode skips zero rows)

    bool                 seq_switch = false;
    std::vector<uint8_t> seq_off;       // by seq id: 1 = the vector is off for that sequence
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
