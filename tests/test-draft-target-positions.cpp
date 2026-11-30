// Pins which draft contexts own a KV indexed by the target's positions (llama_model_draft_owns_target_positions and
// llama_context_draft_owns_target_positions, src/llama-context.cpp). Only those contexts may be trimmed or sized by
// target positions (--spec-draft-window, --spec-draft-depth-max); trimming any other draft by target positions
// deletes the wrong rows (DFlash/DSpark keep a private local window, EAGLE3 its own positions, and a Gemma assistant
// reads the target's KV through ctx_other). If a new draft architecture is added, decide its row here.
//
// The draft architectures are built vocab-only from metadata (the rule reads the architecture and the context type,
// nothing else); the MTP case builds a tiny Qwen3.5 with one MTP block and creates real contexts on the CPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-ext.h" // llama_*_draft_owns_target_positions

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool got, bool want, const std::string & what) {
    printf("%-72s %s (want %s)%s\n", what.c_str(), got ? "true" : "false", want ? "true" : "false", got == want ? "" : "  FAIL");
    if (got != want) {
        g_failures++;
    }
}

static void set_tensor_data(struct ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static bool silent_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static llama_model_params cpu_model_params(bool vocab_only, bool load_mtp) {
    static ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    llama_model_params params = llama_model_default_params();
    params.devices           = devs;
    params.progress_callback = silent_progress;
    params.vocab_only        = vocab_only;
    params.load_mtp          = load_mtp;
    return params;
}

// a vocab-only model of the given architecture: the loader stops after the architecture and the vocabulary
static llama_model * vocab_only_model(const char * arch) {
    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", arch);
    gguf_set_val_str(meta, "tokenizer.ggml.model", "no_vocab");
    llama_model * model = llama_model_init_from_user(meta, set_tensor_data, nullptr, cpu_model_params(/*vocab_only=*/ true, false));
    gguf_free(meta);
    return model;
}

// tiny qwen35 with two decoder layers plus one MTP block (as in test-prism-hadamard-skip)
static llama_model * qwen35_mtp_model() {
    const uint32_t n_vocab = 128, n_embd = 256, n_ff = 384, n_head = 2, n_trunk = 2;
    const uint32_t n_embd_head = n_embd / n_head;

    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture",                    "qwen35");
    gguf_set_val_u32(meta, "qwen35.vocab_size",                       n_vocab);
    gguf_set_val_u32(meta, "qwen35.context_length",                   128);
    gguf_set_val_u32(meta, "qwen35.embedding_length",                 n_embd);
    gguf_set_val_u32(meta, "qwen35.feed_forward_length",              n_ff);
    gguf_set_val_u32(meta, "qwen35.block_count",                      n_trunk + 1);
    gguf_set_val_u32(meta, "qwen35.nextn_predict_layers",             1);
    gguf_set_val_u32(meta, "qwen35.full_attention_interval",          2);
    gguf_set_val_u32(meta, "qwen35.attention.head_count",             n_head);
    gguf_set_val_u32(meta, "qwen35.attention.head_count_kv",          n_head);
    gguf_set_val_f32(meta, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    const uint32_t sections[4] = { n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4 };
    gguf_set_arr_data(meta, "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);
    gguf_set_val_u32(meta, "qwen35.ssm.conv_kernel",                  4);
    gguf_set_val_u32(meta, "qwen35.ssm.inner_size",                   256);
    gguf_set_val_u32(meta, "qwen35.ssm.state_size",                   128);
    gguf_set_val_u32(meta, "qwen35.ssm.time_step_rank",               n_head);
    gguf_set_val_u32(meta, "qwen35.ssm.group_count",                  2);
    gguf_set_val_str(meta, "tokenizer.ggml.model",                    "no_vocab");

    llama_model * model = llama_model_init_from_user(meta, set_tensor_data, nullptr, cpu_model_params(false, /*load_mtp=*/ true));
    gguf_free(meta);
    return model;
}

int main() {
    llama_backend_init();

    check(llama_model_draft_owns_target_positions(nullptr, LLAMA_CONTEXT_TYPE_MTP), false, "no model");
    check(llama_context_draft_owns_target_positions(nullptr), false, "no context");

    // drafts with private position domains or a borrowed KV: never, whatever the context type
    // ("gemma4_assistant" is the raw architecture name of the legacy assistant files; the loader maps it to the same
    // architecture)
    for (const char * arch : { "eagle3", "dflash", "dspark", "gemma4-assistant", "gemma4_assistant" }) {
        llama_model * model = vocab_only_model(arch);
        if (model == nullptr) {
            printf("could not build a vocab-only %s model  FAIL\n", arch);
            g_failures++;
            continue;
        }
        check(llama_model_draft_owns_target_positions(model, LLAMA_CONTEXT_TYPE_MTP),     false, std::string(arch) + ", MTP context");
        check(llama_model_draft_owns_target_positions(model, LLAMA_CONTEXT_TYPE_DEFAULT), false, std::string(arch) + ", default context");
        llama_model_free(model);
    }

    // an MTP head on the target's own architecture (Qwen NextN): only an MTP context
    llama_model * model = qwen35_mtp_model();
    if (model == nullptr) {
        printf("could not build the qwen35 MTP model  FAIL\n");
        llama_backend_free();
        return 1;
    }
    check(llama_model_draft_owns_target_positions(model, LLAMA_CONTEXT_TYPE_MTP),     true,  "qwen35 + MTP block, MTP context (model form)");
    check(llama_model_draft_owns_target_positions(model, LLAMA_CONTEXT_TYPE_DEFAULT), false, "qwen35 + MTP block, default context (model form)");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 128;
    cparams.n_batch         = 32;
    cparams.n_ubatch        = 32;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;

    llama_context * ctx_tgt = llama_init_from_model(model, cparams);
    if (ctx_tgt == nullptr) {
        printf("could not create the target context  FAIL\n");
        g_failures++;
    } else {
        check(llama_context_draft_owns_target_positions(ctx_tgt), false, "qwen35, default context (context form)");

        llama_context_params cparams_mtp = cparams;
        cparams_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context * ctx_mtp = llama_init_from_model(model, cparams_mtp);
        if (ctx_mtp == nullptr) {
            printf("could not create the MTP context  FAIL\n");
            g_failures++;
        } else {
            check(llama_context_draft_owns_target_positions(ctx_mtp), true, "qwen35, MTP context (context form)");
            // ctx_other is only kept for the architectures that read the target through it, so a Qwen MTP context
            // created with one still owns its KV
            llama_context_params cparams_other = cparams_mtp;
            cparams_other.ctx_other = ctx_tgt;
            llama_context * ctx_mtp2 = llama_init_from_model(model, cparams_other);
            if (ctx_mtp2 == nullptr) {
                printf("could not create the second MTP context  FAIL\n");
                g_failures++;
            } else {
                check(llama_get_ctx_other(ctx_mtp2) == nullptr, true, "qwen35 MTP context drops ctx_other");
                check(llama_context_draft_owns_target_positions(ctx_mtp2), true, "qwen35, MTP context given ctx_other (context form)");
                llama_free(ctx_mtp2);
            }
            llama_free(ctx_mtp);
        }
        llama_free(ctx_tgt);
    }
    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", g_failures == 0 ? "OK" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
