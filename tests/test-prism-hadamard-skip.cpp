// prism.hadamard metadata may name tensors that the loader deliberately leaves unloaded (TENSOR_SKIP, e.g. the
// MTP block when speculation is off). Loading must skip those entries, while an entry for a tensor that is
// genuinely missing from the file must still fail.
//
// The test builds a tiny Qwen3.5 model with one MTP block, saves it, adds prism.hadamard metadata naming an
// MTP weight, and loads it back on the CPU with load_mtp = false.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const uint32_t n_vocab = 128;
static const uint32_t n_embd  = 256;
static const uint32_t n_ff    = 384;
static const uint32_t n_head  = 2;
static const uint32_t n_trunk = 2; // decoder layers, the MTP block is blk.2

static void set_tensor_data(struct ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static bool silent_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static llama_model_params cpu_model_params(bool load_mtp) {
    static ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    llama_model_params params = llama_model_default_params();
    params.devices           = devs;
    params.progress_callback = silent_progress;
    params.load_mtp          = load_mtp;
    return params;
}

// tiny qwen35 with n_trunk decoder layers plus one MTP block, written to path
static bool write_base_model(const std::string & path) {
    gguf_context * meta = gguf_init_empty();
    const uint32_t n_embd_head = n_embd / n_head;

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

    // the MTP block is only created when it is loaded
    llama_model * model = llama_model_init_from_user(meta, set_tensor_data, nullptr, cpu_model_params(/*load_mtp=*/ true));
    gguf_free(meta);
    if (model == nullptr) {
        return false;
    }
    llama_model_save_to_file(model, path.c_str());
    llama_model_free(model);
    return true;
}

// copy src to dst with prism.hadamard metadata naming weight_names
static bool write_hadamard_model(const std::string & src, const std::string & dst, const std::vector<std::string> & weight_names) {
    ggml_context * ctx_data = nullptr;
    gguf_init_params params = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_context * in = gguf_init_from_file(src.c_str(), params);
    if (in == nullptr) {
        return false;
    }

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    // the saver writes this for the trunk layers only; the MTP block is a full-attention (non-recurrent) layer
    const bool recurrent[n_trunk + 1] = { true, false, false };
    gguf_set_arr_data(out, "qwen35.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent, n_trunk + 1);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); i++) {
        const std::string name = gguf_get_tensor_name(in, i);
        // the optional .scale/.input_scale tensors are only looked up for loaded weights, so the skipped MTP block's
        // scales would be left over; they are not needed here
        if (name.size() > 5 && name.compare(name.size() - 5, 5, "scale") == 0) {
            continue;
        }
        gguf_add_tensor(out, ggml_get_tensor(ctx_data, name.c_str()));
    }

    std::vector<const char *> names;
    for (const std::string & name : weight_names) {
        names.push_back(name.c_str());
    }
    gguf_set_val_u32(out, "prism.hadamard.version",    1);
    gguf_set_val_u32(out, "prism.hadamard.block_size", 64);
    gguf_set_val_str(out, "prism.hadamard.transform",  "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str(out, "prism.hadamard.axis",       "input-last-dimension");
    gguf_set_val_str(out, "prism.hadamard.sign_mode",  "identity");
    gguf_set_arr_str(out, "prism.hadamard.weight_names", names.data(), names.size());

    const bool ok = gguf_write_to_file(out, dst.c_str(), /*only_meta =*/ false);

    gguf_free(out);
    gguf_free(in);
    ggml_free(ctx_data);
    return ok;
}

// prism.hadamard metadata naming weight_names, block size 64
static void set_hadamard_meta(gguf_context * out, const std::vector<std::string> & weight_names) {
    std::vector<const char *> names;
    for (const std::string & name : weight_names) {
        names.push_back(name.c_str());
    }
    gguf_set_val_u32(out, "prism.hadamard.version",    1);
    gguf_set_val_u32(out, "prism.hadamard.block_size", 64);
    gguf_set_val_str(out, "prism.hadamard.transform",  "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str(out, "prism.hadamard.axis",       "input-last-dimension");
    gguf_set_val_str(out, "prism.hadamard.sign_mode",  "identity");
    gguf_set_arr_str(out, "prism.hadamard.weight_names", names.data(), names.size());
}

// DFlash drafts. LLM_ARCH_DFLASH accepts prism.hadamard because its base and DFlash2 graphs read every foldable
// weight through build_lora_mm; its DSV4 and Mistral Large 4 backbones use plain ggml_mul_mat and must be refused.
// variant: 0 = base, 1 = DFlash2 (selector), 2 = Mistral Large 4 backbone (kv_lora_rank)
static gguf_context * dflash_meta(int variant) {
    gguf_context * meta = gguf_init_empty();
    const uint32_t n_layer = 1;
    gguf_set_val_str(meta, "general.architecture",                    "dflash");
    gguf_set_val_u32(meta, "dflash.vocab_size",                       n_vocab);
    gguf_set_val_u32(meta, "dflash.context_length",                   128);
    gguf_set_val_u32(meta, "dflash.embedding_length",                 n_embd);
    gguf_set_val_u32(meta, "dflash.feed_forward_length",              n_ff);
    gguf_set_val_u32(meta, "dflash.block_count",                      n_layer);
    gguf_set_val_u32(meta, "dflash.attention.head_count",             n_head);
    gguf_set_val_u32(meta, "dflash.attention.head_count_kv",          n_head);
    gguf_set_val_f32(meta, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(meta, "dflash.block_size",                       4);
    const int32_t target_layers[1] = { 0 };
    gguf_set_arr_data(meta, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);
    gguf_set_val_str(meta, "tokenizer.ggml.model",                    "no_vocab");
    if (variant == 1) {
        gguf_set_val_u32(meta, "dflash.conv_kernel_size", 3);
        gguf_set_val_u32(meta, "dflash.conv_group_size",  64);
        gguf_set_val_u32(meta, "dflash.selector_rank",    8);
        gguf_set_val_u32(meta, "dflash.selector_top_k",   2);
        // the DFlash2 variant itself is selected by the selector_hidden tensor in the file (write_dflash2_model)
    }
    if (variant == 2) {
        const uint32_t n_rot = 64;
        gguf_set_val_u32(meta, "dflash.rope.dimension_count",        n_rot);
        gguf_set_val_u32(meta, "dflash.attention.kv_lora_rank",      n_embd/n_head - n_rot);
        gguf_set_val_u32(meta, "dflash.attention.key_length_mla",    n_embd/n_head);
        gguf_set_val_u32(meta, "dflash.attention.value_length_mla",  n_embd/n_head);
        gguf_set_val_u32(meta, "dflash.attention.sliding_window",    16);
    }
    return meta;
}

// log text of the current load, so the checks can tell why a load passed or failed
static std::string g_log;

static void capture_log(ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    g_log += text;
}

static bool log_has(const std::string & needle) {
    return g_log.find(needle) != std::string::npos;
}

static bool loads(const std::string & path) {
    g_log.clear();
    llama_model * model = llama_model_load_from_file(path.c_str(), cpu_model_params(/*load_mtp=*/ false));
    if (model == nullptr) {
        return false;
    }
    llama_model_free(model);
    return true;
}

// a DFlash draft built in memory from its metadata plus the prism.hadamard keys (llama_model_init_from_user runs the
// same hparams, prism.hadamard and tensor loading as a file); a file round trip through the model saver would lose
// the DFlash keys and tensors (target_layers, fc, the conv and selector weights) that the saver does not know
static bool dflash_loads(int variant, const std::vector<std::string> & weight_names) {
    gguf_context * meta = dflash_meta(variant);
    set_hadamard_meta(meta, weight_names);
    g_log.clear();
    llama_model * model = llama_model_init_from_user(meta, set_tensor_data, nullptr, cpu_model_params(/*load_mtp=*/ false));
    gguf_free(meta);
    if (model == nullptr) {
        return false;
    }
    llama_model_free(model);
    return true;
}

// the tensors a load created: name, type and shape
struct tensor_rec {
    std::string name;
    ggml_type   type;
    int64_t     ne[GGML_MAX_DIMS];
};

static void record_tensor(struct ggml_tensor * tensor, void * userdata) {
    set_tensor_data(tensor, nullptr);
    tensor_rec rec = { tensor->name, tensor->type, {} };
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        rec.ne[i] = tensor->ne[i];
    }
    static_cast<std::vector<tensor_rec> *>(userdata)->push_back(rec);
}

// DFlash2 is chosen by its selector tensors in the file, so its test needs a real file: the base DFlash tensors
// (recorded from an in-memory load of the same metadata, which takes the base variant) plus the DFlash2 selector
// and per-layer convolution tensors (dflash2.cpp), all zero, with the DFlash2 and prism.hadamard metadata
static bool write_dflash2_model(const std::string & dst, const std::vector<std::string> & weight_names) {
    gguf_context * meta = dflash_meta(1);
    std::vector<tensor_rec> recs;
    llama_model * model = llama_model_init_from_user(meta, record_tensor, &recs, cpu_model_params(/*load_mtp=*/ false));
    if (model == nullptr) {
        gguf_free(meta);
        return false;
    }
    llama_model_free(model);

    const int64_t rank = 8, kernel = 3, groups = n_embd / 64; // dflash_meta(1): selector_rank, conv kernel and group size
    recs.push_back({ "selector_predecessor.weight", GGML_TYPE_F32, { rank,   n_vocab, 1, 1 } });
    recs.push_back({ "selector_successor.weight",   GGML_TYPE_F32, { rank,   n_vocab, 1, 1 } });
    recs.push_back({ "selector_hidden.weight",      GGML_TYPE_F32, { n_embd, rank,    1, 1 } });
    recs.push_back({ "blk.0.attn_conv_base",        GGML_TYPE_F32, { n_embd, kernel,  2, 1 } });
    recs.push_back({ "blk.0.attn_conv_proj.weight", GGML_TYPE_F32, { n_embd, 2*kernel*groups, 1, 1 } });
    recs.push_back({ "blk.0.ffn_conv_base",         GGML_TYPE_F32, { n_embd, kernel,  2, 1 } });
    recs.push_back({ "blk.0.ffn_conv_proj.weight",  GGML_TYPE_F32, { n_embd, 2*kernel*groups, 1, 1 } });

    size_t mem = 0;
    for (const tensor_rec & rec : recs) {
        mem += ggml_row_size(rec.type, rec.ne[0])*rec.ne[1]*rec.ne[2]*rec.ne[3] + ggml_tensor_overhead() + 64;
    }
    ggml_init_params params = { /*.mem_size =*/ mem, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context * ctx = ggml_init(params);
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, meta);
    gguf_free(meta);
    for (const tensor_rec & rec : recs) {
        ggml_tensor * t = ggml_new_tensor(ctx, rec.type, GGML_MAX_DIMS, rec.ne);
        memset(t->data, 0, ggml_nbytes(t));
        ggml_set_name(t, rec.name.c_str());
        gguf_add_tensor(out, t);
    }
    set_hadamard_meta(out, weight_names);
    const bool ok = gguf_write_to_file(out, dst.c_str(), /*only_meta =*/ false);
    gguf_free(out);
    ggml_free(ctx);
    return ok;
}

int main(void) {
    llama_backend_init();
    llama_log_set(capture_log, nullptr);

    const std::string base    = "test-prism-hadamard-skip-base.gguf";
    const std::string skipped = "test-prism-hadamard-skip-skipped.gguf";
    const std::string missing = "test-prism-hadamard-skip-missing.gguf";

    int ret = EXIT_SUCCESS;

    if (!write_base_model(base) ||
        // blk.0.ffn_up is loaded and rotated, blk.2.ffn_up is the MTP block and skipped with load_mtp = false
        !write_hadamard_model(base, skipped, { "blk.0.ffn_up.weight", "blk.2.ffn_up.weight" }) ||
        // blk.5 does not exist in the file at all
        !write_hadamard_model(base, missing, { "blk.0.ffn_up.weight", "blk.5.ffn_up.weight" })) {
        fprintf(stderr, "FAIL: could not build the test models\n");
        ret = EXIT_FAILURE;
    } else {
        if (!loads(skipped) || !log_has("unused tensor blk.2.ffn_up.weight")) {
            fprintf(stderr, "FAIL: prism.hadamard entry for a skipped (unloaded) tensor broke loading\n%s", g_log.c_str());
            ret = EXIT_FAILURE;
        }
        if (loads(missing) || !log_has("prism.hadamard weight not found: blk.5.ffn_up.weight")) {
            fprintf(stderr, "FAIL: prism.hadamard entry for a missing tensor did not fail loading\n%s", g_log.c_str());
            ret = EXIT_FAILURE;
        }
    }

    // DFlash: the base graph and DFlash2 load with folded weights, the ML4 backbone is refused
    if (!dflash_loads(0, { "fc.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight" })) {
        fprintf(stderr, "FAIL: prism.hadamard on a base DFlash draft did not load\n%s", g_log.c_str());
        ret = EXIT_FAILURE;
    }
    const std::string dflash2 = "test-prism-hadamard-skip-dflash2.gguf";
    if (!write_dflash2_model(dflash2, { "blk.0.attn_conv_proj.weight", "blk.0.ffn_conv_proj.weight", "blk.0.attn_q.weight" })) {
        fprintf(stderr, "FAIL: could not build the DFlash2 test model\n%s", g_log.c_str());
        ret = EXIT_FAILURE;
    } else if (!loads(dflash2) || !log_has("DFlash2 conv kernel")) {
        fprintf(stderr, "FAIL: prism.hadamard on a DFlash2 draft did not load (or did not load as DFlash2)\n%s", g_log.c_str());
        ret = EXIT_FAILURE;
    }
    remove(dflash2.c_str());
    if (dflash_loads(2, { "blk.0.attn_q.weight" }) ||
            !log_has("DSV4/ML4 DFlash backbones read weights outside build_lora_mm")) {
        fprintf(stderr, "FAIL: prism.hadamard on a Mistral Large 4 DFlash backbone was not refused\n%s", g_log.c_str());
        ret = EXIT_FAILURE;
    }

    remove(base.c_str());
    remove(skipped.c_str());
    remove(missing.c_str());

    llama_backend_free();

    if (ret == EXIT_SUCCESS) {
        fprintf(stderr, "OK\n");
    }
    return ret;
}
