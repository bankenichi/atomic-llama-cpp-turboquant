#pragma once

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// A .basalt model pack (the model file of Basalt, https://github.com/jesdga95/basalt, format v2) loaded as a model
// without a conversion step: the metadata and the tensor table the model loader reads, with the bytes of each tensor
// either in place in the pack or derived from it while the model loads.
//
// The view is the mapping of a separate pack-to-GGUF converter (not part of this repository), which is its check: the view's
// KV and every tensor's bytes equal those of the converted GGUF, except the keys that record the conversion itself.
//
// In place: the tensors of the pack's gguf section (token_embd, the PLE table), the F32/BF16/F16 dense tensors, the
// E4M3 hyper-connection matrices, the NVFP4 routed experts (gate, up and down of a layer are strided views of the
// layer's expert blobs: their slices of ne[2] are a blob apart), the FP32 scales of the int8 rows, the MTP block's
// tensors kept in their types, and the ids of the draft vocabulary.
// Derived, into a region built in memory: the int8 rows as Q8_0 blocks of scale 1 (dense_i8, head_i8 and the draft
// head), the BF16 row scales of the E4M3 matrices widened to F32, the per-expert NVFP4 scales from the blob tails,
// the MTP block's eh_proj ([fc_embedding | fc_hidden] along the input) and its Q2_0 experts from their planes.
//
// "PACK#dflash2" loads the pack's DFlash 2 block drafter instead, as the dflash model of its converted GGUF: the
// dflash2 section's tensors in place (the BF16 norms and conv bases widened to F32), the head as the output head's
// int8 rows of the draft vocabulary (Q8_0 of block scale 1, the FP32 row scales), d2t as the vocabulary's ids, and the
// dflash keys from meta.dflash2 with the target's tokenizer keys.

struct llama_basalt_tensor {
    std::string name;
    ggml_type   type;
    int         n_dims;
    int64_t     ne[GGML_MAX_DIMS];
    bool        derived;
    size_t      offs; // in place: from the start of the pack; derived: in the derived region
    size_t      nb2;  // in place: the bytes from one slice of ne[2] to the next when they are not contiguous, else 0

    // derived: writes the tensor's bytes to dst, reading the pack mapped at pack
    std::function<void(const uint8_t * pack, uint8_t * dst)> fill;
};

struct llama_basalt_view {
    std::string                            path;             // the pack's file (without a "#part")
    size_t                                 pack_size    = 0;
    size_t                                 derived_size = 0; // at least one page
    gguf_context_ptr                       meta;             // the KV and the tensor infos, no data
    ggml_context_ptr                       ctx_meta;         // a tensor per entry of tensors, no data
    std::vector<llama_basalt_tensor>       tensors;
    std::vector<std::pair<size_t, size_t>> unused;           // byte ranges of the pack that no tensor reads
    bool                                   has_chat_template = false;
};

// whether the file starts with the magic of a .basalt pack
bool llama_basalt_is_pack(const std::string & path);

// reads the pack's tables and builds its view; throws std::runtime_error if the pack cannot be loaded as a model
llama_basalt_view llama_basalt_open(const std::string & path);
