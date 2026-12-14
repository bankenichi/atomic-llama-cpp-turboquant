// The view of a .basalt pack (src/llama-basalt.cpp) against the GGUF that a separate pack-to-GGUF converter made from
// the same pack: every KV and every tensor's bytes must be equal, except the keys that record the conversion itself.
//
// usage: test-basalt-view PACK GGUF, or test-basalt-view PACK#dflash2 DRAFTER_GGUF for the pack's DFlash 2 drafter
// Reads both files through mappings (no copy of either); exits 0 when they agree.
#include "llama-basalt.h"
#include "llama-mmap.h"

#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

// keys the converter takes from its arguments (--name, --source-url, --chat-template) or its donor GGUF (the chat
// template) or adds about itself, and the key the native load adds about itself; for the DFlash 2 drafter
// ("PACK#dflash2" against the drafter's GGUF), the keys its converter adds about its source and the pack's name
const std::set<std::string> kConversionKeys = {
    "general.name", "tokenizer.chat_template", "general.source.url", "basalt.section_sha256", "basalt.converter",
    "basalt.loader", "dflash.pack_cfg", "dflash.pack_source", "basalt.dflash2_draft_vocab", "basalt.source_pack",
};

size_t gguf_type_size(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL:     return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:                        return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default:                                                            return 0;
    }
}

std::string kv_value(const gguf_context * ctx, int64_t i) {
    const gguf_type t = gguf_get_kv_type(ctx, i);
    if (t == GGUF_TYPE_STRING) {
        return std::string("s:") + gguf_get_val_str(ctx, i);
    }
    if (t == GGUF_TYPE_ARRAY) {
        const gguf_type at = gguf_get_arr_type(ctx, i);
        const size_t n = gguf_get_arr_n(ctx, i);
        std::string res = "a" + std::to_string((int) at) + ":" + std::to_string(n) + ":";
        if (at == GGUF_TYPE_STRING) {
            for (size_t k = 0; k < n; ++k) {
                res += gguf_get_arr_str(ctx, i, k);
                res += '\x1f';
            }
        } else {
            const char * d = (const char *) gguf_get_arr_data(ctx, i);
            res.append(d, n*gguf_type_size(at));
        }
        return res;
    }
    const char * d = (const char *) gguf_get_val_data(ctx, i);
    return "v" + std::to_string((int) t) + ":" + std::string(d, gguf_type_size(t));
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s PACK GGUF\n", argv[0]);
        return 2;
    }
    const std::string pack_path = argv[1];
    const std::string gguf_path = argv[2];

    if (!llama_basalt_is_pack(pack_path)) {
        fprintf(stderr, "%s is not a .basalt pack\n", pack_path.c_str());
        return 2;
    }
    llama_basalt_view view = llama_basalt_open(pack_path);

    ggml_context * ctx_ref = nullptr;
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_ref };
    gguf_context * ref = gguf_init_from_file(gguf_path.c_str(), params);
    if (ref == nullptr) {
        fprintf(stderr, "cannot read %s\n", gguf_path.c_str());
        return 2;
    }

    int n_fail = 0;

    // ---- KV
    {
        const gguf_context * nat = view.meta.get();
        std::map<std::string, int64_t> keys_ref, keys_nat;
        for (int64_t i = 0; i < gguf_get_n_kv(ref); ++i) {
            keys_ref[gguf_get_key(ref, i)] = i;
        }
        for (int64_t i = 0; i < gguf_get_n_kv(nat); ++i) {
            keys_nat[gguf_get_key(nat, i)] = i;
        }
        int n_same = 0;
        for (const auto & [k, i] : keys_ref) {
            const auto it = keys_nat.find(k);
            if (it == keys_nat.end()) {
                if (!kConversionKeys.count(k)) {
                    printf("KV  only in the GGUF: %s\n", k.c_str());
                    n_fail++;
                }
                continue;
            }
            if (kConversionKeys.count(k)) {
                continue;
            }
            if (kv_value(ref, i) != kv_value(nat, it->second)) {
                printf("KV  differs: %s (types %d/%d)\n", k.c_str(), (int) gguf_get_kv_type(ref, i), (int) gguf_get_kv_type(nat, it->second));
                n_fail++;
            } else {
                n_same++;
            }
        }
        for (const auto & [k, i] : keys_nat) {
            if (!keys_ref.count(k) && !kConversionKeys.count(k)) {
                printf("KV  only in the view: %s\n", k.c_str());
                n_fail++;
            }
        }
        printf("KV: %d equal (of %zu in the GGUF, %zu in the view)\n", n_same, keys_ref.size(), keys_nat.size());
    }

    // ---- tensors
    llama_file f_pack(view.path.c_str(), "rb"); // the pack's file, without a "#part"
    llama_file f_ref(gguf_path.c_str(), "rb");
    llama_mmap m_pack(&f_pack, 0);
    llama_mmap m_ref(&f_ref, 0);
    const uint8_t * pack = (const uint8_t *) m_pack.addr();
    const uint8_t * base_ref = (const uint8_t *) m_ref.addr() + gguf_get_data_offset(ref);

    std::map<std::string, const llama_basalt_tensor *> by_name;
    for (const llama_basalt_tensor & t : view.tensors) {
        by_name[t.name] = &t;
    }
    std::vector<uint8_t> derived;
    size_t n_equal = 0, bytes = 0;
    const int64_t n_ref = gguf_get_n_tensors(ref);
    const int64_t t_start = ggml_time_us();
    for (int64_t i = 0; i < n_ref; ++i) {
        const char * name = gguf_get_tensor_name(ref, i);
        const auto it = by_name.find(name);
        if (it == by_name.end()) {
            printf("T   only in the GGUF: %s\n", name);
            n_fail++;
            continue;
        }
        const llama_basalt_tensor & t = *it->second;
        by_name.erase(it);
        const ggml_tensor * tr = ggml_get_tensor(ctx_ref, name);
        // int8 rows the view keeps as I8 (llama-basalt.cpp int8_rows_in_place): the converter wrote them as Q8_0 with
        // every block scale 1.0, so each block is fp16 1.0 followed by the same 32 codes
        if (t.type == GGML_TYPE_I8 && tr->type == GGML_TYPE_Q8_0 && !t.derived && t.nb2 == 0 && tr->ne[0] == t.ne[0] &&
                tr->ne[1] == t.ne[1] && tr->ne[2] == 1 && tr->ne[3] == 1 && t.ne[0] % 32 == 0) {
            const uint8_t * r = base_ref + gguf_get_tensor_offset(ref, i);
            const size_t n_blocks = (size_t) (t.ne[0]/32) * (size_t) t.ne[1];
            bool equal = true;
            for (size_t b = 0; b < n_blocks && equal; ++b) {
                equal = r[b*34] == 0x00 && r[b*34 + 1] == 0x3c && memcmp(r + b*34 + 2, pack + t.offs + b*32, 32) == 0;
            }
            if (!equal) {
                printf("T   int8 rows differ from the GGUF's Q8_0: %s\n", name);
                n_fail++;
            } else {
                n_equal++;
            }
            bytes += ggml_nbytes(tr);
            continue;
        }
        bool same_shape = tr->type == t.type;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            same_shape = same_shape && tr->ne[d] == t.ne[d];
        }
        if (!same_shape) {
            printf("T   differs in type or shape: %s (%s [%" PRId64 ", %" PRId64 ", %" PRId64 "] vs %s [%" PRId64 ", %" PRId64 ", %" PRId64 "])\n",
                name, ggml_type_name(tr->type), tr->ne[0], tr->ne[1], tr->ne[2], ggml_type_name(t.type), t.ne[0], t.ne[1], t.ne[2]);
            n_fail++;
            continue;
        }
        const size_t n = ggml_nbytes(tr);
        const uint8_t * r = base_ref + gguf_get_tensor_offset(ref, i);
        bool equal = true;
        if (t.derived) {
            derived.resize(n);
            t.fill(pack, derived.data());
            equal = memcmp(derived.data(), r, n) == 0;
        } else if (t.nb2 == 0) {
            equal = memcmp(pack + t.offs, r, n) == 0;
        } else {
            const size_t slice = tr->nb[2];
            for (int64_t s = 0; s < t.ne[2]*t.ne[3] && equal; ++s) {
                equal = memcmp(pack + t.offs + s*t.nb2, r + s*slice, slice) == 0;
            }
        }
        if (!equal) {
            printf("T   bytes differ: %s (%s, %s)\n", name, t.derived ? "derived" : "in place", t.nb2 ? "strided" : "contiguous");
            n_fail++;
        } else {
            n_equal++;
        }
        bytes += n;
        if ((i + 1) % 200 == 0 || i + 1 == n_ref) {
            const double s = (ggml_time_us() - t_start)/1e6;
            printf("  %" PRId64 "/%" PRId64 " tensors, %.1f GiB compared, %.0f s\n", i + 1, n_ref, bytes/1073741824.0, s);
            fflush(stdout);
        }
    }
    for (const auto & [name, t] : by_name) {
        printf("T   only in the view: %s\n", name.c_str());
        n_fail++;
    }
    printf("tensors: %zu of %" PRId64 " equal, %.2f GiB\n", n_equal, n_ref, bytes/1073741824.0);
    printf("%s: %d difference(s)\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);

    gguf_free(ref);
    ggml_free(ctx_ref);
    return n_fail == 0 ? 0 : 1;
}
