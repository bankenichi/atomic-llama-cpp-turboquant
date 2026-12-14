#include "llama-basalt.h"

#include "llama.h"
#include "llama-impl.h"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

using basalt::core::Json;
using basalt::core::ModelFile;

namespace {

constexpr size_t kNvfp4Tail    = 16;   // an NVFP4 expert blob ends in FP32 {s_gate, s_up, s_down, 0}
constexpr size_t kDerivedAlign = 4096; // a derived tensor starts on a page, so its pages can be discarded alone
constexpr size_t kQ8Block      = 32;
constexpr size_t kQ8Bytes      = 34;
constexpr size_t kQ2Block      = 64;
constexpr size_t kQ2Bytes      = 18;

// "PACK#dflash2" names the pack's DFlash 2 block drafter (llama-basalt.h)
const char * const kPartDflash2 = "#dflash2";

// a model path -> the pack's file and the part of it ("" for the model itself)
std::pair<std::string, std::string> split_part(const std::string & path) {
    const size_t n = std::strlen(kPartDflash2);
    if (path.size() > n && path.compare(path.size() - n, n, kPartDflash2) == 0) {
        return {path.substr(0, path.size() - n), "dflash2"};
    }
    return {path, ""};
}

// mtp/dense names -> the names on the MTP block (empty: placed by plan_mtp itself)
const std::map<std::string, std::string> & mtp_names() {
    static const std::map<std::string, std::string> names = {
        {"pre_fc_norm_embedding.weight",                     "nextn.enorm.weight"},
        {"pre_fc_norm_hidden.weight",                        "nextn.hnorm.weight"},
        {"hyper_connection_mixer.hc_norm.weight",            "nextn.hc_head_norm.weight"},
        {"attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight"},
        {"attn_hyper_connection.hc_norm.weight",             "hc_attn_norm.weight"},
        {"mlp_hyper_connection.block_inject_weight.weight",  "hc_ffn_inject.weight"},
        {"mlp_hyper_connection.hc_norm.weight",              "hc_ffn_norm.weight"},
        {"mlp.gate.weight",                                  "ffn_gate_inp.weight"},
        {"mlp.shared_expert.down_proj.weight",               "ffn_down_shexp.weight"},
        {"mlp.shared_expert.gate_proj.weight",               "ffn_gate_shexp.weight"},
        {"mlp.shared_expert.up_proj.weight",                 "ffn_up_shexp.weight"},
        {"mlp.shared_expert_gate.weight",                    "ffn_gate_inp_shexp.weight"},
        {"self_attn.indexer.k_layernorm.weight",             "indexer.k_norm.weight"},
        {"self_attn.indexer.q_layernorm.weight",             "indexer.q_norm.weight"},
        {"self_attn.k_norm.weight",                          "attn_k_norm.weight"},
        {"self_attn.q_norm.weight",                          "attn_q_norm.weight"},
        {"self_attn.k_proj.weight",                          "attn_k.weight"},
        {"self_attn.o_proj.weight",                          "attn_output.weight"},
        {"self_attn.q_proj.weight",                          "attn_q.weight"},
        {"self_attn.v_proj.weight",                          "attn_v.weight"},
        {"fc_embedding.weight",                              ""},
        {"fc_hidden.weight",                                 ""},
        {"self_attn.indexer.index_qk_proj.weight",           ""},
    };
    return names;
}

// hc_fp8 names of the MTP block -> the names on it
const std::vector<std::pair<std::string, std::string>> & mtp_hc_names() {
    static const std::vector<std::pair<std::string, std::string>> names = {
        {"mtp.attn_hyper_connection.input_mix_weight_down.weight",   "hc_attn_down.weight"},
        {"mtp.attn_hyper_connection.input_mix_weight_up.weight",     "hc_attn_up.weight"},
        {"mtp.mlp_hyper_connection.input_mix_weight_down.weight",    "hc_ffn_down.weight"},
        {"mtp.mlp_hyper_connection.input_mix_weight_up.weight",      "hc_ffn_up.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight",  "nextn.hc_head_down.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight",    "nextn.hc_head_up.weight"},
    };
    return names;
}

struct builder {
    std::string path; // the pack's file
    std::string part; // "" for the model, "dflash2" for its DFlash 2 block drafter
    ModelFile   file;
    llama_basalt_view view;

    std::string arch;
    int64_t     n_layer   = 0;
    int64_t     n_expert  = 0;
    int64_t     n_embd    = 0;
    int64_t     n_ff_exp  = 0;
    bool        has_mtp   = false;
    std::set<std::string> used_sections;
    std::vector<std::string> nvfp4_names; // in plan order, for general.tensor_extra

    [[noreturn]] void fail(const std::string & what) const {
        throw std::runtime_error(format("%s: %s", path.c_str(), what.c_str()));
    }

    // ---- the pack

    const ModelFile::Section & section(const std::string & name) {
        const ModelFile::Section * s = file.find(name);
        if (s == nullptr) {
            fail(format("the pack has no '%s' section", name.c_str()));
        }
        used_sections.insert(name);
        return *s;
    }

    // the absolute offset of [off, off + n) of a section, bounds-checked
    size_t at(const std::string & name, uint64_t off, uint64_t n) {
        const ModelFile::Section & s = section(name);
        if (off > s.bytes || n > s.bytes - off) {
            fail(format("section %s: range %llu+%llu lies outside its %llu bytes", name.c_str(),
                (unsigned long long) off, (unsigned long long) n, (unsigned long long) s.bytes));
        }
        return (size_t) (s.offset + off);
    }

    std::vector<uint8_t> read(const std::string & name) {
        section(name);
        std::vector<uint8_t> out;
        std::string err;
        if (!file.read(name, out, err)) {
            fail(err);
        }
        return out;
    }

    std::vector<std::string> lines(const std::string & name) {
        const std::vector<uint8_t> raw = read(name);
        std::vector<std::string> res;
        size_t beg = 0;
        for (size_t i = 0; i <= raw.size(); ++i) {
            if (i == raw.size() || raw[i] == '\n') {
                std::string ln((const char *) raw.data() + beg, i - beg);
                if (!ln.empty() && ln.back() == '\r') {
                    ln.pop_back();
                }
                res.push_back(std::move(ln));
                beg = i + 1;
            }
        }
        return res;
    }

    static std::vector<std::string> split(const std::string & ln) {
        std::vector<std::string> res;
        size_t i = 0;
        while (i < ln.size()) {
            while (i < ln.size() && std::isspace((unsigned char) ln[i])) {
                ++i;
            }
            size_t j = i;
            while (j < ln.size() && !std::isspace((unsigned char) ln[j])) {
                ++j;
            }
            if (j > i) {
                res.push_back(ln.substr(i, j - i));
            }
            i = j;
        }
        return res;
    }

    static bool blank(const std::string & ln) {
        return std::all_of(ln.begin(), ln.end(), [](char c) { return std::isspace((unsigned char) c); });
    }

    int64_t to_int(const std::string & s, const std::string & where) const {
        char * end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (s.empty() || end != s.c_str() + s.size()) {
            fail(format("%s: '%s' is not an integer", where.c_str(), s.c_str()));
        }
        return v;
    }

    // ---- the meta JSON

    const Json & member(const Json & o, const char * key, const std::string & where) const {
        const Json * v = o.is_object() ? o.get(key) : nullptr;
        if (v == nullptr) {
            fail(format("meta: %s has no '%s'", where.c_str(), key));
        }
        return *v;
    }

    int64_t num(const Json & v, const std::string & where) const {
        if (v.type == Json::Type::Int) {
            return v.i64();
        }
        if (v.type == Json::Type::Float && v.f == (double) (int64_t) v.f) {
            return (int64_t) v.f;
        }
        fail(format("meta: %s is not an integer", where.c_str()));
    }

    int64_t num(const Json & o, const char * key, const std::string & where) const {
        return num(member(o, key, where), where + "." + key);
    }

    const Json & gguf_kv() const {
        return member(file.meta(), "gguf_kv", "meta");
    }

    int64_t kv_int(const std::string & key) const {
        return num(member(gguf_kv(), key.c_str(), "gguf_kv"), key);
    }

    // ---- types and sizes

    static ggml_type type_of(const std::string & name) {
        static const std::pair<const char *, ggml_type> known[] = {
            {"F32", GGML_TYPE_F32},   {"F16", GGML_TYPE_F16},       {"BF16", GGML_TYPE_BF16},
            {"Q8_0", GGML_TYPE_Q8_0}, {"IQ4_NL", GGML_TYPE_IQ4_NL}, {"NVFP4", GGML_TYPE_NVFP4},
            {"Q2_0", GGML_TYPE_Q2_0}, {"F8_E4M3", GGML_TYPE_F8_E4M3}, {"I32", GGML_TYPE_I32},
            {"I8", GGML_TYPE_I8},
        };
        for (const auto & k : known) {
            if (name == k.first) {
                return k.second;
            }
        }
        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            const char * tn = ggml_type_name((ggml_type) t);
            if (tn == nullptr || ggml_type_size((ggml_type) t) == 0 || std::strlen(tn) != name.size()) {
                continue;
            }
            bool eq = true;
            for (size_t i = 0; i < name.size() && eq; ++i) {
                eq = std::tolower((unsigned char) tn[i]) == std::tolower((unsigned char) name[i]);
            }
            if (eq) {
                return (ggml_type) t;
            }
        }
        return GGML_TYPE_COUNT;
    }

    size_t row_bytes(ggml_type type, int64_t n, const std::string & where) const {
        if (n <= 0 || n % ggml_blck_size(type) != 0) {
            fail(format("%s: a %s row of %lld values is not whole blocks", where.c_str(), ggml_type_name(type), (long long) n));
        }
        return ggml_row_size(type, n);
    }

    // the sizes come from the pack's index: a damaged or hostile pack must not make a product wrap around to a small
    // size that passes the bounds checks
    size_t mul_size(size_t a, int64_t b, const std::string & where) const {
        if (b <= 0 || a > SIZE_MAX / (size_t) b) {
            fail(format("%s: a size of %zu x %lld is not positive or overflows", where.c_str(), a, (long long) b));
        }
        return a * (size_t) b;
    }

    size_t tensor_bytes(ggml_type type, const std::vector<int64_t> & ne, const std::string & where) const {
        size_t bytes = row_bytes(type, ne[0], where);
        for (size_t i = 1; i < ne.size(); ++i) {
            bytes = mul_size(bytes, ne[i], where);
        }
        return bytes;
    }

    // ---- the tensors

    llama_basalt_tensor & add(const std::string & name, ggml_type type, const std::vector<int64_t> & ne) {
        if (name.size() >= GGML_MAX_NAME) {
            fail(format("tensor name '%s' is too long", name.c_str()));
        }
        if (ne.empty() || ne.size() > GGML_MAX_DIMS) {
            fail(format("tensor %s: %zu dimensions", name.c_str(), ne.size()));
        }
        tensor_bytes(type, ne, name); // checks the shape
        llama_basalt_tensor t;
        t.name    = name;
        t.type    = type;
        t.n_dims  = (int) ne.size();
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            t.ne[i] = i < (int) ne.size() ? ne[i] : 1;
        }
        t.derived = false;
        t.offs    = 0;
        t.nb2     = 0;
        if (type == GGML_TYPE_NVFP4) {
            nvfp4_names.push_back(name);
        }
        view.tensors.push_back(std::move(t));
        return view.tensors.back();
    }

    void add_in_place(const std::string & name, ggml_type type, const std::vector<int64_t> & ne, const std::string & sec,
            uint64_t off) {
        const size_t abs = at(sec, off, tensor_bytes(type, ne, name));
        add(name, type, ne).offs = abs;
    }

    void add_derived(const std::string & name, ggml_type type, const std::vector<int64_t> & ne,
            std::function<void(const uint8_t *, uint8_t *)> fill) {
        llama_basalt_tensor & t = add(name, type, ne);
        t.derived = true;
        t.fill    = std::move(fill);
    }

    static std::string scale_name(const std::string & name) {
        const std::string suffix = ".weight";
        if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            return name.substr(0, name.size() - suffix.size()) + ".scale";
        }
        return name + ".scale";
    }

    // int8 [rows][n] codes at codes_abs -> Q8_0 [n, rows] with every block scale 1.0 (the same values, exactly)
    static void int8_rows_to_q8_0(const int8_t * codes, size_t rows, size_t n, uint8_t * dst) {
        const size_t nb = n / kQ8Block;
        for (size_t r = 0; r < rows; ++r) {
            const int8_t * src = codes + r*n;
            uint8_t * out = dst + r*nb*kQ8Bytes;
            for (size_t b = 0; b < nb; ++b) {
                out[b*kQ8Bytes + 0] = 0x00; // fp16 1.0, little-endian
                out[b*kQ8Bytes + 1] = 0x3c;
                std::memcpy(out + b*kQ8Bytes + 2, src + b*kQ8Block, kQ8Block);
            }
        }
    }

    // int8 [rows][n] codes at off of a section and FP32 [rows] scales at scales_off of it
    void add_int8_rows(const std::string & name, const std::string & sec, uint64_t off, int64_t rows, int64_t n,
            uint64_t scales_off) {
        if (n % (int64_t) kQ8Block != 0) {
            fail(format("%s: int8 rows of %lld values are not whole Q8_0 blocks", name.c_str(), (long long) n));
        }
        const size_t codes_abs = at(sec, off, tensor_bytes(GGML_TYPE_I8, {n, rows}, name)); // checks rows and n
        if (int8_rows_in_place(rows, n)) {
            // the rows as they are: ggml-cuda runs them on Basalt's dense_sk with the row scale folded in, the CPU
            // through its I8 dot (ggml_mul_mat_ext applies the scale)
            add_in_place(name, GGML_TYPE_I8, {n, rows}, sec, off);
        } else {
            add_derived(name, GGML_TYPE_Q8_0, {n, rows}, [codes_abs, rows, n](const uint8_t * pack, uint8_t * dst) {
                int8_rows_to_q8_0((const int8_t *) (pack + codes_abs), (size_t) rows, (size_t) n, dst);
            });
        }
        add_in_place(scale_name(name), GGML_TYPE_F32, {rows}, sec, scales_off);
    }

    // int8 rows stay I8 where ggml-cuda's int8-row path (Basalt's dense_sk) takes the shape: K = 2048 or 4096, a
    // multiple of 8 rows. Other shapes, or LLAMA_BASALT_INT8_AS_Q8_0=1 (the earlier form, for comparisons), become
    // Q8_0 with block scale 1.0, as the converter writes them.
    static bool int8_rows_in_place(int64_t rows, int64_t n) {
        static const bool as_q8_0 = [] {
            const char * e = std::getenv("LLAMA_BASALT_INT8_AS_Q8_0");
            return e != nullptr && std::atoi(e) != 0;
        }();
        return !as_q8_0 && (n == 2048 || n == 4096) && rows % 8 == 0;
    }

    // E4M3 [rows][cols] codes and BF16 [rows] scales of an hc_fp8 entry
    void add_fp8_rows(const std::string & name, const Json & rec) {
        const std::string where = "hc_fp8." + name;
        const int64_t rows = num(rec, "rows", where);
        const int64_t cols = num(rec, "cols", where);
        add_in_place(name, GGML_TYPE_F8_E4M3, {cols, rows}, "hc_fp8", (uint64_t) num(rec, "codes", where));
        const size_t scales_abs = at("hc_fp8", (uint64_t) num(rec, "scales", where), 2*(uint64_t) rows);
        add_derived(scale_name(name), GGML_TYPE_F32, {rows}, [scales_abs, rows](const uint8_t * pack, uint8_t * dst) {
            for (int64_t i = 0; i < rows; ++i) {
                uint16_t h;
                std::memcpy(&h, pack + scales_abs + 2*i, 2);
                const uint32_t w = (uint32_t) h << 16;
                std::memcpy(dst + 4*i, &w, 4);
            }
        });
    }

    // ---- the plan (basalt_to_gguf.py Builder.plan)

    void plan() {
        const Json & meta = file.meta();

        // the gguf section: token_embd, the PLE table
        const Json & tensors = member(meta, "tensors", "meta");
        if (!tensors.is_object()) {
            fail("meta.tensors is not an object");
        }
        for (const auto & [name, t] : tensors.members) {
            const std::string where = "tensors." + name;
            const Json & type_name = member(t, "type", where);
            const ggml_type type = type_of(type_name.s);
            if (!type_name.is_string() || type == GGML_TYPE_COUNT) {
                fail(format("%s: type '%s' is not known to this build", where.c_str(), type_name.s.c_str()));
            }
            if (const Json * id = t.get("type_id"); id != nullptr && num(*id, where + ".type_id") != (int64_t) type) {
                fail(format("%s: type_id %lld, this build's %s is %d", where.c_str(), (long long) num(*id, where),
                    ggml_type_name(type), (int) type));
            }
            const Json & shape = member(t, "shape", where);
            if (!shape.is_array() || shape.items.size() != shape.count) {
                fail(format("%s: bad shape", where.c_str()));
            }
            std::vector<int64_t> ne;
            for (const Json & x : shape.items) {
                ne.push_back(num(x, where + ".shape"));
            }
            add_in_place(name, type, ne, "gguf", (uint64_t) num(t, "offset", where));
        }

        // the output head
        const Json & h = member(meta, "head_i8", "meta");
        add_int8_rows("output.weight", "head_i8", 0, num(h, "out", "head_i8"), num(h, "in", "head_i8"),
            (uint64_t) num(h, "scales_offset", "head_i8"));

        // dense (by dense.index), dense_i8 and hc_fp8, in the index's order
        const Json & i8 = member(member(meta, "dense_i8", "meta"), "tensors", "dense_i8");
        const Json & hc = member(member(meta, "hc_fp8", "meta"), "tensors", "hc_fp8");
        for (const std::string & ln : lines("dense.index")) {
            if (ln.empty() || ln[0] == '#') {
                continue;
            }
            const std::vector<std::string> r = split(ln);
            if (r.size() < 9) {
                fail(format("dense.index: short line '%s'", ln.c_str()));
            }
            const std::string & name = r[0];
            const std::string & kind = r[2];
            const std::string where = "dense.index " + name;
            const int64_t data_off = to_int(r[3], where);
            const int64_t n_bytes  = to_int(r[4], where);
            const int64_t ne0      = to_int(r[7], where);
            const int64_t ne1      = to_int(r[8], where);
            if (kind == "2" || kind == "4" || kind == "5") {
                const ggml_type type = kind == "2" ? GGML_TYPE_F32 : kind == "4" ? GGML_TYPE_BF16 : GGML_TYPE_F16;
                const std::vector<int64_t> ne = ne1 == 0 || ne1 == 1 ? std::vector<int64_t>{ne0} : std::vector<int64_t>{ne0, ne1};
                if ((int64_t) tensor_bytes(type, ne, where) != n_bytes) {
                    fail(format("%s: %lld bytes, %s takes %zu", where.c_str(), (long long) n_bytes, ggml_type_name(type),
                        tensor_bytes(type, ne, where)));
                }
                add_in_place(name, type, ne, "dense", (uint64_t) data_off);
            } else if (kind == "0") {
                if (name == "token_embd.weight" || name == "output.weight") {
                    continue; // the gguf section and head_i8
                }
                const Json * t = i8.get(name);
                if (t == nullptr) {
                    fail(format("%s has no data and is not in dense_i8", where.c_str()));
                }
                const std::string wi = "dense_i8." + name;
                if (num(*t, "in", wi) != ne0 || num(*t, "out", wi) != ne1) {
                    fail(format("%s: %lld x %lld, the index says %lld x %lld", wi.c_str(), (long long) num(*t, "in", wi),
                        (long long) num(*t, "out", wi), (long long) ne0, (long long) ne1));
                }
                add_int8_rows(name, "dense_i8", (uint64_t) num(*t, "offset", wi), ne1, ne0,
                    (uint64_t) num(*t, "scales_offset", wi));
            } else {
                fail(format("%s: kind %s is not known to this build", where.c_str(), kind.c_str()));
            }
        }
        for (const auto & [name, rec] : hc.members) {
            if (name.compare(0, 4, "mtp.") == 0) {
                continue;
            }
            add_fp8_rows(name, rec);
        }

        plan_experts();
        if (has_mtp) {
            plan_mtp();
        }
    }

    void plan_experts() {
        const std::vector<std::string> ls = lines("experts.layout");
        const std::string want = format("n_expert %lld", (long long) n_expert);
        if (ls.empty() || ls[0].compare(0, 12, "# experts v6") != 0 || ls[0].find(want) == std::string::npos) {
            fail(format("experts.layout: '%s' (this build reads v6 NVFP4 layouts of %lld experts)",
                ls.empty() ? "" : ls[0].c_str(), (long long) n_expert));
        }
        const int64_t h = n_embd, ff = n_ff_exp, ne = n_expert;
        const size_t gate_b = mul_size(row_bytes(GGML_TYPE_NVFP4, h, "experts"), ff, "experts");
        const size_t down_b = mul_size(row_bytes(GGML_TYPE_NVFP4, ff, "experts"), h, "experts");
        mul_size(gate_b, 4, "experts"); // each below a quarter of SIZE_MAX: the blob sum cannot wrap
        mul_size(down_b, 4, "experts");
        const size_t blob   = 2*gate_b + down_b + kNvfp4Tail;
        mul_size(blob, ne, "experts"); // the expert offsets below
        for (size_t i = 1; i < ls.size(); ++i) {
            if (blank(ls[i])) {
                continue;
            }
            const std::vector<std::string> r = split(ls[i]);
            if (r.size() != 5) {
                fail(format("experts.layout: bad line '%s'", ls[i].c_str()));
            }
            const int64_t layer = to_int(r[0], "experts.layout");
            const int64_t gt    = to_int(r[1], "experts.layout");
            const int64_t dt    = to_int(r[2], "experts.layout");
            const int64_t off   = to_int(r[3], "experts.layout");
            const int64_t nb    = to_int(r[4], "experts.layout");
            if (gt != GGML_TYPE_NVFP4 || dt != GGML_TYPE_NVFP4 || (size_t) nb != blob) {
                fail(format("experts.layout layer %lld: types %lld/%lld, blob %lld (expected NVFP4 %d/%d, %zu)",
                    (long long) layer, (long long) gt, (long long) dt, (long long) nb, (int) GGML_TYPE_NVFP4,
                    (int) GGML_TYPE_NVFP4, blob));
            }
            const size_t base = at("experts", (uint64_t) off, (uint64_t) blob*ne);

            const struct { const char * role; size_t lo; std::vector<int64_t> shape; } roles[] = {
                {"gate", 0,        {h, ff, ne}},
                {"up",   gate_b,   {h, ff, ne}},
                {"down", 2*gate_b, {ff, h, ne}},
            };
            for (const auto & ro : roles) {
                llama_basalt_tensor & t = add(format("blk.%lld.ffn_%s_exps.weight", (long long) layer, ro.role), GGML_TYPE_NVFP4, ro.shape);
                t.offs = base + ro.lo;
                t.nb2  = blob;
            }
            for (int k = 0; k < 3; ++k) {
                const std::string name = format("blk.%lld.ffn_%s_exps.scale", (long long) layer, roles[k].role);
                const std::string where = name;
                add_derived(name, GGML_TYPE_F32, {ne}, [base, blob, ne, k, where](const uint8_t * pack, uint8_t * dst) {
                    for (int64_t e = 0; e < ne; ++e) {
                        const uint8_t * tail = pack + base + (size_t) e*blob + blob - kNvfp4Tail;
                        float last;
                        std::memcpy(&last, tail + 12, 4);
                        if (last != 0.0f) {
                            throw std::runtime_error(format("%s: the tail of expert %lld does not end in 0", where.c_str(), (long long) e));
                        }
                        std::memcpy(dst + 4*e, tail + 4*k, 4);
                    }
                });
            }
        }
    }

    struct mtp_entry {
        std::string kind;
        int64_t rows, cols;
        uint64_t off, nb;
    };

    void plan_mtp() {
        const Json & meta = file.meta();
        const int64_t L = n_layer;
        const std::string blk = format("blk.%lld.", (long long) L);

        std::map<std::string, mtp_entry> idx;
        for (const std::string & ln : lines("mtp/dense.index")) {
            if (blank(ln)) {
                continue;
            }
            const std::vector<std::string> r = split(ln);
            if (r.size() != 6) {
                fail(format("mtp/dense.index: bad line '%s'", ln.c_str()));
            }
            const std::string where = "mtp/dense.index " + r[0];
            idx[r[0]] = { r[1], to_int(r[2], where), to_int(r[3], where), (uint64_t) to_int(r[4], where), (uint64_t) to_int(r[5], where) };
        }
        for (const auto & [name, e] : idx) {
            if (mtp_names().count(name) == 0) {
                fail(format("mtp/dense has a tensor this build does not place: %s", name.c_str()));
            }
        }
        for (const auto & [name, e] : idx) {
            const std::string & dst = mtp_names().at(name);
            if (dst.empty()) {
                continue;
            }
            const ggml_type type = e.kind == "f32" ? GGML_TYPE_F32 : e.kind == "bf16" ? GGML_TYPE_BF16 :
                                   e.kind == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_COUNT;
            if (type == GGML_TYPE_COUNT) {
                fail(format("mtp/dense %s: kind %s is not known to this build", name.c_str(), e.kind.c_str()));
            }
            const std::vector<int64_t> ne = e.rows == 1 ? std::vector<int64_t>{e.cols} : std::vector<int64_t>{e.cols, e.rows};
            if (tensor_bytes(type, ne, name) != e.nb) {
                fail(format("mtp/dense %s: %llu bytes, %s takes %zu", name.c_str(), (unsigned long long) e.nb,
                    ggml_type_name(type), tensor_bytes(type, ne, name)));
            }
            add_in_place(blk + dst, type, ne, "mtp/dense", e.off);
        }

        // eh_proj: [fc_embedding | fc_hidden] along the input, row by row
        const auto need = [&](const char * name) -> const mtp_entry & {
            const auto it = idx.find(name);
            if (it == idx.end()) {
                fail(format("mtp/dense has no %s", name));
            }
            return it->second;
        };
        const mtp_entry & fe = need("fc_embedding.weight");
        const mtp_entry & fh = need("fc_hidden.weight");
        if (fe.kind != "q8_0" || fh.kind != "q8_0" || fe.rows != fh.rows) {
            fail("fc_embedding / fc_hidden are not Q8_0 of equal rows");
        }
        {
            const size_t rbe = row_bytes(GGML_TYPE_Q8_0, fe.cols, "fc_embedding");
            const size_t rbh = row_bytes(GGML_TYPE_Q8_0, fh.cols, "fc_hidden");
            const int64_t rows = fe.rows;
            const size_t e_abs = at("mtp/dense", fe.off, (uint64_t) rows*rbe);
            const size_t h_abs = at("mtp/dense", fh.off, (uint64_t) rows*rbh);
            add_derived(blk + "nextn.eh_proj.weight", GGML_TYPE_Q8_0, {fe.cols + fh.cols, rows},
                [e_abs, h_abs, rbe, rbh, rows](const uint8_t * pack, uint8_t * dst) {
                    for (int64_t r = 0; r < rows; ++r) {
                        std::memcpy(dst + r*(rbe + rbh),       pack + e_abs + r*rbe, rbe);
                        std::memcpy(dst + r*(rbe + rbh) + rbe, pack + h_abs + r*rbh, rbh);
                    }
                });
        }

        // the indexer's fused projection: q rows, then k rows
        const int64_t n_q = kv_int(arch + ".attention.indexer.head_count") * kv_int(arch + ".attention.indexer.key_length");
        const mtp_entry & qk = need("self_attn.indexer.index_qk_proj.weight");
        if (qk.kind != "q8_0") {
            fail("index_qk_proj is not Q8_0");
        }
        const size_t rb = row_bytes(GGML_TYPE_Q8_0, qk.cols, "index_qk_proj");
        add_in_place(blk + "indexer.q_proj.weight", GGML_TYPE_Q8_0, {qk.cols, n_q}, "mtp/dense", qk.off);
        add_in_place(blk + "indexer.k_proj.weight", GGML_TYPE_Q8_0, {qk.cols, qk.rows - n_q}, "mtp/dense", qk.off + (uint64_t) n_q*rb);

        // the MTP block's hyper-connection matrices
        const Json & hc = member(member(meta, "hc_fp8", "meta"), "tensors", "hc_fp8");
        for (const auto & [src, dst] : mtp_hc_names()) {
            const Json * rec = hc.get(src);
            if (rec == nullptr) {
                fail(format("hc_fp8 has no %s", src.c_str()));
            }
            add_fp8_rows(blk + dst, *rec);
        }

        // experts: Q2_0 code and scale planes -> 18-byte blocks, the interleaved gate/up rows split
        {
            const int64_t h = n_embd, ff = n_ff_exp, ne = n_expert;
            if (h % (int64_t) kQ2Block != 0 || ff % (int64_t) kQ2Block != 0) {
                fail("the MTP experts are not whole Q2_0 blocks");
            }
            const size_t nbk_h = (size_t) h / kQ2Block, nbk_f = (size_t) ff / kQ2Block;
            const size_t per   = 3*((size_t) h*ff*kQ2Bytes/kQ2Block);
            const ModelFile::Section & s = section("mtp/experts");
            if (s.bytes != per*ne) {
                fail(format("mtp/experts: %llu bytes, %lld experts of %zu expected", (unsigned long long) s.bytes, (long long) ne, per));
            }
            const size_t base = (size_t) s.offset;
            const size_t gu_codes = 0;
            const size_t dn_codes = gu_codes + 2*(size_t) ff*nbk_h*16;
            const size_t gu_d     = dn_codes + (size_t) h*nbk_f*16;
            const size_t dn_d     = gu_d     + 2*(size_t) ff*nbk_h*2;
            for (int role = 0; role < 3; ++role) {
                const char * rn = role == 0 ? "gate" : role == 1 ? "up" : "down";
                const std::vector<int64_t> shape = role < 2 ? std::vector<int64_t>{h, ff, ne} : std::vector<int64_t>{ff, h, ne};
                add_derived(blk + format("ffn_%s_exps.weight", rn), GGML_TYPE_Q2_0, shape,
                    [=](const uint8_t * pack, uint8_t * dst) {
                        for (int64_t e = 0; e < ne; ++e) {
                            const uint8_t * b = pack + base + (size_t) e*per;
                            if (role < 2) {
                                for (int64_t i = 0; i < ff; ++i) {
                                    const size_t row = 2*(size_t) i + (size_t) role; // gate: even rows, up: odd rows
                                    for (size_t k = 0; k < nbk_h; ++k) {
                                        uint8_t * blk_out = dst + (((size_t) e*ff + i)*nbk_h + k)*kQ2Bytes;
                                        std::memcpy(blk_out,     b + gu_d     + (row*nbk_h + k)*2,  2);
                                        std::memcpy(blk_out + 2, b + gu_codes + (row*nbk_h + k)*16, 16);
                                    }
                                }
                            } else {
                                for (int64_t r = 0; r < h; ++r) {
                                    for (size_t k = 0; k < nbk_f; ++k) {
                                        uint8_t * blk_out = dst + (((size_t) e*h + r)*nbk_f + k)*kQ2Bytes;
                                        std::memcpy(blk_out,     b + dn_d     + ((size_t) r*nbk_f + k)*2,  2);
                                        std::memcpy(blk_out + 2, b + dn_codes + ((size_t) r*nbk_f + k)*16, 16);
                                    }
                                }
                            }
                        }
                    });
            }
        }

        // the draft head: the output head's rows of the draft vocabulary
        if (file.find("mtp/draft_vocab") != nullptr) {
            const int64_t K = add_draft_head(blk + "nextn.draft_head.weight", blk + "nextn.draft_head.scale");
            add_in_place(blk + "nextn.draft_head_ids.weight", GGML_TYPE_I32, {K}, "mtp/draft_vocab", 0);
        }
    }

    // the output head's rows of the draft vocabulary (mtp/draft_vocab) as Q8_0 rows of block scale 1, and their FP32
    // row scales: the draft head of the MTP block and of the DFlash 2 drafter. Returns the vocabulary's size.
    int64_t add_draft_head(const std::string & w_name, const std::string & s_name) {
        const std::vector<uint8_t> raw = read("mtp/draft_vocab");
        const Json & hd = member(file.meta(), "head_i8", "meta");
        const int64_t n_in  = num(hd, "in", "head_i8");
        const int64_t n_out = num(hd, "out", "head_i8");
        if (raw.size() % 4 != 0 || raw.empty()) {
            fail("mtp/draft_vocab is not a list of int32 ids");
        }
        const int64_t K = (int64_t) raw.size() / 4;
        std::unordered_set<int32_t> seen;
        for (int64_t k = 0; k < K; ++k) {
            int32_t id;
            std::memcpy(&id, raw.data() + 4*k, 4);
            if (id < 0 || id >= n_out || !seen.insert(id).second) {
                fail("mtp/draft_vocab: ids repeat or fall outside the vocabulary");
            }
        }
        const size_t ids_abs    = at("mtp/draft_vocab", 0, raw.size());
        const size_t codes_abs  = at("head_i8", 0, (uint64_t) n_out*n_in);
        const size_t scales_abs = at("head_i8", (uint64_t) num(hd, "scales_offset", "head_i8"), 4*(uint64_t) n_out);
        add_derived(w_name, GGML_TYPE_Q8_0, {n_in, K},
            [ids_abs, codes_abs, K, n_in](const uint8_t * pack, uint8_t * dst) {
                const size_t row = (size_t) n_in/kQ8Block*kQ8Bytes;
                for (int64_t k = 0; k < K; ++k) {
                    int32_t id;
                    std::memcpy(&id, pack + ids_abs + 4*k, 4);
                    int8_rows_to_q8_0((const int8_t *) (pack + codes_abs) + (size_t) id*n_in, 1, (size_t) n_in, dst + k*row);
                }
            });
        add_derived(s_name, GGML_TYPE_F32, {K},
            [ids_abs, scales_abs, K](const uint8_t * pack, uint8_t * dst) {
                for (int64_t k = 0; k < K; ++k) {
                    int32_t id;
                    std::memcpy(&id, pack + ids_abs + 4*k, 4);
                    std::memcpy(dst + 4*k, pack + scales_abs + 4*(size_t) id, 4);
                }
            });
        return K;
    }

    // ---- the DFlash 2 block drafter ("PACK#dflash2"): the dflash2 section and the head's rows of the draft vocabulary,
    // as the dflash model the drafter's converted GGUF holds (the same tensors, types and keys)

    // a dflash2 section name -> the dflash model's; widen: BF16 in the pack, F32 in the model (the norms, the conv bases)
    static bool dflash2_name(const std::string & pn, int64_t n_dl, std::string & gn, bool & widen) {
        static const std::map<std::string, std::pair<const char *, bool>> top = {
            {"candidate_selector.hidden_projection.weight", {"selector_hidden.weight",      false}},
            {"candidate_selector.predecessor_codebook",     {"selector_predecessor.weight", false}},
            {"candidate_selector.successor_codebook",       {"selector_successor.weight",   false}},
            {"fc.weight",                                   {"fc.weight",                   false}},
            {"hidden_norm.weight",                          {"enc.output_norm.weight",      true}},
            {"norm.weight",                                 {"output_norm.weight",          true}},
        };
        static const std::map<std::string, std::pair<const char *, bool>> per_layer = {
            {"attention_conv.base_kernel",              {"attn_conv_base",        true}},
            {"attention_conv.kernel_projection.weight", {"attn_conv_proj.weight", false}},
            {"input_layernorm.weight",                  {"attn_norm.weight",      true}},
            {"post_attention_layernorm.weight",         {"ffn_norm.weight",       true}},
            {"mlp.down_proj.weight",                    {"ffn_down.weight",       false}},
            {"mlp.gate_proj.weight",                    {"ffn_gate.weight",       false}},
            {"mlp.up_proj.weight",                      {"ffn_up.weight",         false}},
            {"mlp_conv.base_kernel",                    {"ffn_conv_base",         true}},
            {"mlp_conv.kernel_projection.weight",       {"ffn_conv_proj.weight",  false}},
            {"self_attn.k_norm.weight",                 {"attn_k_norm.weight",    true}},
            {"self_attn.q_norm.weight",                 {"attn_q_norm.weight",    true}},
            {"self_attn.k_proj.weight",                 {"attn_k.weight",         false}},
            {"self_attn.v_proj.weight",                 {"attn_v.weight",         false}},
            {"self_attn.q_proj.weight",                 {"attn_q.weight",         false}},
            {"self_attn.o_proj.weight",                 {"attn_output.weight",    false}},
        };
        if (const auto it = top.find(pn); it != top.end()) {
            gn    = it->second.first;
            widen = it->second.second;
            return true;
        }
        const std::string pre = "layers.";
        if (pn.compare(0, pre.size(), pre) != 0) {
            return false;
        }
        const size_t dot = pn.find('.', pre.size());
        if (dot == std::string::npos || dot == pre.size()) {
            return false;
        }
        const std::string l = pn.substr(pre.size(), dot - pre.size());
        if (!std::all_of(l.begin(), l.end(), [](char c) { return c >= '0' && c <= '9'; }) || l.size() > 4 ||
                std::stoll(l) >= n_dl) {
            return false;
        }
        const auto it = per_layer.find(pn.substr(dot + 1));
        if (it == per_layer.end()) {
            return false;
        }
        gn    = "blk." + l + "." + it->second.first;
        widen = it->second.second;
        return true;
    }

    void plan_dflash2() {
        const Json & d = member(file.meta(), "dflash2", "meta");
        const Json & fmt = member(d, "format", "dflash2");
        if (!fmt.is_string() || fmt.s != "tensors") {
            fail(format("meta.dflash2.format is '%s'; this build reads the 'tensors' format", fmt.s.c_str()));
        }
        const int64_t n_dl = num(d, "layers", "dflash2");
        const Json & ts = member(d, "tensors", "dflash2");
        if (!ts.is_object()) {
            fail("meta.dflash2.tensors is not an object");
        }
        for (const auto & [pn, t] : ts.members) {
            const std::string where = "dflash2.tensors." + pn;
            std::string gn;
            bool widen = false;
            if (!dflash2_name(pn, n_dl, gn, widen)) {
                fail(format("%s: a tensor this build does not place", where.c_str()));
            }
            const Json & type_name = member(t, "type", where);
            const ggml_type type = type_name.is_string() ? type_of(type_name.s) : GGML_TYPE_COUNT;
            if (type == GGML_TYPE_COUNT) {
                fail(format("%s: type '%s' is not known to this build", where.c_str(), type_name.s.c_str()));
            }
            const Json & shape = member(t, "shape", where);
            if (!shape.is_array() || shape.items.empty() || shape.items.size() != shape.count) {
                fail(format("%s: bad shape", where.c_str()));
            }
            std::vector<int64_t> ne; // the torch shape reversed
            for (auto it = shape.items.rbegin(); it != shape.items.rend(); ++it) {
                ne.push_back(num(*it, where + ".shape"));
            }
            const uint64_t off = (uint64_t) num(t, "offset", where);
            if ((int64_t) tensor_bytes(type, ne, where) != num(t, "bytes", where)) {
                fail(format("%s: %lld bytes, %s takes %zu", where.c_str(), (long long) num(t, "bytes", where),
                    ggml_type_name(type), tensor_bytes(type, ne, where)));
            }
            if (!widen) {
                add_in_place(gn, type, ne, "dflash2", off);
                continue;
            }
            if (type != GGML_TYPE_BF16) {
                fail(format("%s: %s, this build widens BF16 to F32 here", where.c_str(), ggml_type_name(type)));
            }
            const size_t n   = tensor_bytes(type, ne, where) / 2;
            const size_t abs = at("dflash2", off, 2*(uint64_t) n);
            add_derived(gn, GGML_TYPE_F32, ne, [abs, n](const uint8_t * pack, uint8_t * dst) {
                for (size_t i = 0; i < n; ++i) {
                    uint16_t h;
                    std::memcpy(&h, pack + abs + 2*i, 2);
                    const uint32_t w = (uint32_t) h << 16;
                    std::memcpy(dst + 4*i, &w, 4);
                }
            });
        }

        // the head: the target's int8 rows of the draft vocabulary, and d2t, the vocabulary's ids as I64
        const int64_t K = add_draft_head("output.weight", "output.scale");
        const size_t ids_abs = at("mtp/draft_vocab", 0, 4*(uint64_t) K);
        add_derived("d2t", GGML_TYPE_I64, {K}, [ids_abs, K](const uint8_t * pack, uint8_t * dst) {
            for (int64_t k = 0; k < K; ++k) {
                int32_t id;
                std::memcpy(&id, pack + ids_abs + 4*k, 4);
                const int64_t v = id;
                std::memcpy(dst + 8*k, &v, 8);
            }
        });
    }

    // meta.name, else the file's stem
    std::string pack_name() const {
        const Json * mn = file.meta().get("name");
        if (mn != nullptr && mn->is_string()) {
            return mn->s;
        }
        std::string stem = path.substr(path.find_last_of("/\\") + 1);
        const size_t dot = stem.rfind(".basalt");
        return dot == std::string::npos ? stem : stem.substr(0, dot);
    }

    static Json j_int(int64_t v) {
        Json j;
        j.type = Json::Type::Int;
        j.neg  = v < 0;
        j.u    = (uint64_t) (v < 0 ? -v : v);
        return j;
    }

    static Json j_float(double v) {
        Json j;
        j.type = Json::Type::Float;
        j.f    = v;
        return j;
    }

    static Json j_bool(bool v) {
        Json j;
        j.type = Json::Type::Bool;
        j.b    = v;
        return j;
    }

    static Json j_str(const std::string & v) {
        Json j;
        j.type = Json::Type::String;
        j.s    = v;
        return j;
    }

    static Json j_arr(std::vector<Json> items) {
        Json j;
        j.type  = Json::Type::Array;
        j.count = items.size();
        j.items = std::move(items);
        return j;
    }

    // the drafter's KV: the dflash keys from meta.dflash2 (the target layers one later: Basalt taps layer L's output
    // as layer L + 1's block input, the fork names the layer whose input it reads), the target's tokenizer keys and the
    // mask token
    void write_kv_dflash2(gguf_context * ctx) {
        const Json & d = member(file.meta(), "dflash2", "meta");
        const std::string w = "dflash2";
        std::map<std::string, Json> kv;
        for (const auto & [key, v] : gguf_kv().members) {
            if (key.compare(0, 10, "tokenizer.") == 0 || key == "general.type" || key == "general.quantization_version") {
                kv[key] = v;
            }
        }
        const int64_t n_dl     = num(d, "layers", w);
        const int64_t head_dim = num(d, "head_dim", w);
        const int64_t n_embd_t = kv_int(arch + ".embedding_length");
        int64_t conv_kernel = 0;
        {
            const Json & bk = member(member(member(d, "tensors", w), "layers.0.attention_conv.base_kernel", w + ".tensors"),
                "shape", w + ".tensors.layers.0.attention_conv.base_kernel");
            if (!bk.is_array() || bk.items.size() != 3) {
                fail("dflash2: the conv base kernel is not [side, kernel, n_embd]");
            }
            conv_kernel = num(bk.items[1], "dflash2 conv kernel");
            if (num(bk.items[2], "dflash2 conv n_embd") != n_embd_t) {
                fail(format("dflash2: the drafter's width is not the target's %lld", (long long) n_embd_t));
            }
        }
        const Json & tl = member(d, "target_layers", w);
        if (!tl.is_array() || tl.items.empty() || tl.items.size() != tl.count) {
            fail("dflash2: target_layers is not a list");
        }
        std::vector<Json> taps;
        for (const Json & x : tl.items) {
            const int64_t l = num(x, "dflash2.target_layers");
            if (l < 0 || l + 1 >= n_layer) {
                fail(format("dflash2: target layer %lld lies outside the target's %lld layers", (long long) l, (long long) n_layer));
            }
            taps.push_back(j_int(l + 1));
        }
        const std::string a = "dflash.";
        kv["general.architecture"]                   = j_str("dflash");
        kv["general.file_type"]                      = j_int(LLAMA_FTYPE_MOSTLY_Q8_0);
        kv["general.name"]                           = j_str(pack_name() + " DFlash2");
        kv[a + "block_count"]                        = j_int(n_dl);
        kv[a + "context_length"]                     = j_int(kv_int(arch + ".context_length"));
        kv[a + "embedding_length"]                   = j_int(n_embd_t);
        kv[a + "feed_forward_length"]                = j_int(num(d, "ff", w));
        kv[a + "attention.head_count"]               = j_int(num(d, "heads", w));
        kv[a + "attention.head_count_kv"]            = j_int(num(d, "kv_heads", w));
        kv[a + "rope.freq_base"]                     = j_float(member(d, "rope_theta", w).num());
        kv[a + "attention.layer_norm_rms_epsilon"]   = j_float(member(d, "eps", w).num());
        kv[a + "attention.key_length"]               = j_int(head_dim);
        kv[a + "attention.value_length"]             = j_int(head_dim);
        kv[a + "rope.dimension_count"]               = j_int(head_dim);
        kv[a + "block_size"]                         = j_int(num(d, "block", w));
        kv[a + "conv_kernel_size"]                   = j_int(conv_kernel);
        kv[a + "conv_group_size"]                    = j_int(num(d, "conv_group", w));
        kv[a + "selector_rank"]                      = j_int(num(d, "rank", w));
        kv[a + "selector_top_k"]                     = j_int(num(d, "top_k", w));
        kv[a + "logit_scale"]                        = j_float(1.0);
        kv[a + "target_layers"]                      = j_arr(taps);
        kv[a + "attention.sliding_window"]           = j_int(num(d, "window", w));
        kv[a + "attention.sliding_window_pattern"]   = j_arr(std::vector<Json>((size_t) n_dl, j_bool(true)));
        kv[a + "attention.causal"]                   = j_bool(member(d, "causal", w).b);
        kv[a + "rope.dimension_sections"]            = j_arr({j_int(head_dim/2), j_int(0), j_int(0), j_int(0)});
        kv[a + "tap_block_input"]                    = j_bool(true);
        kv["tokenizer.ggml.mask_token_id"]           = j_int(num(d, "mask_token_id", w));
        // the drafter takes no chat template (the target's server does)
        view.has_chat_template = true;

        for (const auto & [key, v] : kv) {
            set_kv(ctx, key, v);
        }
        gguf_set_val_str(ctx, "basalt.source_pack", path.substr(path.find_last_of("/\\") + 1).c_str());
        gguf_set_val_str(ctx, "basalt.loader", "native .basalt load (llama-basalt.cpp), the DFlash 2 drafter");
    }

    // ---- the KV (basalt_to_gguf.py write_kv, with kv_type_of)

    void set_kv(gguf_context * ctx, const std::string & key, const Json & v) {
        const char * k = key.c_str();
        const auto ends_with = [&](const char * suffix) {
            const size_t n = std::strlen(suffix);
            return key.size() >= n && key.compare(key.size() - n, n, suffix) == 0;
        };

        // the types the converter kept from its donor GGUF (those of llama.cpp's GGUF writer) where kv_type_of differs
        if (key == "general.sampling.top_k" && v.type == Json::Type::Int) {
            gguf_set_val_i32(ctx, k, (int32_t) v.i64());
            return;
        }
        if ((ends_with(".ple.head_offsets") || ends_with(".ple.head_vocab_sizes")) && v.is_array()) {
            std::vector<uint64_t> vals;
            for (const Json & x : v.items) {
                if (x.type != Json::Type::Int || x.neg) {
                    fail(format("gguf_kv %s: not a list of unsigned integers", k));
                }
                vals.push_back(x.u);
            }
            gguf_set_arr_data(ctx, k, GGUF_TYPE_UINT64, vals.data(), vals.size());
            return;
        }

        switch (v.type) {
            case Json::Type::Bool:
                gguf_set_val_bool(ctx, k, v.b);
                return;
            case Json::Type::Int:
                if (!v.neg) {
                    if (v.u < (uint64_t(1) << 32)) {
                        gguf_set_val_u32(ctx, k, (uint32_t) v.u);
                    } else {
                        gguf_set_val_u64(ctx, k, v.u);
                    }
                } else {
                    if (v.u <= (uint64_t(1) << 31)) {
                        gguf_set_val_i32(ctx, k, (int32_t) -(int64_t) v.u);
                    } else {
                        gguf_set_val_i64(ctx, k, v.i64());
                    }
                }
                return;
            case Json::Type::Float:
                gguf_set_val_f32(ctx, k, (float) v.f);
                return;
            case Json::Type::String:
                gguf_set_val_str(ctx, k, v.s.c_str());
                return;
            case Json::Type::Array: {
                if (v.items.empty()) {
                    fail(format("gguf_kv %s: an empty array", k));
                }
                if (v.items.size() != v.count) {
                    fail(format("gguf_kv %s: the array was not read whole", k));
                }
                const auto all = [&](auto pred) { return std::all_of(v.items.begin(), v.items.end(), pred); };
                if (all([](const Json & x) { return x.type == Json::Type::Bool; })) {
                    std::vector<int8_t> vals;
                    for (const Json & x : v.items) {
                        vals.push_back(x.b ? 1 : 0);
                    }
                    gguf_set_arr_data(ctx, k, GGUF_TYPE_BOOL, vals.data(), vals.size());
                    return;
                }
                if (all([](const Json & x) { return x.type == Json::Type::Int; })) {
                    bool big = false, neg = false;
                    for (const Json & x : v.items) {
                        big |= x.u >= (uint64_t(1) << 31);
                        neg |= x.neg;
                    }
                    if (big && neg) {
                        std::vector<int64_t> vals;
                        for (const Json & x : v.items) {
                            vals.push_back(x.i64());
                        }
                        gguf_set_arr_data(ctx, k, GGUF_TYPE_INT64, vals.data(), vals.size());
                    } else if (big) {
                        std::vector<uint64_t> vals;
                        for (const Json & x : v.items) {
                            vals.push_back(x.u);
                        }
                        gguf_set_arr_data(ctx, k, GGUF_TYPE_UINT64, vals.data(), vals.size());
                    } else {
                        std::vector<int32_t> vals;
                        for (const Json & x : v.items) {
                            vals.push_back((int32_t) x.i64());
                        }
                        gguf_set_arr_data(ctx, k, GGUF_TYPE_INT32, vals.data(), vals.size());
                    }
                    return;
                }
                if (all([](const Json & x) { return x.type == Json::Type::Int || x.type == Json::Type::Float; })) {
                    std::vector<float> vals;
                    for (const Json & x : v.items) {
                        vals.push_back((float) x.num());
                    }
                    gguf_set_arr_data(ctx, k, GGUF_TYPE_FLOAT32, vals.data(), vals.size());
                    return;
                }
                if (all([](const Json & x) { return x.type == Json::Type::String; })) {
                    std::vector<const char *> vals;
                    vals.reserve(v.items.size());
                    for (const Json & x : v.items) {
                        vals.push_back(x.s.c_str());
                    }
                    gguf_set_arr_str(ctx, k, vals.data(), vals.size());
                    return;
                }
                break;
            }
            default:
                break;
        }
        fail(format("gguf_kv %s: no GGUF type for this value", k));
    }

    void write_kv(gguf_context * ctx) {
        std::map<std::string, Json> kv = gguf_kv().members;
        if (has_mtp) {
            kv[arch + ".block_count"].u += 1;
            Json one;
            one.type = Json::Type::Int;
            one.u    = 1;
            kv[arch + ".nextn_predict_layers"] = one;

            Json & cr = kv[arch + ".attention.compress_ratios"];
            if (!cr.is_array() || (int64_t) cr.items.size() != n_layer || cr.count != cr.items.size()) {
                fail("compress_ratios does not have one entry per layer");
            }
            Json mx = cr.items[0];
            for (const Json & x : cr.items) {
                if (x.num() > mx.num()) {
                    mx = x;
                }
            }
            cr.items.push_back(mx);
            cr.count++;

            Json & rl = kv[arch + ".attention.recurrent_layers"];
            if (!rl.is_array()) {
                fail("recurrent_layers is not a list");
            }
            Json no;
            no.type = Json::Type::Bool;
            no.b    = false;
            rl.items.push_back(no);
            rl.count++;
        }
        {
            Json ft;
            ft.type = Json::Type::Int;
            ft.u    = LLAMA_FTYPE_MOSTLY_NVFP4;
            kv["general.file_type"] = ft;
        }
        kv["general.name"] = j_str(pack_name());
        view.has_chat_template = kv.count("tokenizer.chat_template") > 0;

        for (const auto & [key, v] : kv) {
            set_kv(ctx, key, v);
        }

        gguf_set_val_str(ctx, "basalt.source_pack", path.substr(path.find_last_of("/\\") + 1).c_str());
        gguf_set_val_str(ctx, "basalt.loader", "native .basalt load (llama-basalt.cpp)");

        // 8-bit activations for the NVFP4 experts (basalt_to_gguf.py without --allow-a4): on Blackwell the fork
        // otherwise quantizes their prefill activations to FP4, which on Swift cost a mean KLD of 0.055
        std::vector<const char *> names;
        for (const std::string & n : nvfp4_names) {
            names.push_back(n.c_str());
        }
        if (!names.empty()) {
            gguf_set_arr_str(ctx, "general.tensor_extra.name", names.data(), names.size());
            const std::vector<int8_t> no_a4(names.size(), 0);
            gguf_set_arr_data(ctx, "general.tensor_extra.prec_a4", GGUF_TYPE_BOOL, no_a4.data(), no_a4.size());
        }
    }

    // ---- the view

    void build() {
        std::string err;
        if (!file.open(path, err)) {
            throw std::runtime_error(err);
        }
        if (!file.load_meta(err, std::numeric_limits<size_t>::max())) {
            throw std::runtime_error(err);
        }
        used_sections.insert("meta");
        view.path      = path;
        view.pack_size = (size_t) file.file_bytes();

        const Json & kv = gguf_kv();
        const Json & a  = member(kv, "general.architecture", "gguf_kv");
        if (!a.is_string()) {
            fail("general.architecture is not a string");
        }
        arch = a.s;
        if (arch != "qwen4exp") {
            fail(format("the pack's architecture is %s; this build loads .basalt packs of qwen4exp", arch.c_str()));
        }
        n_layer  = kv_int(arch + ".block_count");
        n_expert = kv_int(arch + ".expert_count");
        n_embd   = kv_int(arch + ".embedding_length");
        n_ff_exp = kv_int(arch + ".expert_feed_forward_length");
        has_mtp  = file.find("mtp/dense") != nullptr;

        if (part == "dflash2") {
            plan_dflash2();
        } else {
            plan();
        }

        // the derived region: each tensor on its own pages
        size_t cur = 0;
        for (llama_basalt_tensor & t : view.tensors) {
            if (!t.derived) {
                continue;
            }
            cur    = GGML_PAD(cur, kDerivedAlign);
            t.offs = cur;
            cur   += ggml_row_size(t.type, t.ne[0])*(size_t) (t.ne[1]*t.ne[2]*t.ne[3]);
        }
        view.derived_size = std::max(GGML_PAD(cur, kDerivedAlign), kDerivedAlign);

        // the metadata: KV and tensor infos
        view.meta.reset(gguf_init_empty());
        if (part == "dflash2") {
            write_kv_dflash2(view.meta.get());
        } else {
            write_kv(view.meta.get());
        }
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(view.tensors.size() + 1),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        view.ctx_meta.reset(ggml_init(params));
        if (!view.ctx_meta) {
            fail("failed to create the tensor metadata context");
        }
        std::unordered_set<std::string> names;
        for (const llama_basalt_tensor & t : view.tensors) {
            if (!names.insert(t.name).second) {
                fail(format("tensor %s is placed twice", t.name.c_str()));
            }
            ggml_tensor * cur_t = ggml_new_tensor(view.ctx_meta.get(), t.type, t.n_dims, t.ne);
            ggml_set_name(cur_t, t.name.c_str());
            gguf_add_tensor(view.meta.get(), cur_t);
        }

        // the ranges of the pack no tensor reads: the header and the sections the plan did not use
        view.unused.emplace_back(0, (size_t) basalt::core::kHeaderBytes);
        for (const ModelFile::Section & s : file.sections()) {
            if (used_sections.count(s.name) == 0 && s.bytes > 0) {
                view.unused.emplace_back((size_t) s.offset, (size_t) (s.offset + s.bytes));
            }
        }
        // the meta section is only read here
        if (const ModelFile::Section * m = file.find("meta")) {
            view.unused.emplace_back((size_t) m->offset, (size_t) (m->offset + m->bytes));
        }
    }
};

} // namespace

bool llama_basalt_is_pack(const std::string & path) {
    FILE * f = ggml_fopen(split_part(path).first.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    char magic[sizeof(basalt::core::kModelMagic)] = {};
    const bool ok = std::fread(magic, 1, sizeof magic, f) == sizeof magic &&
        std::memcmp(magic, basalt::core::kModelMagic, sizeof magic) == 0;
    std::fclose(f);
    return ok;
}

llama_basalt_view llama_basalt_open(const std::string & path) {
    builder b;
    std::tie(b.path, b.part) = split_part(path);
    b.build();
    LLAMA_LOG_INFO("%s: %s%s: %zu tensors, %.2f MiB of them derived at load\n", __func__, b.path.c_str(),
        b.part.empty() ? "" : (", its " + b.part + " drafter").c_str(), b.view.tensors.size(),
        b.view.derived_size/1024.0/1024.0);
    return std::move(b.view);
}
