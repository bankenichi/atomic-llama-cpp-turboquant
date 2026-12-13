#include "llama-moe-profile.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

void llama_moe_profile::init(int32_t n_layer, int32_t n_expert) {
    this->n_layer  = n_layer;
    this->n_expert = n_expert;
    n_layer_file   = 0;
    weight.assign(n_layer, 0.0);
    p.assign((size_t) n_layer*n_expert, 0.0f);
}

const char * llama_moe_profile_kind_name(llama_moe_profile_kind kind) {
    switch (kind) {
        case LLAMA_MOE_PROFILE_LEARNED:        return "learned frequencies";
        case LLAMA_MOE_PROFILE_RANKING_BASALT: return "a ranking (Basalt v1)";
        case LLAMA_MOE_PROFILE_RANKING_STRATA: return "a ranking (Strata STRP)";
        case LLAMA_MOE_PROFILE_LAYER_ORDER:    return "a ranking in layer order";
    }
    return "unknown";
}

llama_moe_profile_kind llama_moe_profile_parse(const std::vector<uint8_t> & buf, int32_t n_layer, int32_t n_expert, int32_t n_used,
        llama_moe_profile & out) {
    auto u32 = [&](size_t off) {
        uint32_t v = 0;
        if (off + sizeof(v) <= buf.size()) {
            memcpy(&v, buf.data() + off, sizeof(v));
        }
        return v;
    };
    auto bad = [](const char * why) {
        return std::runtime_error(std::string("not a valid expert profile: ") + why);
    };
    if (n_layer <= 0 || n_expert <= 0 || n_expert > 65536) {
        throw std::invalid_argument("llama_moe_profile_parse: bad model shape");
    }

    out.init(n_layer, n_expert);

    if (buf.size() >= 16 && memcmp(buf.data(), "LMCP", 4) == 0) {
        const uint32_t version = u32(4);
        const uint32_t nl      = u32(8);
        const uint32_t ne      = u32(12);
        if (version != 1) {
            throw bad("unknown version");
        }
        if (nl == 0 || nl > LLAMA_MOE_PROFILE_MAX_LAYERS) {
            throw bad("an implausible number of layers");
        }
        if ((int64_t) ne != n_expert) {
            throw bad("made for another number of experts");
        }
        if (buf.size() != 16 + (size_t) nl*sizeof(double) + (size_t) nl*ne*sizeof(float)) {
            throw bad("truncated or too long");
        }
        const size_t off_p = 16 + (size_t) nl*sizeof(double);
        for (int32_t il = 0; il < std::min<int64_t>(n_layer, nl); ++il) {
            double w;
            memcpy(&w, buf.data() + 16 + il*sizeof(double), sizeof(double));
            if (!std::isfinite(w) || w < 0.0) {
                throw bad("a negative or non-finite weight");
            }
            out.weight[il] = std::min(w, LLAMA_MOE_PROFILE_MAX_WEIGHT);
            memcpy(out.p.data() + (size_t) il*ne, buf.data() + off_p + (size_t) il*ne*sizeof(float), ne*sizeof(float));
        }
        for (float & v : out.p) {
            if (!(v >= 0.0f && v <= 1.0f)) {
                throw bad("a share outside [0, 1]");
            }
        }
        out.n_layer_file = nl;
        return LLAMA_MOE_PROFILE_LEARNED;
    }

    // a ranking: Basalt's v1 (every expert of every layer) or Strata's STRP (the n most used); the rank tables that
    // follow the ranking in both are not needed
    const bool strp = buf.size() >= 24 && memcmp(buf.data(), "STRP", 4) == 0;
    if (!strp && !(buf.size() >= 20 && u32(0) == 1)) {
        throw bad("unknown format");
    }
    if (strp && u32(4) != 1) {
        throw bad("unknown STRP version");
    }
    const uint32_t nl  = strp ? u32(8)  : u32(4);
    const uint32_t ne  = strp ? u32(12) : u32(8);
    const uint32_t n   = strp ? u32(20) : u32(12);
    const size_t   off = strp ? 24 : 20;
    if (nl == 0 || nl > LLAMA_MOE_PROFILE_MAX_LAYERS) {
        throw bad("an implausible number of layers");
    }
    if ((int64_t) ne != n_expert) {
        throw bad("made for another number of experts");
    }
    const uint64_t n_all = (uint64_t) nl*ne;
    if (strp ? (n > n_all || buf.size() < off + 4*(size_t) n)
             : (n != n_all || u32(16) != n || buf.size() != off + 8*(size_t) n)) {
        throw bad("the ranking does not match its header");
    }
    std::vector<std::pair<uint16_t, uint16_t>> ranked(n);
    std::vector<uint8_t> seen(n_all, 0);
    for (uint32_t r = 0; r < n; ++r) {
        uint16_t le[2];
        memcpy(le, buf.data() + off + 4*(size_t) r, sizeof(le));
        if (le[0] >= nl || le[1] >= ne) {
            throw bad("an entry out of range");
        }
        if (seen[(size_t) le[0]*ne + le[1]]++) {
            throw bad("an expert ranked twice");
        }
        ranked[r] = { le[0], le[1] };
    }

    // layer 0's experts in order, then layer 1's, ...: a placeholder with no routing information (common/expert-
    // profile.h, is_layer_order); a partial ranking shorter than one layer is too short to tell
    bool layer_order = n >= ne;
    for (uint32_t r = 0; r < n && layer_order; ++r) {
        layer_order = ranked[r].first == r/ne && ranked[r].second == r%ne;
    }
    if (layer_order) {
        out = {};
        return LLAMA_MOE_PROFILE_LAYER_ORDER;
    }

    const double mean = (double) n_used/ne;
    for (uint32_t r = 0; r < n; ++r) {
        if (ranked[r].first < n_layer) {
            out.p[(size_t) ranked[r].first*ne + ranked[r].second] = (float) std::min(1.0, 2.0*mean*(1.0 - (r + 0.5)/(double) n_all));
        }
    }
    for (int32_t il = 0; il < std::min<int64_t>(n_layer, nl); ++il) {
        out.weight[il] = LLAMA_MOE_PROFILE_RANKING_WEIGHT;
    }
    out.n_layer_file = nl;
    return strp ? LLAMA_MOE_PROFILE_RANKING_STRATA : LLAMA_MOE_PROFILE_RANKING_BASALT;
}

void llama_moe_profile_merge(llama_moe_profile & prof, int32_t il, int64_t n_tokens, const int64_t * n_picked) {
    if (il < 0 || il >= prof.n_layer || n_tokens <= 0) {
        return;
    }
    const double w0 = prof.weight[il];
    const double w  = w0 + (double) n_tokens;
    for (int32_t e = 0; e < prof.n_expert; ++e) {
        float & v = prof.p[(size_t) il*prof.n_expert + e];
        v = (float) std::clamp((v*w0 + (double) n_picked[e])/w, 0.0, 1.0);
    }
    prof.weight[il] = std::min(w, LLAMA_MOE_PROFILE_MAX_WEIGHT);
}

std::vector<uint8_t> llama_moe_profile_serialize(const llama_moe_profile & prof) {
    std::vector<uint8_t> out(16 + prof.weight.size()*sizeof(double) + prof.p.size()*sizeof(float));
    const uint32_t hdr[3] = { 1, (uint32_t) prof.n_layer, (uint32_t) prof.n_expert };
    memcpy(out.data(), "LMCP", 4);
    memcpy(out.data() + 4, hdr, sizeof(hdr));
    memcpy(out.data() + 16, prof.weight.data(), prof.weight.size()*sizeof(double));
    memcpy(out.data() + 16 + prof.weight.size()*sizeof(double), prof.p.data(), prof.p.size()*sizeof(float));
    return out;
}
