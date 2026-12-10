#include "expert-profile.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <system_error>

bool common_expert_profile::is_layer_order() const {
    if (ranked.empty()) {
        return false;
    }
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (ranked[i].first != (int32_t) (i / n_expert) || ranked[i].second != (int32_t) (i % n_expert)) {
            return false;
        }
    }
    return true;
}

bool common_expert_profile_load(const std::string & path, common_expert_profile & out, std::string & err) {
    out = {};

    std::unique_ptr<FILE, int (*)(FILE *)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }

    // the file's size bounds what the header may ask for, before anything is allocated
    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        err = "cannot read the size of " + path;
        return false;
    }

    char     magic[4] = {};
    uint32_t hdr[5]   = {};
    if (std::fread(magic, 1, 4, f.get()) != 4 || std::fread(hdr, 4, 5, f.get()) != 5) {
        err = path + ": too short for a profile header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        err = path + ": not an expert profile (no STRP magic)";
        return false;
    }

    out.version  = hdr[0];
    out.n_layer  = hdr[1];
    out.n_expert = hdr[2];
    out.slots    = hdr[3];
    const uint32_t n_ranked = hdr[4];

    if (out.version != 1) {
        err = path + ": profile version " + std::to_string(out.version) + ", this reader takes version 1";
        return false;
    }
    if (out.n_layer == 0 || out.n_expert == 0 || out.n_layer > 65536 || out.n_expert > 65536) {
        err = path + ": implausible shape " + std::to_string(out.n_layer) + " x " + std::to_string(out.n_expert);
        return false;
    }
    const uint64_t n_pairs = (uint64_t) out.n_layer * out.n_expert;
    if (n_pairs > (1u << 22)) {
        // the rank table below is n_pairs entries: a bound before allocating it (the largest MoE models have < 64k pairs)
        err = path + ": " + std::to_string(n_pairs) + " (layer, expert) pairs, implausibly many";
        return false;
    }
    if (n_ranked > out.slots || n_ranked > n_pairs) {
        err = path + ": " + std::to_string(n_ranked) + " ranked pairs, more than the " + std::to_string(out.slots) +
              " slots or the " + std::to_string(n_pairs) + " pairs of the model";
        return false;
    }
    const uint64_t size_ranked = 24 + 4ull*n_ranked;
    if (file_size != size_ranked && file_size != size_ranked + 4ull*n_pairs) {
        err = path + ": " + std::to_string(file_size) + " bytes, a profile of this header has " + std::to_string(size_ranked) +
              " (no rank table) or " + std::to_string(size_ranked + 4ull*n_pairs);
        return false;
    }

    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, raw.size(), f.get()) != raw.size()) {
        err = path + ": the ranking is truncated";
        return false;
    }

    out.rank.assign((size_t) n_pairs, -1);
    out.ranked.reserve(n_ranked);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const uint32_t il = raw[2*i], e = raw[2*i + 1];
        if (il >= out.n_layer || e >= out.n_expert) {
            err = path + ": pair " + std::to_string(i) + " is (layer " + std::to_string(il) + ", expert " + std::to_string(e) + "), out of range";
            return false;
        }
        int32_t & r = out.rank[(size_t) il*out.n_expert + e];
        if (r >= 0) {
            err = path + ": (layer " + std::to_string(il) + ", expert " + std::to_string(e) + ") is ranked twice";
            return false;
        }
        r = (int32_t) i;
        out.ranked.emplace_back((int32_t) il, (int32_t) e);
    }

    // the rank table (make_profile.py writes it; Strata's own reader ignores it): all of it or nothing
    std::vector<int32_t> table((size_t) n_pairs);
    const size_t got = std::fread(table.data(), 4, table.size(), f.get());
    if (got == table.size()) {
        for (size_t k = 0; k < table.size(); ++k) {
            if (table[k] != out.rank[k]) {
                err = path + ": the rank table disagrees with the ranking at pair " + std::to_string(k);
                return false;
            }
        }
        out.has_table = true;
    } else if (got != 0) {
        err = path + ": the rank table is truncated";
        return false;
    }

    char extra;
    if (std::fread(&extra, 1, 1, f.get()) != 0) {
        err = path + ": data after the rank table";
        return false;
    }

    return true;
}

bool common_expert_profile_check(const common_expert_profile & prof, uint32_t n_layer, uint32_t n_expert, std::string & err) {
    if (prof.n_layer != n_layer || prof.n_expert != n_expert) {
        err = "the profile is for " + std::to_string(prof.n_layer) + " layers x " + std::to_string(prof.n_expert) +
              " experts, the model has " + std::to_string(n_layer) + " x " + std::to_string(n_expert);
        return false;
    }
    return true;
}
