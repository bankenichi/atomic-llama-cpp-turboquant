// Round B of the Basalt port: the arenas of llama-elastic.h (Basalt's KvArena, decode/kv_arena.cpp, and the segmented
// arena of core/expert_cache.cpp, Basalt v0.7.2, https://github.com/jesdga95/basalt, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, Copyright (c) 2026 Jesús Gulfo, MIT License, see licenses/LICENSE-basalt),
// rewritten as glue over the backend's elastic buffers. Kept apart from the manager (llama-elastic.cpp) so that
// tests/test-elastic-arena.cpp builds them on the CPU against a fake driver. Written for the fork by an AI agent
// (Claude Opus 5.5).

#include "llama-elastic.h"

#include <algorithm>
#include <map>
#include <mutex>

static std::string llama_elastic_mib(int64_t bytes) {
    return std::to_string(bytes >> 20);
}

//
// llama_elastic_api
//

const llama_elastic_api * llama_elastic_api::get(ggml_backend_buffer_type_t buft, size_t * gran) {
    if (gran != nullptr) {
        *gran = 0;
    }
    if (buft == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_dev_buffer_type(dev) != buft) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    static std::mutex mutex;
    static std::map<ggml_backend_reg_t, std::unique_ptr<llama_elastic_api>> apis;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = apis.find(reg);
    if (it == apis.end()) {
        auto a = std::make_unique<llama_elastic_api>();
        a->granularity = (decltype(a->granularity)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_elastic_granularity");
        a->alloc       = (decltype(a->alloc))       ggml_backend_reg_get_proc_address(reg, "ggml_backend_elastic_alloc");
        a->map         = (decltype(a->map))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_elastic_map");
        a->unmap       = (decltype(a->unmap))       ggml_backend_reg_get_proc_address(reg, "ggml_backend_elastic_unmap");
        a->mapped      = (decltype(a->mapped))      ggml_backend_reg_get_proc_address(reg, "ggml_backend_elastic_mapped");
        if (!a->granularity || !a->alloc || !a->map || !a->unmap || !a->mapped) {
            a.reset();
        }
        it = apis.emplace(reg, std::move(a)).first;
    }
    const llama_elastic_api * a = it->second.get();
    if (a == nullptr) {
        return nullptr;
    }
    const size_t g = a->granularity(buft);
    if (g == 0) {
        return nullptr;
    }
    if (gran != nullptr) {
        *gran = g;
    }
    return a;
}

//
// llama_kv_arena (Basalt's KvArena)
//

size_t llama_kv_arena::need(const array & a, int64_t cells) const {
    // Basalt's margin is 0 outside a ring
    const int64_t want = cells > 0 ? cells : 0;
    const int64_t p    = std::min<int64_t>(pages, (want + page_cells - 1)/page_cells);
    if (p == 0) {
        return 0;
    }
    return std::min(a.reserved, ((size_t) p*a.page_bytes + gran - 1)/gran*gran);
}

void llama_kv_arena::recount() {
    int64_t p = pages;
    for (const array & a : arrays) {
        p = std::min<int64_t>(p, (int64_t) (a.mapped()/a.page_bytes));
    }
    cells_ = std::max<int64_t>(p*page_cells, 0);
}

size_t llama_kv_arena::mapped_bytes() const {
    size_t b = 0;
    for (const array & a : arrays) {
        b += a.mapped();
    }
    return b;
}

size_t llama_kv_arena::bytes_for(int64_t cells) const {
    size_t b = 0;
    for (const array & a : arrays) {
        b += need(a, cells);
    }
    return b;
}

size_t llama_kv_arena::grow_bytes(int64_t cells) const {
    size_t b = 0;
    for (const array & a : arrays) {
        b += std::max(need(a, cells), a.mapped()) - a.mapped();
    }
    return b;
}

size_t llama_kv_arena::reserved_bytes() const {
    size_t b = 0;
    for (const array & a : arrays) {
        b += a.reserved;
    }
    return b;
}

bool llama_kv_arena::map(int64_t cells, std::string & err, bool * oom) {
    if (oom != nullptr) {
        *oom = false;
    }
    for (array & a : arrays) {
        const size_t want = need(a, cells);
        for (size_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            size_t end = want;
            const int64_t step = extent_cells > 0 ? std::max(extent_cells, page_cells) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step) {
                if (need(a, c) > at) {
                    end = std::min(end, need(a, c));
                    break;
                }
            }
            bool no_memory = false;
            if (!api->map(a.buf.get(), at, end - at, &no_memory)) {
                recount();
                if (oom != nullptr) {
                    *oom = no_memory;
                }
                err = "the driver has no VRAM for the KV pools (" + llama_elastic_mib((int64_t) (end - at)) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({ at, end - at });
        }
    }
    recount();
    return true;
}

bool llama_kv_arena::unmap(int64_t cells, std::string & err) {
    for (array & a : arrays) {
        const size_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().off >= want) {
            const extent x = a.extents.back();
            // the call waits for the device first
            if (api->unmap(a.buf.get(), x.off, x.bytes) != x.bytes) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            a.extents.pop_back();
        }
    }
    recount();
    return true;
}

//
// llama_elastic_arena (Basalt's segmented arena, mirrored)
//

void llama_elastic_arena::layout(int64_t front_slots, size_t head) {
    size_t rmax = 1;
    size_t rsum = 0;
    for (const bank & b : banks) {
        rmax  = std::max(rmax, b.row);
        rsum += b.row;
    }
    rsum = std::max<size_t>(rsum, 1);
    // a granule-sized segment: the slots of a granule in the largest bank, so its boundaries fall in different granules
    const int64_t gs = std::max<int64_t>(1, (int64_t) ((gran + rmax - 1)/rmax));
    const int64_t hs = std::max<int64_t>(gs, (int64_t) (head/rsum));
    front_slots = std::clamp<int64_t>(front_slots, 0, n_slots);
    seg_slot.assign(1, 0);
    int64_t s = 0;
    while (s < front_slots) {
        s = std::min(s + gs, front_slots);
        seg_slot.push_back(s);
    }
    // the head segments, laid from the end so that the last one is whole (it holds the rows past the slots)
    std::vector<int64_t> back;
    for (int64_t e = n_slots; e > s; e = std::max(s, e - hs)) {
        back.push_back(e);
    }
    for (auto it = back.rbegin(); it != back.rend(); ++it) {
        seg_slot.push_back(*it);
    }
    if (seg_slot.size() == 1) {
        seg_slot.push_back(n_slots); // no slots: one segment of the rows past them
    }
    first = n_seg();
}

size_t llama_elastic_arena::bank_at(size_t b, int64_t k) const {
    if (k >= n_seg()) {
        return banks[b].reserved;
    }
    return (size_t) seg_slot[k]*banks[b].row/gran*gran;
}

size_t llama_elastic_arena::seg_bytes(int64_t k) const {
    size_t n = 0;
    for (size_t b = 0; b < banks.size(); ++b) {
        n += bank_at(b, k + 1) - bank_at(b, k);
    }
    return n;
}

size_t llama_elastic_arena::after(int64_t k) const {
    size_t n = 0;
    for (size_t b = 0; b < banks.size(); ++b) {
        n += banks[b].reserved - bank_at(b, k + 1);
    }
    return n;
}

size_t llama_elastic_arena::mapped_bytes() const {
    if (first >= n_seg()) {
        return 0;
    }
    size_t n = 0;
    for (size_t b = 0; b < banks.size(); ++b) {
        n += banks[b].reserved - bank_at(b, first);
    }
    return n;
}

size_t llama_elastic_arena::full_bytes() const {
    size_t n = 0;
    for (const bank & b : banks) {
        n += b.reserved;
    }
    return n;
}

int64_t llama_elastic_arena::live() const {
    return first >= n_seg() ? 0 : n_slots - seg_slot[first];
}

int64_t llama_elastic_arena::slots_after_shrink(int64_t keep_bytes) const {
    // the segments kept are those with fewer than keep_bytes after them: a suffix [k0, n_seg)
    int64_t k0 = n_seg();
    while (k0 > 0 && (int64_t) after(k0 - 1) < keep_bytes) {
        --k0;
    }
    if (k0 <= first) {
        return live();
    }
    return k0 >= n_seg() ? 0 : n_slots - seg_slot[k0];
}

int64_t llama_elastic_arena::seg_start_below(int64_t pos) const {
    if (pos <= 0) {
        return -1;
    }
    for (int64_t k = first; k < n_seg(); ++k) {
        if ((int64_t) after(k) < pos) {
            return (int64_t) after(k);
        }
    }
    return -1;
}

bool llama_elastic_arena::shrink(int64_t keep_bytes, std::string & err) {
    int64_t k0 = n_seg();
    while (k0 > 0 && (int64_t) after(k0 - 1) < keep_bytes) {
        --k0;
    }
    for (int64_t k = first; k < k0; ++k) {
        for (size_t b = 0; b < banks.size(); ++b) {
            const size_t lo = bank_at(b, k);
            const size_t hi = bank_at(b, k + 1);
            // the call waits for the device first
            if (hi > lo && api->unmap(banks[b].buf, lo, hi - lo) != hi - lo) {
                err = "the driver refused to release an expert-cache segment";
                return false;
            }
        }
        first = k + 1;
    }
    return true;
}

bool llama_elastic_arena::grow(size_t want_bytes, std::string & err, bool * oom) {
    if (oom != nullptr) {
        *oom = false;
    }
    while (first > 0 && mapped_bytes() + seg_bytes(first - 1) <= want_bytes) {
        const int64_t k = first - 1;
        for (size_t b = 0; b < banks.size(); ++b) {
            const size_t lo = bank_at(b, k);
            const size_t hi = bank_at(b, k + 1);
            bool no_memory = false;
            if (hi > lo && !api->map(banks[b].buf, lo, hi - lo, &no_memory)) {
                // the banks mapped for this segment go back, so the mapped segments stay a suffix
                for (size_t c = 0; c < b; ++c) {
                    const size_t l = bank_at(c, k);
                    const size_t h = bank_at(c, k + 1);
                    if (h > l) {
                        api->unmap(banks[c].buf, l, h - l);
                    }
                }
                if (oom != nullptr) {
                    *oom = no_memory;
                }
                err = "the driver has no VRAM for another expert-cache segment";
                return false;
            }
        }
        first = k;
    }
    return true;
}

bool llama_elastic_arena::grow_slots(int64_t slots, std::string & err) {
    while (first > 0 && live() < slots) {
        if (!grow(mapped_bytes() + seg_bytes(first - 1), err)) {
            return false;
        }
    }
    return true;
}
