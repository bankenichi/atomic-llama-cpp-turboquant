// Glue (round B of the Basalt port, src/basalt/PORTED.md): elastic device memory for ggml-cuda's buffers, on Basalt's
// virtual memory functions (basalt/core/vmm.hpp, ported unchanged). Basalt keeps its KV pools (KvArena) and its expert
// cache (ExpertCache's segmented arena) in address ranges reserved whole and backed piece by piece, so the KV can take
// the cache's VRAM as a conversation grows and give it back, while every address stays the same (captured graphs and
// kernel arguments keep working). Here an elastic buffer is an ordinary CUDA buffer of ggml-cuda (same interface, so
// every op and the scheduler treat it as one) whose memory is such a range: nothing is backed until the caller maps
// it, and the caller unmaps what nothing reads any more. Written for the fork by an AI agent (Claude Opus 5.5).
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_cuda_elastic;

// the driver's allocation granularity on the device (every offset and size below is a multiple of it); 0 without the
// driver's virtual memory management (then no elastic buffer can be made)
size_t ggml_cuda_elastic_granularity(int device);

// reserves `bytes` (rounded up to the granularity) of address space on the device; nothing is backed; null on failure
ggml_cuda_elastic * ggml_cuda_elastic_new(int device, size_t bytes);
// unmaps everything (after the device is idle) and gives the address range back
void ggml_cuda_elastic_free(ggml_cuda_elastic * e);

void * ggml_cuda_elastic_base(const ggml_cuda_elastic * e);
size_t ggml_cuda_elastic_reserved(const ggml_cuda_elastic * e);
// the bytes backed now
size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic * e);

// backs [off, off + bytes) with one physical allocation (Basalt's vmm::map: one extent, as ElasticArray::ensure and
// KvArena::map make them) and zeroes it before any stream reads it; the range must be granule aligned and not overlap
// a mapping. False when the device has no memory for it (*oom set, nothing mapped) or the driver refused.
bool ggml_cuda_elastic_map(ggml_cuda_elastic * e, size_t off, size_t bytes, bool * oom);
// gives back every extent that lies wholly inside [off, off + bytes), after the device is idle (KvArena::unmap,
// ExpertCache::shrink); returns the bytes given back
size_t ggml_cuda_elastic_unmap(ggml_cuda_elastic * e, size_t off, size_t bytes);
// sets every backed byte to `value` (the buffer's clear)
void ggml_cuda_elastic_clear(ggml_cuda_elastic * e, uint8_t value);
