#pragma once

// Batched tensor copies between device memory and pageable host memory through a page-locked staging buffer that the
// backend owns (fork addition, round K of the Basalt port, ledger row P13; Basalt has no counterpart: its engine has no
// context checkpoints). Written by an AI agent (Claude Opus 5.5).
//
// Why: ggml_cuda_get_tensor_n / ggml_cuda_set_tensor_n (batch-copy.cu) page-lock the whole host span with
// cudaHostRegister on every call and release it at the end. A server context checkpoint of a hybrid model copies about
// 60 recurrent-state tensors (2 MiB states, small conv histories) into a fresh host vector three times per prompt, and
// each registration of that ~63 MiB span costs about 7 ms. The staging buffer is page-locked once and reused: the
// device-to-host copies land in it in groups, and each group is copied on to its destination on the host while the
// next groups are still in flight; host-to-device copies go the other way, each DMA starting as soon as its bytes are
// staged. The host vectors themselves are never registered, so nothing depends on their lifetime.
//
// Off by default: GGML_CUDA_STAGED_COPY_MIB=N enables it with a staging buffer of at most N MiB per device; a payload
// larger than that, or an allocation that fails, takes batch-copy.cu's own path. Used only for copies without the
// mapped-memory kernel (fewer than its 128 small reads).

#include "ggml-backend.h"

#include <cstddef>

// Copies sizes[i] bytes between tensors[i] at offsets[i] and data[i] for every i, in order, on cudaStreamPerThread of
// the current device, and waits for them. Returns false, having copied nothing, when staging is off, the payload does
// not fit or the staging buffer cannot be allocated.
bool ggml_cuda_staged_copy_n(int device, bool to_host,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors, size_t payload_bytes);
