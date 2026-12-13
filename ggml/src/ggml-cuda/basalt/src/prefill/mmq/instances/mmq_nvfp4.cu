// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/prefill/mmq/instances/mmq_nvfp4.cu. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Basalt credits ggml and llama.cpp (https://github.com/ggml-org/ggml, MIT) for kernels adapted in src/prefill/mmq/; see licenses/THIRD_PARTY_LICENSES-basalt.
// Changes in this port: none.
// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for NVFP4 (Basalt's tile loader, llama.cpp's per-16-scale dot); the
// pattern of llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/template-instances.
// Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#include "../mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);
