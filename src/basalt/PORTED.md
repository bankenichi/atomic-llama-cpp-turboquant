# Code ported from Basalt

Basalt (https://github.com/jesdga95/basalt) is an MIT-licensed inference engine by Jesús Gulfo; its licence is in
`licenses/LICENSE-basalt`. The fork takes Basalt's mechanisms into its own llama/ggml path, so other models use them
too. The files below are Basalt's code, carried over with their upstream paths under `src/basalt/`. Each one starts with
a provenance header that names the upstream file, the commit and the changes made. Glue that fits them into the fork
lives outside this directory and is written new.

Upstream: Basalt v0.7.2, commit `c696074aa19b348df8efcdf2ce5da31f3a61293e`.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/model_format.hpp` | `include/basalt/core/model_format.hpp` | none |
| `include/basalt/core/model_file.hpp` | `include/basalt/core/model_file.hpp` | `ModelFile::register_gguf_view` left out, with the comment paragraph about it (the fork builds a `gguf_context` instead: `src/llama-basalt.cpp`); `parse_json` and `ModelFile::load_meta` take how many array items to keep (default as in Basalt) |
| `src/core/model_file.cpp` | `src/core/model_file.cpp` | `register_gguf_view` and its helper `meta_value` left out, with their include; `parse_json` and `load_meta` take how many array items to keep, so the fork reads the whole tokenizer arrays |
| `include/basalt/platform/file.hpp` | `include/basalt/platform/file.hpp` | none |
| `src/platform/file.cpp` | `src/platform/file.cpp` | none |
| `include/basalt/platform/win.hpp` | `include/basalt/platform/win.hpp` | none |
| `include/basalt/platform/memory.hpp` | `include/basalt/platform/memory.hpp` | only `alloc_aligned`, `free_aligned`, `lock_resident` and `unlock_resident` (the last two in round A step 3) |
| `src/platform/memory.cpp` | `src/platform/memory.cpp` | only `alloc_aligned`, `free_aligned`, `lock_resident` and `unlock_resident` with `enable_privilege` (the last three in round A step 3); on Windows `lock_resident` adds its 512 MiB margin to the working-set minimum once, not on every call (a caller locking 120 regions raised a hard minimum of 60 GiB), and `unlock_resident` lowers the minimum by the region again (a second context in the process locked on top of the first one's minimum) |

Round A step 3, the CPU expert pool and its kernels (Basalt's `kernels_cpu` and `ggml_quants` targets), with the
platform and instrumentation headers they include:

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/progress.hpp` | `include/basalt/core/progress.hpp` | none |
| `include/basalt/core/trace.hpp` | `include/basalt/core/trace.hpp` | none |
| `include/basalt/core/trace_ring.hpp` | `include/basalt/core/trace_ring.hpp` | none |
| `include/basalt/core/window_clock.hpp` | `include/basalt/core/window_clock.hpp` | none |
| `include/basalt/core/window_parts.hpp` | `include/basalt/core/window_parts.hpp` | none |
| `include/basalt/ggml/ggml.h` | `include/basalt/ggml/ggml.h` | every function this extracted ggml defines with external linkage is renamed with a basalt_ prefix (a block of macros after the include guard), so that it links beside the fork's own ggml, whose functions have the same names |
| `include/basalt/ggml/ggml_common.h` | `include/basalt/ggml/ggml_common.h` | none |
| `include/basalt/kernels/cpu/cpu_quota.hpp` | `include/basalt/kernels/cpu/cpu_quota.hpp` | none |
| `include/basalt/kernels/cpu/exl3_cpu.hpp` | `include/basalt/kernels/cpu/exl3_cpu.hpp` | none |
| `include/basalt/kernels/cpu/expert.hpp` | `include/basalt/kernels/cpu/expert.hpp` | none |
| `include/basalt/kernels/cpu/expert_layout.hpp` | `include/basalt/kernels/cpu/expert_layout.hpp` | none |
| `include/basalt/kernels/cpu/iq1_avx2.hpp` | `include/basalt/kernels/cpu/iq1_avx2.hpp` | none |
| `include/basalt/kernels/cpu/iq_avx2.hpp` | `include/basalt/kernels/cpu/iq_avx2.hpp` | none |
| `include/basalt/kernels/cpu/iq_avx512.hpp` | `include/basalt/kernels/cpu/iq_avx512.hpp` | none |
| `include/basalt/kernels/cpu/kq_avx1.hpp` | `include/basalt/kernels/cpu/kq_avx1.hpp` | none |
| `include/basalt/kernels/cpu/kq_avx2.hpp` | `include/basalt/kernels/cpu/kq_avx2.hpp` | none |
| `include/basalt/kernels/cpu/mxfp4_avx2.hpp` | `include/basalt/kernels/cpu/mxfp4_avx2.hpp` | none |
| `include/basalt/kernels/cpu/mxfp4_avx512.hpp` | `include/basalt/kernels/cpu/mxfp4_avx512.hpp` | none |
| `include/basalt/kernels/cpu/native_expert.hpp` | `include/basalt/kernels/cpu/native_expert.hpp` | none |
| `include/basalt/kernels/cpu/neon.hpp` | `include/basalt/kernels/cpu/neon.hpp` | none |
| `include/basalt/kernels/cpu/nvfp4_avx2.hpp` | `include/basalt/kernels/cpu/nvfp4_avx2.hpp` | none |
| `include/basalt/kernels/cpu/nvfp4_avx512.hpp` | `include/basalt/kernels/cpu/nvfp4_avx512.hpp` | none |
| `include/basalt/kernels/cpu/pool.hpp` | `include/basalt/kernels/cpu/pool.hpp` | none |
| `include/basalt/kernels/cpu/swiglu.hpp` | `include/basalt/kernels/cpu/swiglu.hpp` | none |
| `include/basalt/kernels/f16_bits.hpp` | `include/basalt/kernels/f16_bits.hpp` | none |
| `include/basalt/log.hpp` | `include/basalt/log.hpp` | none |
| `include/basalt/platform/compiler.hpp` | `include/basalt/platform/compiler.hpp` | none |
| `include/basalt/platform/cpu.hpp` | `include/basalt/platform/cpu.hpp` | none |
| `include/basalt/platform/format_check.hpp` | `include/basalt/platform/format_check.hpp` | none |
| `include/basalt/platform/process.hpp` | `include/basalt/platform/process.hpp` | none |
| `include/basalt/platform/system.hpp` | `include/basalt/platform/system.hpp` | none |
| `src/kernels/cpu/cpu_quota.cpp` | `src/kernels/cpu/cpu_quota.cpp` | none |
| `src/kernels/cpu/exl3_avx2.cpp` | `src/kernels/cpu/exl3_avx2.cpp` | none |
| `src/kernels/cpu/exl3_avx2_tables.hpp` | `src/kernels/cpu/exl3_avx2_tables.hpp` | none |
| `src/kernels/cpu/exl3_avx512.cpp` | `src/kernels/cpu/exl3_avx512.cpp` | none |
| `src/kernels/cpu/exl3_avx512_tables.hpp` | `src/kernels/cpu/exl3_avx512_tables.hpp` | none |
| `src/kernels/cpu/exl3_cpu.cpp` | `src/kernels/cpu/exl3_cpu.cpp` | none |
| `src/kernels/cpu/expert.cpp` | `src/kernels/cpu/expert.cpp` | none |
| `src/kernels/cpu/expert_layout.cpp` | `src/kernels/cpu/expert_layout.cpp` | none |
| `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` | `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` | none |
| `src/kernels/cpu/ggml/ggml_cpu_dots.c` | `src/kernels/cpu/ggml/ggml_cpu_dots.c` | none |
| `src/kernels/cpu/ggml/ggml_impl.h` | `src/kernels/cpu/ggml/ggml_impl.h` | none |
| `src/kernels/cpu/ggml/ggml_quants.c` | `src/kernels/cpu/ggml/ggml_quants.c` | none |
| `src/kernels/cpu/iq1_avx2.cpp` | `src/kernels/cpu/iq1_avx2.cpp` | none |
| `src/kernels/cpu/iq1_avx2_rows.inc` | `src/kernels/cpu/iq1_avx2_rows.inc` | none |
| `src/kernels/cpu/iq1_avx2_vnni.cpp` | `src/kernels/cpu/iq1_avx2_vnni.cpp` | none |
| `src/kernels/cpu/iq_avx2.cpp` | `src/kernels/cpu/iq_avx2.cpp` | none |
| `src/kernels/cpu/iq_avx2_rows.inc` | `src/kernels/cpu/iq_avx2_rows.inc` | none |
| `src/kernels/cpu/iq_avx2_vnni.cpp` | `src/kernels/cpu/iq_avx2_vnni.cpp` | none |
| `src/kernels/cpu/iq_avx512.cpp` | `src/kernels/cpu/iq_avx512.cpp` | none |
| `src/kernels/cpu/kq_avx1.cpp` | `src/kernels/cpu/kq_avx1.cpp` | none |
| `src/kernels/cpu/kq_avx2.cpp` | `src/kernels/cpu/kq_avx2.cpp` | none |
| `src/kernels/cpu/mxfp4_avx2.cpp` | `src/kernels/cpu/mxfp4_avx2.cpp` | none |
| `src/kernels/cpu/mxfp4_avx2_rows.inc` | `src/kernels/cpu/mxfp4_avx2_rows.inc` | none |
| `src/kernels/cpu/mxfp4_avx2_vnni.cpp` | `src/kernels/cpu/mxfp4_avx2_vnni.cpp` | none |
| `src/kernels/cpu/mxfp4_avx512.cpp` | `src/kernels/cpu/mxfp4_avx512.cpp` | none |
| `src/kernels/cpu/native_expert.cpp` | `src/kernels/cpu/native_expert.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2.cpp` | `src/kernels/cpu/nvfp4_avx2.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2_dpbusd.cpp` | `src/kernels/cpu/nvfp4_avx2_dpbusd.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2_rows.inc` | `src/kernels/cpu/nvfp4_avx2_rows.inc` | none |
| `src/kernels/cpu/nvfp4_avx2_vnni.cpp` | `src/kernels/cpu/nvfp4_avx2_vnni.cpp` | none |
| `src/kernels/cpu/nvfp4_avx512.cpp` | `src/kernels/cpu/nvfp4_avx512.cpp` | none |
| `src/kernels/cpu/pool.cpp` | `src/kernels/cpu/pool.cpp` | none |
| `src/kernels/cpu/q2_avx2.cpp` | `src/kernels/cpu/q2_avx2.cpp` | none |
| `src/kernels/cpu/q2_avx2_rows.inc` | `src/kernels/cpu/q2_avx2_rows.inc` | none |
| `src/kernels/cpu/q2_avx2_vnni.cpp` | `src/kernels/cpu/q2_avx2_vnni.cpp` | none |
| `src/kernels/cpu/stq_pair_avx2.cpp` | `src/kernels/cpu/stq_pair_avx2.cpp` | none |
| `src/kernels/cpu/stq_pair_avx2_vnni.cpp` | `src/kernels/cpu/stq_pair_avx2_vnni.cpp` | none |
| `src/kernels/cpu/stq_pair_avx512.cpp` | `src/kernels/cpu/stq_pair_avx512.cpp` | none |
| `src/kernels/cpu/stq_pair_cpu.cpp` | `src/kernels/cpu/stq_pair_cpu.cpp` | none |
| `src/platform/affinity_linux.hpp` | `src/platform/affinity_linux.hpp` | none |
| `src/platform/cpu.cpp` | `src/platform/cpu.cpp` | none |
| `src/platform/process.cpp` | `src/platform/process.cpp` | none |
| `src/platform/system.cpp` | `src/platform/system.cpp` | none |

Round A step 3, the doorbell between the GPU and the host thread that computes the experts in host memory. This file
lives with the CUDA backend, so its path is outside `src/basalt/`:

| Fork file | Basalt file | Changes |
|---|---|---|
| `ggml/src/ggml-cuda/basalt/doorbell.cuh` | `include/basalt/kernels/doorbell.cuh`, with `spin_pause` from `include/basalt/kernels/dp4a.hpp` | `spin_pause` defined in the file instead of including `dp4a.hpp`; it pauses only on sm_70 and newer, where `__nanosleep` exists |

Round A step 4, prefill streaming. The ring, the issuer thread and the resident skip are adapted into the fork's
expert cache (`src/llama-moe-cache.cpp`, marked there), because they work on the cache's slots rather than on Basalt's
own buffers. Two pieces are carried over as they are: the chunk size from which a prompt chunk streams every expert,
and the function that scales it with the link speed.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/prefill/prefill.hpp` | `include/basalt/models/qwen4exp/prefill/prefill.hpp` | only the three `kStreamAllMin*` constants of `class Prefill`, in a struct; the rest of the class is Basalt's prefill engine and is not ported |
| `src/models/qwen4exp/load/helpers.hpp` | `src/models/qwen4exp/load/helpers.hpp` | only `stream_all_min_for_gbps` |
| `src/models/qwen4exp/load/helpers.cpp` | `src/models/qwen4exp/load/helpers.cpp` | only `stream_all_min_for_gbps`, with its comment |

Round K1, Basalt's decode kernels inside ggml-cuda. ggml does not include from `src/`, so these files keep Basalt's paths
under `ggml/src/ggml-cuda/basalt/` (`include/` and `src/`); `log.hpp` and `format_check.hpp` there are copies of the
files above.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/kernels/pdl.hpp` | `include/basalt/kernels/pdl.hpp` | none |
| `include/basalt/log.hpp` | `include/basalt/log.hpp` | none |
| `include/basalt/platform/format_check.hpp` | `include/basalt/platform/format_check.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/dense_tc.hpp` | `include/basalt/models/qwen4exp/kernels/dense_tc.hpp` | `dense_sk` takes optional row-scale pointers (default null: the scales right after the codes, as in Basalt) |
| `src/models/qwen4exp/kernels/dense_sk.cu` | `src/models/qwen4exp/kernels/dense_sk.cu` | the kernels take the optional row-scale pointers; the unused include of `native_mmvq.hpp` left out; the dp4a tile kernel traps below sm_61 and the tensor-core form below sm_80 (guards only; the glue does not launch them there) |

The target `llama-basalt-port` builds the reader and the platform files, and `llama-basalt-cpu` the expert pool and its
kernels, as C++20 as Basalt does. libllama stays C++17, so the headers it includes keep to C++17. `llama-basalt-cpu` is
built on x86-64 only, with Basalt's per-file vector-extension flags, and only when the compiler takes them; elsewhere
the fork keeps its own path for host experts.

The files under `include/basalt/ggml/` and `src/kernels/cpu/ggml/` are ggml code that Basalt extracted from llama.cpp
(commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`). They keep their own notice (the ggml authors, MIT, the licence of
this repository); the `THIRD_PARTY_LICENSES` they mention is Basalt's file. Their functions carry a `basalt_` prefix in
this port, so they link beside the fork's own ggml.

This index was written by an AI agent (Claude Opus 5.5) for the fork's owner.
