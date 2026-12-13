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
| `include/basalt/platform/memory.hpp` | `include/basalt/platform/memory.hpp` | only `alloc_aligned` and `free_aligned` |
| `src/platform/memory.cpp` | `src/platform/memory.cpp` | only `alloc_aligned` and `free_aligned` |

The target `llama-basalt-port` builds these files as C++20, as Basalt does. libllama stays C++17, so the headers it
includes keep to C++17.

This index was written by an AI agent (Claude Opus 5.5) for the fork's owner.
