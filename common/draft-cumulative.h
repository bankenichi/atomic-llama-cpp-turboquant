// The fork's names for Basalt's draft-length rules. Basalt's header stays byte-identical under the ported-source rule
// (src/basalt/PORTED.md); every fork file refers to the rule through this header and these names.
// Written by an AI agent (Claude Opus 5.5).
#pragma once

#include "../src/basalt/include/basalt/core/draft_cum.hpp"

using draft_cumulative_table = basalt::core::DraftCumTable;
using draft_cumulative_adapt = basalt::core::DraftCumAdapt;

constexpr float draft_cumulative_base0 = basalt::core::kDraftCumBase0;

// the acceptance the rule assigns a draft by its probability bin
inline float draft_cumulative_acc(draft_cumulative_table t, float p) { return basalt::core::draft_cum_acc(t, p); }
// the CPU-served expert bytes per slot (MB) that scale the threshold, and the scale
inline float & draft_cumulative_cpu_mb() { return basalt::core::draft_cum_cpu_mb(); }
inline float draft_cumulative_scale() { return basalt::core::draft_cum_scale(); }
// the threshold a request starts from
inline float draft_cumulative_base() { return basalt::core::draft_cum_base(); }
