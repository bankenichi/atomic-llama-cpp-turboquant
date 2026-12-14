// Fork addition (Basalt port design e, 2026-12-13). Written by an AI agent (Claude Opus 5.5).
//
// The probability the MTP draft loop's sampler (common/speculative.cpp: top_k, then dist) gives its top candidate,
// computed from logits alone. The chained draft (LLAMA_MTP_CHAIN=1) reads each step's top_k logits back from its graph
// (llama_get_mtp_chain_top) and applies p_min or the cumulative rule to them after the chain returns; this helper
// gives it the probability the loop's sampler would have computed for the same logits.
//
// llama_sampler_top_k keeps the k highest logits in descending order; llama_sampler_dist_apply then takes
// expf(logit - max) for each, sums them in that order in double, and divides each by the sum (a float divided by the
// double sum). The top candidate's probability is therefore 1.0f / sum, rounded to float.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

// logits: n values in any order (the whole vocabulary, or the k values of a chain step); k: the sampler's top_k
inline float common_mtp_top_p(const float * logits, int n, int k) {
    if (n <= 0 || k <= 0) {
        return 0.0f;
    }
    k = std::min(k, n);
    std::vector<float> v(logits, logits + n);
    std::partial_sort(v.begin(), v.begin() + k, v.end(), std::greater<float>());
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        sum += expf(v[i] - v[0]);
    }
    float p = 1.0f; // expf(v[0] - v[0])
    p /= sum;
    return p;
}
