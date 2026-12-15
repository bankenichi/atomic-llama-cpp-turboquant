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

// One sequence's --spec-draft-cumulative window (Basalt's draft_cumulative_adapt through common/draft-cumulative.h,
// which the includer brings in): the probabilities of the drafts this window kept and the request's threshold. Review
// of round K, S3: a verdict moves the threshold only when it is about these drafts. With several drafters the server
// verifies one drafter's window and calls accept on the others with is_other set and that drafter's count; and a window
// whose drafts were dropped before verification (fewer than n_min) was never offered. Neither may reach observe.
template <typename Adapt>
struct common_mtp_cumulative_seq {
    Adapt              adapt;
    std::vector<float> probs;

    explicit common_mtp_cumulative_seq(Adapt a) : adapt(a) {}

    // a new window
    void begin() { probs.clear(); }

    // draft j of probability p: true when the rule keeps it (it joins the window), false when the window stops here
    bool offer(float p) {
        probs.push_back(p);
        if (!adapt.keep(probs.data(), (int) probs.size() - 1)) {
            probs.pop_back();
            return false;
        }
        return true;
    }

    // the window's drafts were dropped before verification: nothing to observe
    void discard() { probs.clear(); }

    // the verdict: n_accepted drafts of the verified window; is_other: that window was another drafter's
    void accept(int n_accepted, bool is_other) {
        if (!is_other && !probs.empty()) {
            adapt.observe(probs.data(), (int) probs.size(), std::min<int>(n_accepted, (int) probs.size()));
        }
        probs.clear();
    }
};
