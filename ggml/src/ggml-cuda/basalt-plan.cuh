#pragma once

// Glue (round K of the Basalt port): the decode-window plan of the routed-expert kernels, shared by the grouped
// experts on Basalt's kernel (basalt-experts.cu) and the binary-factor experts on its frame (basalt-factor.cu). It
// groups the (token, slot) pairs by expert as Basalt's moe_plan does (expert_plan.cu), for any number of experts.

#include "common.cuh"

// a decode window: up to 16 tokens, at most 1024 (token, slot) pairs (the plan kernel's single block)
static constexpr int64_t k_basalt_experts_max_tokens = 16;
static constexpr int     k_basalt_experts_max_pairs  = 1024;

// The pairs p = t*n_used + k grouped by expert: group g is the g-th distinct expert in pair order, its entries the
// pairs that chose it, in pair order (moe_plan's order); ptr[g] its blob (base + e*stride), start[g] its first entry,
// and for entry i its pair dst[i] (the row of the down product's output) and its token tok[i]. Pairs with a negative
// id are left out. One block; O(P^2) for the P <= 1024 pairs of a decode window.
static __global__ void basalt_experts_plan(const int32_t * ids, int64_t ids_ld, int n_used, int P,
        const uint8_t * base, uint64_t stride, unsigned long long * ptr, int32_t * start, int32_t * n_groups,
        int32_t * dst, int32_t * tok) {
    __shared__ int32_t s_e[k_basalt_experts_max_pairs];
    __shared__ int32_t s_lead[k_basalt_experts_max_pairs];
    __shared__ int32_t s_ng;

    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        s_e[p] = ids[(int64_t) (p / n_used)*ids_ld + p % n_used];
    }
    __syncthreads();
    // the first pair with the same expert
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int32_t e = s_e[p];
        int lead = p;
        for (int q = 0; q < p; ++q) {
            if (s_e[q] == e) {
                lead = q;
                break;
            }
        }
        s_lead[p] = e < 0 ? -1 : lead;
    }
    if (threadIdx.x == 0) {
        s_ng = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int lead = s_lead[p];
        if (lead < 0) {
            continue;
        }
        int g = 0, first = 0, rank = 0;
        for (int q = 0; q < P; ++q) {
            const int lq = s_lead[q];
            if (lq < 0) {
                continue;
            }
            g     += q < lead && lq == q;    // the groups before this pair's
            first += lq < lead;              // their entries
            rank  += q < p && lq == lead;    // this group's entries before this pair
        }
        const int i = first + rank;
        dst[i] = p;
        tok[i] = p / n_used;
        if (p == lead) {
            ptr[g]   = (unsigned long long) (base + (uint64_t) s_e[p]*stride);
            start[g] = first;
            atomicAdd(&s_ng, 1);
        }
    }
    __syncthreads();
    // the end of the last group, and unused entries pointing at a valid blob
    const int ng = s_ng;
    int n_valid = 0;
    for (int q = 0; q < P; ++q) {
        n_valid += s_lead[q] >= 0;
    }
    for (int g = ng + threadIdx.x; g < P + 2; g += blockDim.x) {
        start[g] = n_valid;
        if (g < P) {
            ptr[g] = (unsigned long long) base;
        }
    }
    if (threadIdx.x == 0) {
        n_groups[0] = ng;
    }
}
