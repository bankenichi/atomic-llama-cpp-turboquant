#pragma once

// Live draft length for speculative decoding (--spec-draft-auto).
//
// One controller per server slot picks how many tokens the drafter proposes in each verify window. It keeps running
// estimates of
//   - r[k]: the probability that a window accepts at least k drafted tokens when it may draft k or more (the
//           cumulative acceptance per position; a draft cut short by --spec-draft-p-min counts as not accepted),
//   - d[k]: the probability that the drafter produces a k-th token at all (p-min and other early stops),
//   - the wall time of a window per verify width (draft tokens + 1), without the draft call, and
//   - the wall time of a draft call per number of draft steps,
// and chooses the length n that maximizes E(n) / T(n), the expected tokens per window over its expected time:
//   E(n) = 1 + sum_{k<=n} r[k]
//   T(n) = sum_j P(the drafter produces j tokens) * (draft time of its steps + verify time of width j + 1)
// The choice moves by at most one per block of windows (graphs are rebuilt only when the width changes, so the width
// stays put for a block), towards the better neighbour when its predicted rate beats the current one by min_gain.
//
// Exploration is rare and cheap:
//   - acceptance one position past the current length comes from a shadow draft: now and then the drafter proposes
//     one token more than is verified; when every verified token is accepted, the target's next token shows whether
//     the extra one would have been accepted (exact for greedy and sample-and-match verification; not used with
//     rejection sampling). The extra token costs one draft step, no verify width.
//   - the verify time of a neighbouring width is measured by a short probe block at that width, when the
//     neighbour's estimate is missing or old, or at random with a probability that decays as the estimates settle
//     and rises again after a regime change (the current width's time or the first position's acceptance moving away
//     from its estimate).
//
// The controller holds no model or context: the caller reports each window (common_spec_auto_window), so it can be
// tested on synthetic traces (tests/test-spec-auto.cpp).

#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

struct common_spec_auto_params {
    int32_t  n_min    = 0;      // the shortest draft (0: the controller may stop drafting when it does not pay)
    int32_t  n_max    = 6;      // the longest draft
    int32_t  n_start  = -1;     // the first window's length (-1: min(2, n_max), at least n_min)
    int32_t  block    = 8;      // windows between two decisions
    int32_t  probe    = 4;      // windows of a probe block at a neighbouring width
    float    min_gain = 0.01f;  // a move needs a predicted rate this much above the current width's
    float    eps_max  = 0.25f;  // probe probability per decision at a start or after a regime change
    float    eps_min  = 0.02f;  // its floor once the estimates have settled
    int32_t  stale    = 256;    // windows after which a neighbour's verify time is measured again
    uint32_t seed     = 0x5eedu;
};

// what one verify window did, reported by the caller
struct common_spec_auto_window {
    int32_t n_verify   = 0;     // the plan's verify length
    int32_t n_req      = 0;     // the plan's request: n_verify, or n_verify + 1 for a shadow draft
    int32_t n_drafted  = 0;     // tokens the drafter produced (<= n_req)
    int32_t n_verified = 0;     // of these, sent to the target (<= n_verify; a token past it is the shadow)
    int32_t n_accepted = 0;     // verified tokens the target accepted
    int32_t shadow     = -1;    // the shadow token against the target's next token: 1 equal, 0 not, -1 unknown or
                                // no shadow token (only meaningful when every verified token was accepted)
    double  t_draft_ms  = 0.0;  // the draft call (0 with no call)
    double  t_window_ms = -1.0; // the whole window, from its start to the next window's start (< 0: unknown)
    bool    cost_ok     = true; // the times are this slot's alone (no other slot or prompt in the batch)
};

struct common_spec_auto_plan {
    int32_t n_verify = 0;   // draft tokens to verify this window
    int32_t n_req    = 0;   // draft tokens to ask for (n_verify, or n_verify + 1 for a shadow draft)
};

struct common_spec_auto {
    explicit common_spec_auto(const common_spec_auto_params & params);

    // the next window's plan; limit: the most draft tokens the slot can take now (context room, token budget);
    // shadow_ok: the verification is greedy or sample-and-match (a shadow token's outcome means acceptance)
    common_spec_auto_plan plan(int32_t limit, bool shadow_ok);

    // the window planned last, once the target has verified it
    void observe(const common_spec_auto_window & w);

    // a new request starts on the slot: the next window's time is not this request's
    void on_request();

    // current width and its predicted rate (tokens per ms) - for logs and tests
    int32_t width() const { return n_cur; }
    double  rate(int32_t n) const;            // predicted tokens per ms at draft length n
    double  expected_tokens(int32_t n) const; // E(n)
    double  expected_ms(int32_t n) const;     // T(n)
    double  epsilon() const;                  // current probe probability per decision
    int64_t n_windows() const { return windows; }
    int64_t n_switches() const { return switches; }
    int64_t n_regime_changes() const { return regimes; }

    // one line: width, estimates, exploration
    std::string describe() const;

private:
    struct curve {                  // an estimate per key (verify width or draft steps), fitted for missing keys
        std::vector<double>  v;
        std::vector<int32_t> n;     // samples
        std::vector<int64_t> at;    // window of the last sample
        std::vector<int32_t> run;   // consecutive samples far from the settled value (see admit)
        double prior_slope = 0.25;  // relative change per key when one key is known
        bool   proportional = false;// with one key known: value proportional to the key (draft steps)
        void   init(int32_t n_keys, double slope, bool prop);
        void   add(int32_t key, double y, double alpha);
        bool   admit(int32_t key, double y); // false: an isolated outlier of a settled value, not to be added
        double eval(int32_t key) const;
        bool   known(int32_t key) const { return key >= 0 && key < (int32_t) n.size() && n[key] > 0; }
    };

    struct ema {                    // a probability estimate with a prior
        double  v = 0.0;
        int32_t n = 0;
        void add(double x, double alpha);
    };

    void   decide();
    double rate_up() const;           // rate(width + 1), its last position's acceptance judged optimistically
    double prob_r(int32_t k) const;   // r[k], extrapolated past the observed positions
    double prob_d(int32_t k) const;   // d[k]
    void   regime_change(const char * why);

    common_spec_auto_params params;

    std::vector<ema> r;    // [k], k = 1..n_max + 1 (index 0 unused)
    std::vector<ema> d;
    curve verify;          // key: verify width w = drafted + 1, 1..n_max + 1
    curve draft;           // key: draft steps, 1..n_max + 1

    int32_t n_cur     = 0;
    int32_t n_home    = 0;     // width to return to after a probe
    bool    probing   = false;
    int32_t left      = 0;     // windows left in the current block
    bool    switched  = false; // the width changed: the next window's time includes a graph rebuild
    bool    first     = true;  // the first window of a request
    int64_t windows   = 0;
    int64_t switches  = 0;
    int64_t regimes   = 0;
    int64_t decisions_since_regime = 0;
    const char * last_regime = "none"; // what the last regime change was: "acceptance" or "cost"

    // regime detection: a fast estimate of the first position's acceptance against the slow one; the current
    // width's time against its value once settled (ref_v at verify width ref_key)
    double  r1_fast   = -1.0;
    int32_t ref_key   = -1;
    double  ref_v     = 0.0;
    int32_t n_since_regime = 0;

    // the window of the last usable time sample: without recent ones the length holds (see decide)
    int64_t last_cost_at = std::numeric_limits<int64_t>::min() / 2;

    std::mt19937 rng;
};
