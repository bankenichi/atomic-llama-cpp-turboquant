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
//
// Acceptance depends on the text, times on the hardware. So each acceptance estimate blends three parts: a
// conservative prior (two windows' worth), the slot's long-run estimate (all its requests; worth at most 4 windows),
// and the current request's own estimate (the mean of its first 48 samples, then a moving average over ~48; worth up
// to 48 windows). A request starts from the slot's history and is soon judged on its own text. A jump of the
// first position's acceptance within a request (a CUSUM test against the request's estimate, either way) restarts the
// request's estimates and brings the next decision forward; slower drifts are followed by the moving average. Times
// are kept for the slot.
//
// Width changes:
//   - a request starts at the best width the slot has measured well (every position up to it seen 8 times or more in
//     the slot, its time 3 times or more; a cold slot at width 1): the first window of a request rebuilds the verify
//     graph anyway (the prompt's last ubatch had another shape), so this costs nothing;
//   - within a request, every block of 4 windows, the width may drop to any shorter length, or grow by one, when the
//     move's predicted rate over the next block beats staying by min_gain after paying the graph rebuild that a width
//     change costs (measured: a window at another verify shape than the one before, against that width's usual time;
//     robust start, outliers left out);
//   - an unmeasured neighbour is measured by a probe block before any move (a longer one only while fewer than two
//     widths are measured); after a decision, a neighbour of the chosen width whose time is stale or was never
//     measured (the longer one after a move up: the frontier) is probed, and now and then one at random;
//   - without usable times (the slot shares every batch), no probes: moves only among widths whose times are known.
//
// Shadow drafts: now and then the drafter is asked for one token more than is verified; when every verified token is
// accepted, the target's next token shows whether the extra one would have been (exact for greedy and sample-and-match
// verification; not used with rejection sampling). One draft step buys a sample of the next position's acceptance,
// which a move up needs. At width 0 they are more frequent (a quarter of the windows, at most 5 % of the time): they
// are how drafting comes back.
//
// The controller holds no model or context: the caller reports each window (common_spec_auto_window), so it can be
// tested on synthetic traces and on replays of measured runs (tests/test-spec-auto.cpp).

#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

struct common_spec_auto_params {
    int32_t  n_min    = 0;      // the shortest draft (0: the controller may stop drafting when it does not pay)
    int32_t  n_max    = 6;      // the longest draft
    int32_t  n_start  = -1;     // a cold slot's width (-1: 1, at least n_min)
    int32_t  block    = 4;      // windows between two decisions
    int32_t  probe    = 4;      // windows of a probe block at a neighbouring width
    float    min_gain = 0.01f;  // a move needs a predicted rate this much above the current width's
    float    eps_max  = 0.15f;  // random probe probability per decision at a start or after a regime change
    float    eps_min  = 0.01f;  // its floor once the estimates have settled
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

    // a new request starts on the slot: its acceptance estimate starts from the slot's history, its width from the
    // slot's best measured width, and the next window's time is not a sample
    void on_request();

    // current width and its predicted rate (tokens per ms) - for logs and tests
    int32_t width() const { return n_cur; }
    double  rate(int32_t n) const;            // predicted tokens per ms at draft length n
    double  expected_tokens(int32_t n) const; // E(n)
    double  expected_ms(int32_t n) const;     // T(n)
    double  epsilon() const;                  // current random probe probability per decision
    double  rebuild_ms() const;               // measured cost of a width change (graph rebuild)
    int64_t n_windows() const { return windows; }
    int64_t n_switches() const { return switches; }
    int64_t n_regime_changes() const { return regimes; }
    int64_t n_shifts() const { return shifts; }      // acceptance shifts detected within requests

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

    struct ema {                    // a moving average that averages its first samples exactly
        double  v = 0.0;
        int32_t n = 0;
        void add(double x, double alpha);
    };

    struct pos_est {                // a probability per draft position: prior, slot history and this request
        ema     slot;
        double  req_v  = 0.0;       // this request's estimate
        int32_t req_n  = 0;
        double  fast   = 0.0;       // a fast moving average of this request's samples (shift detection)
        int64_t last   = std::numeric_limits<int64_t>::min() / 2; // the window of the last sample
        void    add(double x, int64_t now);
        void    new_request() { req_v = 0.0; req_n = 0; fast = 0.0; }
        void    restart(int64_t now); // the text changed within the request (see observe)
        double  evidence() const;   // windows' worth of slot and request samples
        double  value(double prior) const;
    };

    void   decide();
    int32_t best_move(bool known_only) const; // the best shorter or one longer width over the next block (or n_cur)
    double rate_up() const;           // rate(width + 1), its last position's acceptance judged optimistically
    double rate_over_block(int32_t n, bool up) const; // tokens per ms over the next block after a move to n
    int32_t block_len(int32_t n) const;               // windows of a block at n (longer where rebuilds are dear)
    int32_t best_measured() const;    // the best width whose time and acceptance the slot has measured well (or -1)
    // r[k] and d[k] for k = 0 .. n_max + 1 (r[0] = d[0] = 1), from the blended estimates or, slot_only, from the
    // slot's history alone; one pass over the positions
    void   fill_probs(bool slot_only, std::vector<double> & pr, std::vector<double> & pd) const;
    void   ensure_probs() const;      // pr_cur / pd_cur up to date
    double tokens_of(int32_t n, const std::vector<double> & pr) const; // E(n)
    double ms_of(int32_t n, const std::vector<double> & pd) const;     // T(n)
    double prob_r(int32_t k) const;   // r[k]
    double prob_d(int32_t k) const;   // d[k]
    double verify_ms(int32_t w) const;
    double draft_ms(int32_t s) const;
    void   add_rebuild(double x, double t_ref); // a rebuild sample: window time over the width's usual time t_ref
    void   reset_shift();
    void   regime_change(const char * why);
    void   set_width(int32_t n, int32_t len);

    common_spec_auto_params params;

    std::vector<pos_est> r;    // [k], k = 1..n_max + 1 (index 0 unused)
    std::vector<pos_est> d;
    curve verify;              // key: verify width w = drafted + 1, 1..n_max + 1
    curve draft;               // key: draft steps, 1..n_max + 1

    int32_t n_cur     = 0;
    int32_t n_home    = 0;     // width to return to after a probe
    bool    probing   = false;
    int32_t left      = 0;     // windows left in the current block
    bool    switched  = false; // the width changed within a request: the next window's time includes a graph rebuild
    bool    first     = true;  // the first window of a request
    bool    warm      = false; // the slot has served a request (its history is worth starting from)
    int64_t windows   = 0;
    int64_t switches  = 0;
    int64_t regimes   = 0;
    int64_t shifts    = 0;
    int64_t decisions_since_regime = 0;
    const char * last_regime = "none";

    double  rebuild   = 0.0;   // measured cost of a width change, ms (a signed mean; clamped at 0 where used)
    int32_t rebuild_n = 0;
    double  rebuild_first[3] = { 0.0, 0.0, 0.0 }; // the first samples (a robust start)
    int32_t rebuild_run = 0;   // consecutive rebuild samples far from the estimate
    int32_t prev_key  = -1;    // the previous window's verify width (a different one rebuilds the graph)
    bool    shape_lost = false;// the previous window ran in a shared batch: this one rebuilds the graph
    // the shift tests on the first position (CUSUM down and up): sums, and the samples since each last stood at 0
    double  cus_dn = 0.0, cus_up = 0.0;
    int32_t cus_dn_n = 0, cus_up_n = 0;
    double  cus_dn_sum = 0.0, cus_up_sum = 0.0;

    // the blended r[k] and d[k] (see fill_probs), recomputed after the estimates change
    mutable std::vector<double> pr_cur;
    mutable std::vector<double> pd_cur;
    mutable bool probs_ok = false;

    // regime detection: the current width's time against its value once settled (ref_v at verify width ref_key)
    int32_t ref_key   = -1;
    double  ref_v     = 0.0;

    // the window of the last usable time sample: without recent ones the length holds (see decide)
    int64_t last_cost_at = std::numeric_limits<int64_t>::min() / 2;

    std::mt19937 rng;
};
