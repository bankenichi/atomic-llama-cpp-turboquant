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
//          + P(two successive windows differ in width) * switch penalty   (a drafter that stops early)
//
// Times as a GPU delivers them are noisy, have outliers, and the windows right after a change of the verify width are
// slower (graph rebuild, warm-up). So a window's time is a sample only once settled (the first 3 windows after any
// change measure the switch penalty instead), each width keeps a robust running value (median start, clipped steps, a
// run of 5 far samples restarts it), and the widths are pooled: monotone lines (verify = a + b w over widths >= 2,
// draft = c0 + c1 s) are the prior, each width shrunk toward its own samples by their weight (which fades for a width
// not measured lately). A rarely used width is judged on the line, a busy one on its own windows (a device's times
// need not grow with the width).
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
//   - a request starts at the best width on the slot's long-run estimates among the widths measured well (every
//     position up to it seen 8 times or more, its time measured or predicted from two measured widths; a cold slot at
//     width 1): the first window of a request rebuilds the verify graph anyway, so this costs nothing;
//   - within a request, every block of 4 windows (2 in the cold phase: the first request, and after a cost regime
//     change), the width may drop to any shorter length or grow by one when the predicted gain beats z standard
//     errors of that gain (cost and acceptance estimates), the switch penalty spread over 48 windows and min_gain;
//     width 0 only on clear evidence (16 samples of the first position in the request, two standard errors);
//   - probes run past the settling windows (3 + 5); a probed width stays if it passes a move's test; widths whose
//     point estimate wins but whose time rests on the line are probed, and near neighbours not measured lately;
//   - without usable times (the slot shares every batch), no probes: moves only among widths whose times are known.
//
// Shadow drafts: now and then the drafter is asked for one token more than is verified; when every verified token is
// accepted, the target's next token shows whether the extra one would have been (exact for greedy and sample-and-match
// verification; not used with rejection sampling). One draft step buys a sample of the next position's acceptance,
// which a move up needs. At width 0 a shadow is a draft call in a window that would have none, and with a small target
// it costs nearly a window: its extra time is measured apart (the shadow window and the window after it over width 0's
// own time) and the shadows get up to 3 % of the time at width 0, at most 40 % of the windows.
//
// Width 0 (no draft): its time comes only from windows with no draft call in them or in the window before (a draft
// call's work, or a server's upkeep of the draft model around it, must not read as the target's). A move to width 0
// needs clear evidence (two standard errors of the whole gain, 16 samples of the first position in the request) only
// while its predicted gain is small; from a gain of 5 % on it is judged like any other move.
//
// Quitting, where a shadow draft at width 0 is dear (it costs a quarter of a width-0 window or more: a small target with
// a separate draft model): when the best drafted width's predicted rate stays more than 5 % below width 0's for 16
// windows at width 0, drafting is off for the slot: shadow drafts get 0.5 % of the time only, and a short burst at the
// best drafted width tests whether drafting pays again after 256 of the slot's windows, then 512, 1024, ... (the count
// runs across requests, so a slot serving short requests still tests; back to 256 after drafting paid again and on a
// cost regime change); any move's test passed from width 0 ends it too. Where a shadow is cheap, width 0 keeps its
// shadow drafts (at most 3 % of the time), which bring drafting back within a few dozen windows. (The server need not
// feed a draft model the windows without a draft call: it leaves it behind and catches it up before the next draft,
// see server_slot::spec_lag_from.)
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
    int32_t  probe    = 5;      // steady windows of a probe block at a neighbouring width (after its settling ones)
    float    min_gain = 0.01f;  // a move needs a predicted rate this much above the current width's
    float    eps_max  = 0.15f;  // random probe probability per decision at a start or after a regime change
    float    eps_min  = 0.01f;  // its floor once the estimates have settled
    int32_t  stale    = 1024;   // windows after which a near neighbour's verify time is measured again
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
    bool    quitting() const { return quit; }        // drafting is off for the slot (bursts excepted)
    int64_t n_quits() const { return quits; }
    int64_t n_bursts() const { return bursts; }
    int64_t n_bursts_passed() const { return bursts_passed; }

    // one line: width, estimates, exploration
    std::string describe() const;

private:
    // one key's steady-state time samples (verify width or draft steps): a robust running location. The first
    // samples start it from their median; then each sample moves it by a clipped step (Huber); a sample far from it
    // (more than FAR) is left out, unless FAR_RUN come in a row: then the cost changed and the key restarts from them
    struct rkey {
        double  m      = 0.0;       // location, ms
        double  s      = 0.0;       // scale of one sample, ms (about its standard deviation)
        int32_t n      = 0;         // samples taken in
        int64_t at     = std::numeric_limits<int64_t>::min() / 2; // window of the last sample
        double  buf[5] = {};        // the first samples (the median start)
        double  far[5] = {};        // consecutive samples far from m (FAR_RUN at most)
        int32_t far_n  = 0;
        bool    add(double y, int64_t now); // true: the key restarted on a run of far samples (a cost change)
        void    reset() { n = 0; far_n = 0; at = std::numeric_limits<int64_t>::min() / 2; }
        double  n_eff() const;      // samples' worth of its location (at most the moving average's memory)
        double  weight(int64_t now) const; // n_eff, fading with the time since its last sample (see AGE_MEM)
    };

    // a monotone line through the keys' locations, weighted by their samples: value = ym + b (x - xm), b >= 0. With
    // one key: a proportional or a prior-slope extrapolation, with a wide error
    struct line {
        int32_t keys = 0;
        double  xm = 0.0, ym = 0.0, b = 0.0, sw = 0.0, sxx = 0.0;
        double  s_rel = 0.1;        // pooled relative scale of one sample
        double  misfit = 0.0;       // the keys' spread around the line beyond their noise, ms
        bool    prop = false;       // one key: proportional to the key (draft steps); else a prior slope
        double  eval(double x) const;
        double  se_at(double x) const;                // s.e. of eval(x)
        double  se_diff(double x1, double x2) const;  // s.e. of eval(x1) - eval(x2)
        double  var_level() const;                    // variance of the level at xm
        double  var_slope() const;                    // variance of the slope (with one key: its prior's)
    };

    struct ema {                    // a moving average that averages its first samples exactly
        double  v = 0.0;
        int32_t n = 0;
        void add(double x, double alpha);
    };

    struct pos_est {                // a probability per draft position: prior, slot history and this request
        ema     slot;
        ema     slot_long;          // the slot's history over ~ALPHA_LONG^-1 windows (where a request starts)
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
    // the best move from the current width: any shorter length, or one longer, whose predicted gain beats z standard
    // errors of that gain plus the switch penalty spread over a request; known_only: only to widths with timed windows
    // explore (if given): a width whose point estimate wins but whose test fails for want of its own samples, or -1
    int32_t best_move(bool known_only, int32_t * explore = nullptr) const;
    // s.e. of log rate(m) - log rate(n) (acceptance and cost estimates); full_acc: the acceptance's whole standard
    // error, else its share Z_ACC
    double gain_se(int32_t m, int32_t n, bool full_acc) const;
    double rate_up() const;           // rate(width + 1), its last position's acceptance judged optimistically
    int32_t block_len(int32_t n) const;               // windows of a block at n (longer where switches are dear)
    int32_t best_measured() const;    // the best width whose time and acceptance the slot has measured well (or -1)
    // r[k] and d[k] for k = 0 .. n_max + 1 (r[0] = d[0] = 1), from the blended estimates or, slot_only, from the
    // slot's history alone; one pass over the positions
    void   fill_probs(bool slot_only, std::vector<double> & pr, std::vector<double> & pd) const;
    void   ensure_probs() const;      // pr_cur / pd_cur up to date
    void   ensure_fits() const;       // vfit / dfit up to date
    void   fit(const std::vector<rkey> & k, int32_t lo, bool prop, line & out) const;
    double tokens_of(int32_t n, const std::vector<double> & pr) const; // E(n)
    double ms_of(int32_t n, const std::vector<double> & pd) const;     // T(n)
    double prob_r(int32_t k) const;   // r[k]
    double prob_d(int32_t k) const;   // d[k]
    double verify_ms(int32_t w) const;
    double verify_se(int32_t w) const;                // s.e. of verify_ms(w)
    double verify_se_diff(int32_t w1, int32_t w2) const;
    double draft_ms(int32_t s) const;
    bool   w1_measured() const;       // width 1 (no draft) has enough steady windows of its own
    void   add_penalty(double x, double t_ref); // a switch's extra time over its settling windows
    void   reset_shift();
    void   regime_change(const char * why);
    void   cost_regime(int32_t key); // the time of verify width key moved for good: the other times start afresh
    void   set_width(int32_t n, int32_t len, bool move = true); // move: a decision (not a probe or its return)
    double own_weight(const rkey & k) const;        // a key's own share against the line (see K_SHRINK)

    common_spec_auto_params params;

    std::vector<pos_est> r;    // [k], k = 1..n_max + 1 (index 0 unused)
    std::vector<pos_est> d;
    std::vector<rkey> vkeys;   // [w]: verify windows of width w = drafted + 1, 1..n_max + 1 (index 0 unused)
    std::vector<rkey> dkeys;   // [s]: draft calls of s steps, 1..n_max + 1 (index 0 unused)
    mutable line vfit;         // over widths >= 2 (width 1, a single token, takes other kernels on a device)
    mutable line dfit;
    mutable bool fits_ok = false;

    int32_t n_cur     = 0;
    int32_t n_home    = 0;     // width to return to after a probe
    bool    probing   = false;
    bool    probe0_first = false; // a probe of width 0 in its first step (see decide)
    bool    probe_restarted = false; // the probed width's key restarted on a run of far samples during the probe
    int32_t left      = 0;     // windows left in the current block
    bool    switched  = false; // the width changed within a request: the next window rebuilds the verify graph
    bool    first     = true;  // the first window of a request
    bool    warm      = false; // the slot has served a request (its history is worth starting from)
    int64_t windows   = 0;
    int64_t switches  = 0;
    int64_t regimes   = 0;
    int64_t shifts    = 0;
    int64_t decisions_since_regime = 0;
    int64_t regime_at = 0;     // the window of the last cost regime change
    const char * last_regime = "none";

    // steady state: windows at the same verify width since it last changed (a request start, a move, a capped or
    // stopped draft, a shared batch), and draft calls of the same steps in a row; the first SETTLE windows after a
    // change are not time samples, they measure the switch's penalty
    int32_t prev_key   = -1;
    int32_t prev_steps = -1;
    int32_t run_v      = 0;
    int32_t run_d      = 0;
    bool    shape_lost = false; // the previous window ran in a shared batch
    bool    ep_on      = false; // a switch's settling windows are being measured
    double  ep_sum     = 0.0;
    int32_t ep_n       = 0;

    int32_t req_windows = 0;       // windows of this request so far
    int32_t n_requests  = 0;       // requests the slot has finished
    // the width the last move within this request left: going straight back pays its penalty again (see best_move)
    int32_t last_from   = -1;
    double  amort(int32_t n) const;  // a switch to n: its penalty spread over AMORT windows, as a share of their time
    bool    is_cold() const;         // the slot's first request, or just after a cost regime change: learn quickly

    double  penalty   = 0.0;   // a switch's extra time over its settling windows, ms (signed mean; clamped at use)
    int32_t penalty_n = 0;
    double  penalty_first[3] = { 0.0, 0.0, 0.0 };
    int32_t penalty_run = 0;   // consecutive penalty samples far from the estimate

    // the shift tests on the first position (CUSUM down and up): sums, and the samples since each last stood at 0
    double  cus_dn = 0.0, cus_up = 0.0;
    int32_t cus_dn_n = 0, cus_up_n = 0;
    double  cus_dn_sum = 0.0, cus_up_sum = 0.0;

    // the blended r[k] and d[k] (see fill_probs), recomputed after the estimates change
    mutable std::vector<double> pr_cur;
    mutable std::vector<double> pd_cur;
    mutable bool probs_ok = false;
    // scratch for the slot's own r[k] and d[k] (the shadow decision), kept to avoid allocating per window
    mutable std::vector<double> pr_slot;
    mutable std::vector<double> pd_slot;

    // the window of the last usable time sample: without recent ones the length holds (see decide)
    int64_t last_cost_at = std::numeric_limits<int64_t>::min() / 2;

    int32_t prev_req = -1;     // the previous window's draft request (0: no draft call; -1: none in this request)

    // shadow drafts at width 0, accounted apart: the extra time of a shadow window and of the window after it over
    // width 0's own time (a moving average), and the time at width 0 with the shadows' share of it (for the log)
    ema     shadow0;
    double  shadow0_pend = 0.0;  // a shadow window's extra, waiting for the window after it
    bool    shadow0_has  = false;
    double  zero_ms      = 0.0;
    double  shadow0_ms   = 0.0;
    double  shadow0_cost() const; // ms a shadow draft adds at width 0

    // quitting (see the header comment): drafting off, bursts on a back-off
    bool    quit         = false;
    bool    bursting     = false; // a burst at a drafted width runs (it returns to 0 unless drafting pays)
    int64_t quit_backoff = 0;     // windows from a quit or a failed burst to the next burst
    int64_t quit_at      = 0;     // the window the next burst is due
    int64_t zero_cond_from = -1;  // since when the quit condition holds at width 0 (-1: it does not)
    int64_t quits        = 0;
    int64_t bursts       = 0;
    int64_t bursts_passed = 0;
    int64_t burst_shifts = 0;     // the shift count when the burst started
    void    quit_check();         // at a decision at width 0: enter the quit state when its condition held long enough
    // a burst's own windows: how many, and how many accepted at least k drafted tokens (k up to the burst's width)
    int32_t burst_win = 0;
    std::vector<int32_t> burst_acc;
    // from the burst's own windows (a weak prior) with the acceptance past its width m extrapolated from the last
    // measured position's conditional acceptance (a burst at m sees only positions up to m): the cumulative acceptance
    // per position in pr, the best drafted width and its rate
    int32_t burst_estimate(int32_t m, std::vector<double> & pr, double & rate_best) const;

    std::mt19937 rng;
};
