#include "speculative-auto.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

// acceptance: the slot's long-run estimate follows all its windows slowly; a request's own estimate is the mean of its
// first samples, then a moving average over ~ALPHA_REQ^-1 samples: long enough that near ties between two widths do
// not flip on noise in a long request (at 1/24 they did), while jumps are left to the shift test below
static constexpr double ALPHA_ACC   = 0.03;
static constexpr double ALPHA_REQ   = 1.0 / 48;
// a text change within a request: two one-sided CUSUM tests on the first position's acceptance, each summing (while
// positive) the log-likelihood ratio of p0 -/+ SHIFT_STEP against p0, the request's estimate before the sample; either
// past SHIFT_H restarts the request's estimates (after at least SHIFT_MIN samples). With SHIFT_H 7 a stationary text
// raises a false alarm about once per several thousand samples, and a fall from 0.8 to 0.2 is seen after ~10 samples.
// The first position restarts from the samples since its test last stood at 0 (the change point's estimate); any
// other position sampled within the last SHIFT_RECENT windows from its fast average (~ALPHA_FAST^-1 samples), the rest
// from the slot's history
static constexpr double  ALPHA_FAST   = 1.0 / 6;
static constexpr double  SHIFT_STEP   = 0.35;
static constexpr double  SHIFT_H      = 7.0;
static constexpr int32_t SHIFT_MIN    = 8;
static constexpr int64_t SHIFT_RECENT = 6;
// in the blend: the prior counts as PRIOR_W windows, the slot's history as at most K_SLOT, the request as at most W_REQ
static constexpr double PRIOR_W     = 2.0;
static constexpr double K_SLOT      = 4.0;
static constexpr double W_REQ       = 48.0;
// the prior: conservative (a cold slot does not draft long on hope)
static constexpr double PRIOR_R1    = 0.5;   // the first position
static constexpr double PRIOR_RATIO = 0.6;   // each next position, relative to the one before

// a request's start width: the slot's best among the widths whose positions it has seen START_SAMPLES times or more
// each and whose verify time it has measured START_TIMES times or more (a lucky handful of windows does not count)
static constexpr int32_t START_SAMPLES = 8;
static constexpr int32_t START_TIMES   = 3;

static constexpr double ALPHA_COST  = 0.15;  // times: ~6 windows of memory (wall times are far less noisy)
static constexpr double COST_JUMP   = 1.3;   // the current width's time moved by this factor: a cost regime change
static constexpr double  OUTLIER     = 1.3;  // a time sample this factor away from a settled estimate is an outlier
static constexpr int32_t OUTLIER_RUN = 3;    // ... unless this many come in a row

// the rebuild estimate starts from its first samples robustly: the first alone counts for at most REBUILD_FIRST of the
// width's window time, then the smaller of two, then the median of three; after that a moving average (signed, so
// noise does not bias it up) without the samples whose window is an outlier (see curve::admit)
static constexpr double REBUILD_FIRST = 0.25;

// the up-move adds this many standard errors of the next position's acceptance (see rate_up)
static constexpr double UP_BONUS_SE = 0.5;

// the block after a move: long enough that the move's graph rebuild costs at most this share of it, at most MAX_BLOCK
static constexpr double REBUILD_SHARE = 0.03;
static constexpr double MAX_BLOCK     = 32.0;

// shadow drafts: frequent while the next position has little evidence and the next length is within SHADOW_NEAR of
// the current one (only then can its acceptance change the choice), else SHADOW_FLOOR; never more than SHADOW_BUDGET
// of the window time. At width 0 they are the only way back to drafting: SHADOW_FLOOR0 of the windows, at most
// SHADOW_BUDGET0 of the time
static constexpr double SHADOW_HALF    = 2.0;
static constexpr double SHADOW_FLOOR   = 0.05;
static constexpr double SHADOW_BUDGET  = 0.01;
static constexpr double SHADOW_FLOOR0  = 0.25;
static constexpr double SHADOW_BUDGET0 = 0.05;
static constexpr double SHADOW_NEAR    = 0.95;

// with no time sample at all: a draft step costs this
static constexpr double PRIOR_DRAFT_MS = 1.0;

//
// curve
//

void common_spec_auto::curve::init(int32_t n_keys, double slope, bool prop) {
    v.assign(n_keys, 0.0);
    n.assign(n_keys, 0);
    at.assign(n_keys, std::numeric_limits<int64_t>::min() / 2);
    run.assign(n_keys, 0);
    prior_slope  = slope;
    proportional = prop;
}

bool common_spec_auto::curve::admit(int32_t key, double y) {
    // A window slowed by unrelated work (the server's queue, a skipped step) is far from a settled value and alone:
    // it is left out. Values far from it OUTLIER_RUN times in a row are a real change and count from then on. The
    // width measured continuously would otherwise collect such windows and its rarely probed neighbours would not,
    // which biases the comparison.
    if (key < 0 || key >= (int32_t) v.size() || n[key] < 3) {
        return true;
    }
    const double ratio = y / v[key];
    if (ratio <= OUTLIER && ratio >= 1.0 / OUTLIER) {
        run[key] = 0;
        return true;
    }
    return ++run[key] >= OUTLIER_RUN;
}

void common_spec_auto::curve::add(int32_t key, double y, double alpha) {
    if (key < 0 || key >= (int32_t) v.size()) {
        return;
    }
    n[key]++;
    const double a = std::max(alpha, 1.0 / n[key]);
    v[key] += a * (y - v[key]);
}

double common_spec_auto::curve::eval(int32_t key) const {
    if (key >= 0 && key < (int32_t) n.size() && n[key] >= 2) {
        return v[key];
    }
    // weighted least squares over the keys with samples, value = a + b*key with b >= 0 (a wider verify or more draft
    // steps never cost less)
    double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int32_t n_keys = 0;
    int32_t k_one  = -1;
    for (int32_t k = 0; k < (int32_t) n.size(); ++k) {
        if (n[k] == 0) {
            continue;
        }
        const double w = std::min<int32_t>(n[k], 16);
        sw  += w;
        sx  += w * k;
        sy  += w * v[k];
        sxx += w * k * k;
        sxy += w * k * v[k];
        n_keys++;
        k_one = k;
    }
    if (n_keys == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_keys == 1) {
        const double y0 = v[k_one];
        if (proportional) {
            return k_one > 0 ? y0 * key / k_one : y0;
        }
        return y0 * std::max(0.3, 1.0 + prior_slope * (key - k_one));
    }
    const double mx  = sx / sw;
    const double my  = sy / sw;
    const double var = sxx / sw - mx * mx;
    double b = var > 1e-12 ? (sxy / sw - mx * my) / var : 0.0;
    b = std::max(0.0, b);
    const double a = my - b * mx;
    return std::max(1e-3, a + b * key);
}

void common_spec_auto::ema::add(double x, double alpha) {
    n++;
    const double a = std::max(alpha, 1.0 / n);
    v += a * (x - v);
}

//
// pos_est
//

void common_spec_auto::pos_est::add(double x, int64_t now) {
    slot.add(x, ALPHA_ACC);
    req_n++;
    const double a = std::max(ALPHA_REQ, 1.0 / req_n);
    req_v += a * (x - req_v);
    fast   = req_n == 1 ? x : fast + ALPHA_FAST * (x - fast);
    last   = now;
}

void common_spec_auto::pos_est::restart(int64_t now) {
    if (req_n > 0 && now - last <= SHIFT_RECENT) {
        // sampled lately: its fast average is the best guess of the new text
        req_v = fast;
        req_n = std::min<int32_t>(req_n, 2);
    } else {
        // not sampled lately: its fast average is as old as its request estimate; the slot's history stands in
        new_request();
    }
}

double common_spec_auto::pos_est::evidence() const {
    return std::min<double>(slot.n, K_SLOT) + std::min<double>(req_n, W_REQ);
}

double common_spec_auto::pos_est::value(double prior) const {
    const double ks = std::min<double>(slot.n, K_SLOT);
    const double kr = std::min<double>(req_n, W_REQ);
    return (PRIOR_W * prior + ks * slot.v + kr * req_v) / (PRIOR_W + ks + kr);
}

//
// common_spec_auto
//

common_spec_auto::common_spec_auto(const common_spec_auto_params & p) : params(p), rng(p.seed) {
    params.n_max = std::max<int32_t>(1, params.n_max);
    params.n_min = std::clamp<int32_t>(params.n_min, 0, params.n_max);
    params.block = std::max<int32_t>(1, params.block);
    params.probe = std::max<int32_t>(1, params.probe);

    r.assign(params.n_max + 2, {});
    d.assign(params.n_max + 2, {});
    verify.init(params.n_max + 2, 0.25, false); // key: verify width, 1 .. n_max + 1
    draft .init(params.n_max + 2, 0.0,  true);  // key: draft steps,  1 .. n_max + 1

    n_cur = params.n_start >= 0 ? params.n_start : 1;
    n_cur = std::clamp(n_cur, params.n_min, params.n_max);
    left  = params.block;
}

double common_spec_auto::epsilon() const {
    return params.eps_min + (params.eps_max - params.eps_min) * std::exp(-(double) decisions_since_regime / 8.0);
}

double common_spec_auto::rebuild_ms() const {
    return std::max(0.0, rebuild);
}

double common_spec_auto::verify_ms(int32_t w) const {
    const double t = verify.eval(w);
    return std::isnan(t) ? 1.0 : t;
}

double common_spec_auto::draft_ms(int32_t s) const {
    if (s <= 0) {
        return 0.0;
    }
    const double t = draft.eval(s);
    return std::isnan(t) ? PRIOR_DRAFT_MS * s : t;
}

common_spec_auto_plan common_spec_auto::plan(int32_t limit, bool shadow_ok) {
    common_spec_auto_plan res;
    res.n_verify = std::max<int32_t>(0, std::min(n_cur, limit));
    res.n_req    = res.n_verify;

    // one more token than verified: shows whether the next position would be accepted
    if (shadow_ok && res.n_verify == n_cur && n_cur < params.n_max && n_cur + 1 <= limit) {
        const double floor  = n_cur == 0 ? SHADOW_FLOOR0  : SHADOW_FLOOR;
        const double budget = n_cur == 0 ? SHADOW_BUDGET0 : SHADOW_BUDGET;
        const double step   = std::max(1e-3, draft_ms(n_cur + 1) - draft_ms(n_cur));
        const double cap    = budget * expected_ms(n_cur) / step;
        const bool   near   = rate_up() >= SHADOW_NEAR * rate(n_cur);
        const double want   = near ? SHADOW_HALF / (SHADOW_HALF + r[n_cur + 1].evidence()) : 0.0;
        const double p      = std::min(std::max(want, floor), cap);
        if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p) {
            res.n_req = n_cur + 1;
        }
    }
    return res;
}

void common_spec_auto::fill_probs(bool slot_only, std::vector<double> & pr, std::vector<double> & pd) const {
    const int32_t n_pos = (int32_t) r.size();
    pr.assign(n_pos, 1.0);
    pd.assign(n_pos, 1.0);
    for (int32_t k = 1; k < n_pos; ++k) {
        // unseen: the drafter continues as at the last position
        const double vd = slot_only && d[k].slot.n > 0 ? d[k].slot.v : d[k].value(pd[k - 1]);
        pd[k] = std::min(pd[k - 1], vd);
        // unseen: the prior (a share of the position before); never above the position before or the drafting
        const double prior = k == 1 ? PRIOR_R1 : pr[k - 1] * PRIOR_RATIO;
        const double vr    = slot_only && r[k].slot.n > 0 ? r[k].slot.v : r[k].value(prior);
        pr[k] = std::max(0.0, std::min({ vr, pr[k - 1], pd[k] }));
    }
}

void common_spec_auto::ensure_probs() const {
    if (!probs_ok) {
        fill_probs(false, pr_cur, pd_cur);
        probs_ok = true;
    }
}

double common_spec_auto::prob_d(int32_t k) const {
    if (k <= 0) {
        return 1.0;
    }
    ensure_probs();
    return pd_cur[std::min<int32_t>(k, (int32_t) pd_cur.size() - 1)];
}

double common_spec_auto::prob_r(int32_t k) const {
    if (k <= 0) {
        return 1.0;
    }
    ensure_probs();
    return pr_cur[std::min<int32_t>(k, (int32_t) pr_cur.size() - 1)];
}

double common_spec_auto::tokens_of(int32_t n, const std::vector<double> & pr) const {
    double e = 1.0;
    for (int32_t k = 1; k <= n && k < (int32_t) pr.size(); ++k) {
        e += pr[k];
    }
    return e;
}

double common_spec_auto::ms_of(int32_t n, const std::vector<double> & pd) const {
    n = std::min<int32_t>(n, (int32_t) pd.size() - 1);
    if (n <= 0) {
        return verify_ms(1);
    }
    // j tokens drafted with probability P(drafted >= j) - P(drafted >= j + 1); a draft that stops early ran one step
    // more than it produced
    double t = 0.0;
    for (int32_t j = 0; j <= n; ++j) {
        const double p = j < n ? pd[j] - pd[j + 1] : pd[n];
        if (p <= 0.0) {
            continue;
        }
        const int32_t steps = j < n ? j + 1 : n;
        t += p * (draft_ms(steps) + verify_ms(j + 1));
    }
    return t;
}

double common_spec_auto::expected_tokens(int32_t n) const {
    ensure_probs();
    return tokens_of(n, pr_cur);
}

double common_spec_auto::expected_ms(int32_t n) const {
    ensure_probs();
    return ms_of(n, pd_cur);
}

double common_spec_auto::rate(int32_t n) const {
    const double t = expected_ms(n);
    return t > 0.0 ? expected_tokens(n) / t : 0.0;
}

double common_spec_auto::rate_up() const {
    // The acceptance one position past the current length is sampled sparsely here (shadow drafts) and densely once
    // the length moves there, so a low estimate persists and a high one is corrected at once: judged at face value it
    // reads low on average (by about half a standard error in the synthetic tests). It is judged with half a standard
    // error added (at most up to the position before it), so an uncertain next length gets tried and then measured
    // directly; at an exact tie this leans towards the longer length.
    const int32_t k = n_cur + 1;
    const double  t = expected_ms(k);
    if (t <= 0.0) {
        return 0.0;
    }
    const double p     = prob_r(k);
    const double n_eff = k < (int32_t) r.size() ? r[k].evidence() : 0.0;
    const double se    = std::sqrt(std::max(p * (1.0 - p), 0.01) / std::max(1.0, n_eff));
    const double bonus = std::max(0.0, std::min(UP_BONUS_SE * se, prob_r(k - 1) - p));
    return (expected_tokens(k) + bonus) / t;
}

int32_t common_spec_auto::block_len(int32_t n) const {
    // a block long enough that the graph rebuild of a move costs at most REBUILD_SHARE of its time: where a rebuild is
    // dear against a window, the width changes less often
    const double t = std::max(1e-3, expected_ms(n));
    const double b = std::ceil(rebuild_ms() / (REBUILD_SHARE * t));
    return (int32_t) std::clamp<double>(b, params.block, MAX_BLOCK);
}

double common_spec_auto::rate_over_block(int32_t n, bool up) const {
    // a move pays one graph rebuild, spread over the block it then runs for
    const double b = block_len(n);
    const double t = expected_ms(n);
    const double e = up ? rate_up() * t : expected_tokens(n);
    return b * e / (b * t + rebuild_ms());
}

int32_t common_spec_auto::best_measured() const {
    // judged on the slot's own estimates: between requests there is no request evidence, and the prior would only pull
    // the well-measured slot values down. Only widths measured well count: a few lucky windows at a width (a probe, a
    // move at the end of a request) would otherwise start the next request there
    std::vector<double> pr, pd;
    fill_probs(true, pr, pd);
    int32_t best   = -1;
    double  best_r = -1.0;
    for (int32_t n = params.n_min; n <= params.n_max; ++n) {
        if (n + 1 >= (int32_t) verify.n.size() || verify.n[n + 1] < START_TIMES) {
            continue;
        }
        bool seen = true;
        for (int32_t k = 1; k <= n && seen; ++k) {
            seen = r[k].slot.n >= START_SAMPLES;
        }
        if (!seen) {
            continue;
        }
        const double t = ms_of(n, pd);
        const double v = t > 0.0 ? tokens_of(n, pr) / t : 0.0;
        if (v > best_r) {
            best_r = v;
            best   = n;
        }
    }
    return best;
}

void common_spec_auto::add_rebuild(double x, double t_ref) {
    // x: the window's verify time over the width's usual time (signed)
    if (rebuild_n < 3) {
        rebuild_first[rebuild_n++] = x;
        if (rebuild_n == 1) {
            rebuild = std::min(x, REBUILD_FIRST * t_ref);
        } else if (rebuild_n == 2) {
            rebuild = std::min(rebuild_first[0], rebuild_first[1]);
        } else {
            const double a = rebuild_first[0], b = rebuild_first[1], c = rebuild_first[2];
            rebuild = std::max(std::min(a, b), std::min(std::max(a, b), c)); // the median
        }
        return;
    }
    // a sample whose window is far from the expected one (usual time + rebuild) is an outlier unless it repeats
    const double expect = t_ref + rebuild_ms();
    const double ratio  = (t_ref + x) / std::max(1e-3, expect);
    if (ratio > OUTLIER || ratio < 1.0 / OUTLIER) {
        if (++rebuild_run < OUTLIER_RUN) {
            return;
        }
    } else {
        rebuild_run = 0;
    }
    rebuild_n++;
    const double a = std::max(0.2, 1.0 / rebuild_n);
    rebuild += a * (x - rebuild);
}

void common_spec_auto::reset_shift() {
    cus_dn = cus_up = 0.0;
    cus_dn_n = cus_up_n = 0;
    cus_dn_sum = cus_up_sum = 0.0;
}

void common_spec_auto::regime_change(const char * why) {
    last_regime = why;
    regimes++;
    decisions_since_regime = 0;
}

void common_spec_auto::set_width(int32_t n, int32_t len) {
    if (n != n_cur) {
        n_cur    = n;
        switched = true;
        switches++;
    }
    left = len;
}

void common_spec_auto::on_request() {
    // a probe cut short by the request's end: back to the width it left
    if (probing && n_home != n_cur) {
        n_cur = n_home;
        switches++;
    }
    first      = true;
    probing    = false;
    prev_key   = -1; // the request's first window follows the prompt, at another shape
    shape_lost = false;
    probs_ok   = false;
    reset_shift();
    for (auto & e : r) { e.new_request(); }
    for (auto & e : d) { e.new_request(); }
    // the request starts at the best width measured so far (the request's first window rebuilds the graph anyway); a
    // cold slot keeps its conservative start
    if (warm) {
        const int32_t b = best_measured();
        if (b >= 0 && b != n_cur) {
            n_cur = b;
            switches++;
        }
    }
    switched = false;
    left     = params.block;
    warm     = true;
}

void common_spec_auto::observe(const common_spec_auto_window & w) {
    windows++;
    probs_ok = false;

    const int32_t plan_verify = std::max(0, w.n_verify);
    const bool    shadowed    = w.n_req > plan_verify;
    const double  p0          = r[1].req_v; // the request's estimate of the first position before this window
    const int32_t p0_n        = r[1].req_n;

    // acceptance and drafting per position
    for (int32_t k = 1; k <= w.n_req && k < (int32_t) d.size(); ++k) {
        d[k].add(w.n_drafted >= k ? 1.0 : 0.0, windows);
    }
    double x1 = -1.0; // the first position's sample, if it got one
    for (int32_t k = 1; k <= plan_verify && k < (int32_t) r.size(); ++k) {
        const double x = w.n_accepted >= k ? 1.0 : 0.0;
        r[k].add(x, windows);
        x1 = k == 1 ? x : x1;
    }
    if (shadowed && w.n_req < (int32_t) r.size()) {
        // the position past the verified ones: not reached (a verified token rejected, or not drafted), or the
        // shadow token against the target's next token
        double x = -1.0;
        if (w.n_accepted < plan_verify || w.n_drafted < w.n_req) {
            x = 0.0;
        } else if (w.shadow >= 0) {
            x = w.shadow > 0 ? 1.0 : 0.0;
        }
        // shadow < 0 with every verified token accepted: the window ended before the next token was known
        if (x >= 0.0) {
            r[w.n_req].add(x, windows);
            x1 = w.n_req == 1 ? x : x1;
        }
    }

    // the text changed within the request (see SHIFT_H): the request's estimates restart from the recent samples, so
    // the width follows within a few windows (down to 0 or back from it)
    if (x1 >= 0.0 && p0_n >= SHIFT_MIN) {
        const double p  = std::clamp(p0, 0.02, 0.98);
        const double pd = std::max(0.01, p - SHIFT_STEP);
        const double pu = std::min(0.99, p + SHIFT_STEP);
        const bool   acc = x1 > 0.5;
        cus_dn = std::max(0.0, cus_dn + (acc ? std::log(pd / p) : std::log((1.0 - pd) / (1.0 - p))));
        cus_up = std::max(0.0, cus_up + (acc ? std::log(pu / p) : std::log((1.0 - pu) / (1.0 - p))));
        cus_dn_n   = cus_dn > 0.0 ? cus_dn_n + 1 : 0;
        cus_dn_sum = cus_dn > 0.0 ? cus_dn_sum + x1 : 0.0;
        cus_up_n   = cus_up > 0.0 ? cus_up_n + 1 : 0;
        cus_up_sum = cus_up > 0.0 ? cus_up_sum + x1 : 0.0;
        if (cus_dn > SHIFT_H || cus_up > SHIFT_H) {
            const bool    dn  = cus_dn > SHIFT_H;
            const int32_t cnt = dn ? cus_dn_n : cus_up_n;
            const double  m   = (dn ? cus_dn_sum : cus_up_sum) / std::max(1, cnt);
            for (auto & e : r) { e.restart(windows); }
            for (auto & e : d) { e.restart(windows); }
            r[1].req_v = m;
            r[1].fast  = m;
            r[1].req_n = std::clamp<int32_t>(cnt, 1, (int32_t) W_REQ);
            shifts++;
            left = std::min(left, 1); // decide at once
            reset_shift();
        }
    }

    // times: the first window of a request (prompt catch-up in its draft) does not count; a window whose verify width
    // differs from the previous window's (a move, a draft capped by the token budget or stopped early), or that
    // follows a shared batch, measures the graph rebuild instead
    const int32_t key     = w.n_verified + 1;
    const bool    rebuilt = switched || shape_lost || (prev_key >= 0 && key != prev_key);
    prev_key   = key;
    shape_lost = !w.cost_ok;
    if (w.cost_ok && w.t_window_ms > 0.0 && !first) {
        const double t_v = w.t_window_ms - std::max(0.0, w.t_draft_ms);
        if (t_v > 0.0) {
            last_cost_at = windows; // a usable time (a rebuild sample too)
        }
        if (rebuilt) {
            if (t_v > 0.0 && key < (int32_t) verify.v.size() && verify.n[key] >= 3) {
                add_rebuild(t_v - verify.v[key], verify.v[key]);
            }
        } else {
            if (t_v > 0.0 && key < (int32_t) verify.v.size() && verify.admit(key, t_v)) {
                verify.add(key, t_v, ALPHA_COST);
                verify.at[key] = windows;
                // the current width's time against its value when it had settled: when it moved by COST_JUMP, every
                // width's time probably moved (a longer context, another load on the device, a warmer cache), and by
                // how much depends on the width. The others then count as unmeasured: they are extrapolated from this
                // one until measured, and the neighbours are measured at the next decisions
                if (key == n_cur + 1 && verify.n[key] >= 3) {
                    if (key != ref_key) {
                        ref_key = key;
                        ref_v   = verify.v[key];
                    } else {
                        const double ratio = verify.v[key] / ref_v;
                        if (ratio > COST_JUMP || ratio < 1.0 / COST_JUMP) {
                            for (int32_t k = 0; k < (int32_t) verify.v.size(); ++k) {
                                if (k != key) {
                                    verify.n[k]  = 0;
                                    verify.at[k] = std::numeric_limits<int64_t>::min() / 2;
                                }
                            }
                            ref_v = verify.v[key];
                            // the rebuild cost moved with the times: it is measured afresh (robust start again)
                            rebuild_n   = 0;
                            rebuild_run = 0;
                            regime_change("cost");
                        }
                    }
                }
            }
            if (w.t_draft_ms > 0.0 && w.n_req > 0) {
                const int32_t steps = w.n_drafted < w.n_req ? w.n_drafted + 1 : w.n_req;
                if (steps < (int32_t) draft.v.size() && draft.admit(steps, w.t_draft_ms)) {
                    draft.add(steps, w.t_draft_ms, ALPHA_COST);
                    draft.at[steps] = windows;
                }
            }
        }
    }
    switched = false;
    first    = false;

    if (--left <= 0) {
        decide();
    }
}

int32_t common_spec_auto::best_move(bool known_only) const {
    // the best move over the next block, a rebuild paid: any shorter length (its positions are all measured), or one
    // longer (judged optimistically, see rate_up); known_only: only to widths whose verify time was measured
    auto ok = [&](int32_t m) {
        return m >= params.n_min && m <= params.n_max && (!known_only || verify.known(m + 1));
    };
    int32_t target = n_cur;
    double  best   = rate(n_cur) * (1.0 + params.min_gain);
    for (int32_t m = params.n_min; m < n_cur; ++m) {
        if (!ok(m)) {
            continue;
        }
        const double v = rate_over_block(m, false);
        if (v > best) {
            best   = v;
            target = m;
        }
    }
    if (ok(n_cur + 1)) {
        const double v = rate_over_block(n_cur + 1, true);
        if (v > best) {
            best   = v;
            target = n_cur + 1;
        }
    }
    return target;
}

void common_spec_auto::decide() {
    decisions_since_regime++;

    if (probing) {
        probing = false;
        set_width(n_home, block_len(n_home));
        return;
    }

    // no usable time lately (the slot shares every batch with other slots or prompts): a probe would measure nothing.
    // The acceptance is still measured, so the width may move among the widths whose times are known (a slot at width
    // 0 resumes drafting this way); with none known it holds
    if (windows - last_cost_at > 4 * (int64_t) (params.block + params.probe)) {
        const int32_t target = best_move(true);
        set_width(target, target == n_cur ? params.block : block_len(target));
        return;
    }

    auto in_range = [&](int32_t n) { return n >= params.n_min && n <= params.n_max; };

    // a neighbour whose verify time was never measured: measure it before moving. A longer one need not be once two
    // widths are measured: the line through them predicts it, and a move there measures it (and is undone if wrong)
    int32_t n_known = 0;
    for (int32_t k = 0; k < (int32_t) verify.n.size(); ++k) {
        n_known += verify.known(k) ? 1 : 0;
    }
    for (int32_t nb : { n_cur + 1, n_cur - 1 }) {
        if (nb == n_cur + 1 && n_known >= 2) {
            continue;
        }
        if (in_range(nb) && !verify.known(nb + 1)) {
            probing = true;
            n_home  = n_cur;
            set_width(nb, params.probe);
            return;
        }
    }

    const int32_t target = best_move(false);

    // probe a neighbour of the target: an old estimate first (a never measured one counts as old: this measures the
    // longer neighbour of the target, the frontier, before the line through the measured widths has to predict it,
    // which a step in the verify time between narrow widths makes unreliable), else at random
    int32_t pick = -1;
    int64_t oldest = std::numeric_limits<int64_t>::max();
    for (int32_t nb : { target - 1, target + 1 }) {
        if (!in_range(nb)) {
            continue;
        }
        const int64_t at = verify.at[nb + 1];
        if (windows - at > params.stale && at < oldest) {
            oldest = at;
            pick   = nb;
        }
    }
    if (pick < 0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) < epsilon()) {
        int32_t cand[2];
        int32_t n_cand = 0;
        for (int32_t nb : { target - 1, target + 1 }) {
            if (in_range(nb)) {
                cand[n_cand++] = nb;
            }
        }
        if (n_cand > 0) {
            pick = cand[std::uniform_int_distribution<int32_t>(0, n_cand - 1)(rng)];
        }
    }
    if (pick >= 0) {
        probing = true;
        n_home  = target;
        set_width(pick, params.probe);
        return;
    }
    set_width(target, block_len(target));
}

std::string common_spec_auto::describe() const {
    std::string s;
    char buf[200];
    snprintf(buf, sizeof(buf), "width %d%s, %lld windows, %lld switches, rebuild %.1f ms, %lld regime changes (last: "
             "%s), %lld shifts, probe probability %.3f |", n_cur, probing ? " (probe)" : "", (long long) windows,
             (long long) switches, rebuild_ms(), (long long) regimes, last_regime, (long long) shifts, epsilon());
    s += buf;
    s += " acc/pos";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) r.size(); ++k) {
        snprintf(buf, sizeof(buf), r[k].evidence() > 0 ? " %.2f" : " (%.2f)", prob_r(k));
        s += buf;
    }
    s += " (slot";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) r.size(); ++k) {
        snprintf(buf, sizeof(buf), r[k].slot.n > 0 ? " %.2f" : " -", r[k].slot.v);
        s += buf;
    }
    s += ") | drafted/pos";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) d.size(); ++k) {
        snprintf(buf, sizeof(buf), d[k].evidence() > 0 ? " %.2f" : " (%.2f)", prob_d(k));
        s += buf;
    }
    s += " | verify ms/width";
    for (int32_t w = 1; w <= params.n_max + 1; ++w) {
        const double t = verify.eval(w);
        snprintf(buf, sizeof(buf), verify.known(w) ? " %.1f" : " (%.1f)", std::isnan(t) ? 0.0 : t);
        s += buf;
    }
    s += " | draft ms/steps";
    for (int32_t k = 1; k <= params.n_max + 1; ++k) {
        snprintf(buf, sizeof(buf), draft.known(k) ? " %.2f" : " (%.2f)", draft_ms(k));
        s += buf;
    }
    s += " | tok/s by length";
    for (int32_t n = params.n_min; n <= params.n_max; ++n) {
        snprintf(buf, sizeof(buf), " %d:%.1f", n, 1000.0 * rate(n));
        s += buf;
    }
    return s;
}
