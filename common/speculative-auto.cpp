#include "speculative-auto.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

//
// acceptance
//

// the slot's long-run estimate follows all its windows slowly; a request's own estimate is the mean of its first
// samples, then a moving average over ~ALPHA_REQ^-1 samples: long enough that near ties between two widths do not flip
// on noise in a long request, while jumps are left to the shift test below
static constexpr double ALPHA_ACC   = 0.03;
// where a request starts: the slot's history over more requests (a single low-acceptance request must not set it)
static constexpr double ALPHA_LONG = 0.005;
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
static constexpr int32_t SHIFT_RESTART_N = 4;
// in the blend: the prior counts as PRIOR_W windows, the slot's history as at most K_SLOT, the request as at most W_REQ
static constexpr double PRIOR_W     = 2.0;
static constexpr double K_SLOT      = 4.0;
static constexpr double W_REQ       = 48.0;
// the prior: conservative (a cold slot does not draft long on hope)
static constexpr double PRIOR_R1    = 0.5;   // the first position
static constexpr double PRIOR_RATIO = 0.6;   // each next position, relative to the one before

// a request's start width: the slot's best among the widths whose positions it has seen START_SAMPLES times or more
// each and whose time it can predict from two widths measured (a lucky handful of windows does not count)
static constexpr int32_t START_SAMPLES = 8;

//
// costs
//

// Window times as a GPU delivers them are noisy (+-10 % per window), have outliers (a queue stall, a slow draft call),
// and the windows after a change of the verify width are slower than the settled ones (the graph rebuild, then
// warm-up). So: the first SETTLE windows after any change of the verify width (a request's start, a move, a draft
// capped or stopped early, a shared batch) are not time samples; they measure the switch's penalty. The draft call
// counts from its second window at the same number of steps
static constexpr int32_t SETTLE   = 3;
static constexpr int32_t SETTLE_D = 1;
// each key's location: median start (the smaller of two: outliers are slow), then Huber steps (HUBER scales) at rate
// ALPHA_COST (~66 samples of memory: with 10 % noise its standard error is ~1.2 %); a sample more than FAR away is
// left out unless FAR_RUN in a row (the same way): then the cost changed and the key restarts from them. FAR_RUN 5:
// with one window in 20 slowed by other work, 3 in a row happened about once per 8,000 windows and moved the key to
// the slowed level (5 in a row: about once per 3 million)
static constexpr double  ALPHA_COST = 0.03;
static constexpr double  HUBER      = 1.5;
static constexpr double  FAR        = 0.3;
static constexpr int32_t FAR_RUN    = 5;
static constexpr double  N_EFF_MAX  = (2.0 - ALPHA_COST) / ALPHA_COST;
// a width not measured for a while may sit at an old cost level (the device's cost drifts: a longer context, clocks,
// other load): its samples' weight halves every AGE_MEM windows, so the line's level and slope come from the widths
// measured lately, and a width not measured for AGE_RESTART windows starts afresh when measured again
static constexpr double  AGE_MEM     = 512.0;
static constexpr int64_t AGE_RESTART = 2048;
// The times across widths are pooled: verify time = a + b w over the widths >= 2, draft time = c0 + c1 s, b and c1 >=
// 0, weighted by each key's samples. A width rarely used is then predicted from all the windows, not from a few probes.
// With one key measured: the verify time grows by SLOPE_PRIOR per width (between a flat device and host-bound experts),
// the draft time is proportional to the steps; either with a standard error of SINGLE_SE of the value per key away.
// Width 1 (no draft: a single token, other kernels on a device, and the draft head loaded) has its own estimate once
// it has W1_MIN steady windows; before that the line's value stands in (on a device it is the higher one) with a
// relative standard error of W1_SE
static constexpr double  SLOPE_PRIOR = 0.25;
static constexpr double  SINGLE_SE   = 0.25;
static constexpr int32_t W1_MIN      = 8;
static constexpr double  W1_SE       = 0.15;
// a probe of width 0 first times PROBE0_FIRST windows past its settling ones (see decide)
static constexpr int32_t PROBE0_FIRST = 2;
// Each width's own steady samples pull its time away from the line: the estimate is the samples' location and the
// line's value weighted n_eff : K_SHRINK. A width used a lot is judged on its own windows (a device's times need not
// grow with the width: kernels change with the batch), one used rarely on the line. The line's own error at a width
// counts its misfit: how far the measured widths sit from it beyond their noise
static constexpr double  K_SHRINK    = 8.0;
// with no time sample at all: a draft step costs this
static constexpr double  PRIOR_DRAFT_MS = 1.0;

// the switch penalty (the settling windows' time over the settled estimate) starts robustly: the first sample counts
// for at most PENALTY_FIRST of a settling window's time each, then the smaller of two, then the median of three; then
// a signed moving average without the samples whose settling time is more than OUTLIER from the expected one (unless
// OUTLIER_RUN in a row)
static constexpr double  PENALTY_FIRST = 0.25;
static constexpr double  OUTLIER       = 1.3;
static constexpr int32_t OUTLIER_RUN   = 3;

//
// decisions
//

// a move needs a predicted gain above Z standard errors of that gain (acceptance and cost estimates) plus the switch
// penalty spread over AMORT windows (about a request) plus min_gain. Width 0 needs clear evidence: Z_ZERO, and at
// least ZERO_MIN samples of the first position in the request; leaving it needs little (Z_FROM_ZERO)
static constexpr double  Z_MOVE      = 1.0;
static constexpr double  Z_ACC       = 0.5; // the share of the acceptance's standard error in a move's test
// exploration: a width whose point estimate wins but whose test fails for want of its own samples (fewer than
// EXPLORE_MIN) is probed, at most once per EXPLORE_GAP windows; a stale neighbour is probed only when it is near (its
// point estimate within NEAR_STALE of the current width's)
static constexpr int32_t EXPLORE_MIN = 5;
static constexpr int64_t EXPLORE_GAP = 48;
static constexpr double  NEAR_STALE  = 0.05;
static constexpr double  Z_ZERO      = 2.0;
static constexpr double  Z_FROM_ZERO = 0.5;
static constexpr int32_t ZERO_MIN    = 16;
// ... but only while 0's predicted gain is below ZERO_GAP: a larger gap (a small target whose draft model costs nearly
// as much as it does) is judged like any other move, or the slot drafts at a loss for want of evidence
static constexpr double  ZERO_GAP    = 0.05;
static constexpr double  AMORT       = 48.0;
// quitting: the best drafted width's predicted rate below width 0's by QUIT_MARGIN at every decision over QUIT_AFTER
// windows at width 0 turns drafting off; a burst at the best drafted width comes after QUIT_FIRST windows, then twice
// as many after each failed one (at most QUIT_MAX), back to QUIT_FIRST on a new request and a cost regime change.
// While off, shadow drafts get QUIT_BUDGET of the time (with a cheap drafter still a sample every few windows, with a
// dear one about none)
static constexpr double  QUIT_MARGIN = 0.05;
static constexpr int64_t QUIT_AFTER  = 16;
static constexpr int64_t QUIT_FIRST  = 256;
static constexpr int64_t QUIT_MAX    = 8192;
static constexpr double  QUIT_BUDGET = 0.005;
// ... only where a draft call of one step costs QUIT_DEAR of a width-0 window or more: with a cheaper one the shadows
// (at most SHADOW_BUDGET0 of the time) bring drafting back within a few dozen windows, which bursts 256 windows apart
// would not
static constexpr double  QUIT_DEAR   = 0.25;
// a shadow's extra time at width 0: a moving average over ~5 shadows
static constexpr double  ALPHA_SHADOW0 = 0.2;
// the cold phase (a slot's first request, and the COLD_REGIME windows after a cost regime change): decisions every
// COLD_BLOCK windows and more shadow drafts, so the slot finds its width within its first request
static constexpr int32_t COLD_BLOCK  = 2;
static constexpr int64_t COLD_REGIME = 64;
// a request starts at 0 only when the slot ended the last one there and 0 is ahead of every other width by this
static constexpr double  ZERO_START  = 0.05;
// the up-move adds this many standard errors of the next position's acceptance (see rate_up)
static constexpr double UP_BONUS_SE = 0.5;
// the block after a move: long enough that the switch penalty costs at most this share of it, at most MAX_BLOCK
static constexpr double REBUILD_SHARE = 1.0;
static constexpr double MAX_BLOCK     = 32.0;

// shadow drafts: frequent while the next position has little evidence and the next length is within SHADOW_NEAR of
// the current one (only then can its acceptance change the choice), else SHADOW_FLOOR; never more than SHADOW_BUDGET
// of the window time (SHADOW_BUDGET0 in the cold phase). At width 0 they are the way back to drafting short of a
// burst: as many as SHADOW_BUDGET0 of the time allows (QUIT_BUDGET once drafting is off), at most SHADOW_MAX0 of the
// windows, each priced at its measured extra time (a draft call in a window that has none, a drafter caught up, the
// window after it): with a draft step a few % of a window that is many shadows, with a draft step near a window's
// time a few
static constexpr double SHADOW_HALF    = 2.0;
static constexpr double SHADOW_FLOOR   = 0.05;
static constexpr double SHADOW_BUDGET  = 0.005;
static constexpr double SHADOW_BUDGET0 = 0.03;
static constexpr double SHADOW_MAX0    = 0.4;
static constexpr double SHADOW_NEAR    = 0.95;

//
// rkey
//

static double median_of(const double * x, int32_t n, double * tmp) {
    std::copy(x, x + n, tmp);
    std::sort(tmp, tmp + n);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

bool common_spec_auto::rkey::add(double y, int64_t now) {
    if (n > 0 && now - at > AGE_RESTART) {
        n     = 0; // not measured for long: its old value may sit at another cost level
        far_n = 0;
    }
    at = now;
    double tmp[5];
    if (n < 5) {
        buf[n++] = y;
        m = n == 2 ? std::min(buf[0], buf[1]) : median_of(buf, n, tmp);
        if (n >= 3) {
            double dev[5];
            for (int32_t i = 0; i < n; ++i) {
                dev[i] = std::fabs(buf[i] - m);
            }
            s = std::max(1.4826 * median_of(dev, n, tmp), 0.02 * std::fabs(m));
        } else {
            s = 0.1 * std::fabs(m);
        }
        far_n = 0;
        return false;
    }
    const double r = y - m;
    if (std::fabs(r) > FAR * std::fabs(m)) {
        // far: left out, unless a run of them (on the same side) shows a real change
        if (far_n > 0 && (far[0] > m) != (y > m)) {
            far_n = 0;
        }
        far[far_n++] = y;
        if (far_n >= FAR_RUN) {
            double f[FAR_RUN];
            std::copy(far, far + FAR_RUN, f);
            n     = 0;
            far_n = 0;
            for (int32_t i = 0; i < FAR_RUN; ++i) {
                add(f[i], now);
            }
            return true;
        }
        return false;
    }
    far_n = 0;
    n++;
    const double a = std::max(ALPHA_COST, 1.0 / n);
    const double c = HUBER * std::max(s, 0.02 * std::fabs(m));
    m += a * std::clamp(r, -c, c);
    // the scale: 1.2533 E|r| is the standard deviation of a normal sample; |r| capped so outliers do not inflate it
    s += a * (1.2533 * std::min(std::fabs(r), 3.0 * s) - s);
    s  = std::max(s, 0.01 * std::fabs(m));
    return false;
}

double common_spec_auto::rkey::n_eff() const {
    return std::min<double>(n, N_EFF_MAX);
}

double common_spec_auto::rkey::weight(int64_t now) const {
    const double age = (double) std::max<int64_t>(0, now - at);
    return n_eff() * std::exp2(-age / AGE_MEM);
}

double common_spec_auto::own_weight(const rkey & k) const {
    if (k.n <= 0) {
        return 0.0;
    }
    const double w = k.weight(windows);
    return w / (w + K_SHRINK);
}

//
// line
//

double common_spec_auto::line::eval(double x) const {
    if (keys == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (keys == 1) {
        return prop ? ym * x / std::max(1e-9, xm) : ym * std::max(0.3, 1.0 + SLOPE_PRIOR * (x - xm));
    }
    return std::max(1e-3, ym + b * (x - xm));
}

double common_spec_auto::line::var_level() const {
    const double s = s_rel * std::fabs(ym);
    return s * s / std::max(1.0, sw);
}

double common_spec_auto::line::var_slope() const {
    if (keys == 1) {
        // the prior's error per key: of the value per step for a proportional line (draft), of the value otherwise
        const double unit = prop ? std::fabs(ym) / std::max(1.0, xm) : std::fabs(ym);
        return (SINGLE_SE * unit) * (SINGLE_SE * unit);
    }
    const double s = s_rel * std::fabs(ym);
    return s * s / std::max(1e-9, sxx);
}

double common_spec_auto::line::se_at(double x) const {
    return std::sqrt(var_level() + (x - xm) * (x - xm) * var_slope());
}

double common_spec_auto::line::se_diff(double x1, double x2) const {
    return std::fabs(x1 - x2) * std::sqrt(var_slope());
}

void common_spec_auto::fit(const std::vector<rkey> & k, int32_t lo, bool prop, line & out) const {
    out      = line{};
    out.prop = prop;
    double sw = 0.0, sx = 0.0, sy = 0.0, srel = 0.0;
    for (int32_t i = lo; i < (int32_t) k.size(); ++i) {
        if (k[i].n <= 0) {
            continue;
        }
        const double w = k[i].weight(windows);
        sw   += w;
        sx   += w * i;
        sy   += w * k[i].m;
        srel += w * k[i].s / std::max(1e-6, std::fabs(k[i].m));
        out.keys++;
    }
    if (out.keys == 0) {
        return;
    }
    sw        = std::max(sw, 1e-9);
    out.sw    = sw;
    out.xm    = sx / sw;
    out.ym    = sy / sw;
    out.s_rel = std::clamp(srel / sw, 0.01, 1.0);
    double sxx = 0.0, sxy = 0.0;
    for (int32_t i = lo; i < (int32_t) k.size(); ++i) {
        if (k[i].n <= 0) {
            continue;
        }
        const double w = k[i].weight(windows);
        sxx += w * (i - out.xm) * (i - out.xm);
        sxy += w * (i - out.xm) * (k[i].m - out.ym);
    }
    out.sxx = sxx;
    out.b   = out.keys >= 2 && sxx > 1e-9 ? std::max(0.0, sxy / sxx) : 0.0;
    // misfit: the keys' spread around the line beyond what their noise explains
    if (out.keys >= 2) {
        double rss = 0.0, noise = 0.0;
        for (int32_t i = lo; i < (int32_t) k.size(); ++i) {
            if (k[i].n <= 0) {
                continue;
            }
            const double w = k[i].weight(windows);
            const double e = k[i].m - (out.ym + out.b * (i - out.xm));
            rss   += w * e * e;
            noise += k[i].s * k[i].s;
        }
        out.misfit = std::sqrt(std::max(0.0, (rss - noise) / sw));
    }
}

//
// ema, pos_est
//

void common_spec_auto::ema::add(double x, double alpha) {
    n++;
    const double a = std::max(alpha, 1.0 / n);
    v += a * (x - v);
}

void common_spec_auto::pos_est::add(double x, int64_t now) {
    slot.add(x, ALPHA_ACC);
    slot_long.add(x, ALPHA_LONG);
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
    vkeys.assign(params.n_max + 2, {}); // verify width, 1 .. n_max + 1
    dkeys.assign(params.n_max + 2, {}); // draft steps,  1 .. n_max + 1

    n_cur = params.n_start >= 0 ? params.n_start : 1;
    n_cur = std::clamp(n_cur, params.n_min, params.n_max);
    left  = params.block;
    quit_backoff = QUIT_FIRST;
}

double common_spec_auto::shadow0_cost() const {
    // never below the draft call itself (before the first one is measured: just that; a server's upkeep of the drafter
    // and a catch-up come on top). The samples are signed, so window noise does not lift the average
    const double step = std::max(1e-3, draft_ms(1));
    return shadow0.n > 0 ? std::max(step, shadow0.v) : step;
}

int32_t common_spec_auto::burst_estimate(int32_t m, std::vector<double> & pr, double & rate_best) const {
    ensure_probs();
    pr.assign(pr_cur.size(), 0.0);
    pr[0] = 1.0;
    const int32_t top = (int32_t) pr.size() - 1;
    m = std::clamp<int32_t>(m, 1, std::min<int32_t>(top, (int32_t) burst_acc.size() - 1));
    for (int32_t k = 1; k <= m; ++k) {
        pr[k] = std::min(pr[k - 1], (burst_acc[k] + 0.5) / (burst_win + 1.0));
    }
    // the conditional acceptance of the last measured position carries on
    const double c = std::clamp(m >= 2 && pr[m - 1] > 1e-6 ? pr[m] / pr[m - 1] : pr[1], 0.0, 1.0);
    for (int32_t k = m + 1; k <= top; ++k) {
        pr[k] = pr[k - 1] * c;
    }
    int32_t best = -1;
    rate_best = 0.0;
    for (int32_t n = std::max<int32_t>(1, params.n_min); n <= params.n_max; ++n) {
        const double t = ms_of(n, pd_cur);
        const double v = t > 0.0 ? tokens_of(n, pr) / t : 0.0;
        if (v > rate_best) {
            rate_best = v;
            best      = n;
        }
    }
    return best;
}

double common_spec_auto::epsilon() const {
    return params.eps_min + (params.eps_max - params.eps_min) * std::exp(-(double) decisions_since_regime / 8.0);
}

double common_spec_auto::rebuild_ms() const {
    return std::max(0.0, penalty);
}

void common_spec_auto::ensure_fits() const {
    if (!fits_ok) {
        fit(vkeys, 2, false, vfit);
        fit(dkeys, 1, true,  dfit);
        // a draft line through the measured steps must not predict a negative fixed cost: then proportional
        if (dfit.keys >= 2 && dfit.ym - dfit.b * dfit.xm < 0.0) {
            double sxy = 0.0, sxx = 0.0;
            for (int32_t i = 1; i < (int32_t) dkeys.size(); ++i) {
                if (dkeys[i].n > 0) {
                    sxy += dkeys[i].weight(windows) * i * dkeys[i].m;
                    sxx += dkeys[i].weight(windows) * i * i;
                }
            }
            const double c1 = sxx > 0.0 ? sxy / sxx : 0.0;
            dfit.b  = c1;
            dfit.ym = c1 * dfit.xm; // value = c1 x
        }
        fits_ok = true;
    }
}

bool common_spec_auto::w1_measured() const {
    return vkeys[1].n >= W1_MIN;
}

double common_spec_auto::verify_ms(int32_t w) const {
    ensure_fits();
    if (w >= 2) {
        if (vfit.keys > 0) {
            const double v = vfit.eval(w);
            if (w < (int32_t) vkeys.size() && vkeys[w].n > 0) {
                const double wt = own_weight(vkeys[w]);
                return wt * vkeys[w].m + (1.0 - wt) * v;
            }
            return v;
        }
        if (vkeys[1].n > 0) {
            return vkeys[1].m * (1.0 + SLOPE_PRIOR * (w - 1));
        }
        return 1.0;
    }
    if (w1_measured()) {
        // never above width 2's time (one token is not dearer than two); a device whose single-token kernel is slower
        // than its two-token one would be priced too low at width 0 by this cap
        return vfit.keys > 0 ? std::min(vkeys[1].m, verify_ms(2)) : vkeys[1].m;
    }
    if (vfit.keys > 0) {
        return std::max(0.3 * vfit.eval(2), vfit.eval(1));
    }
    return vkeys[1].n > 0 ? vkeys[1].m : 1.0;
}

double common_spec_auto::verify_se(int32_t w) const {
    ensure_fits();
    if (w <= 1) {
        return w1_measured() ? vkeys[1].s / std::sqrt(vkeys[1].n_eff()) : W1_SE * verify_ms(1);
    }
    if (vfit.keys == 0) {
        return SINGLE_SE * verify_ms(w);
    }
    const double se_line = vfit.se_at(w);
    const double var_line = se_line * se_line + vfit.misfit * vfit.misfit;
    if (w < (int32_t) vkeys.size() && vkeys[w].n > 0) {
        const double wt  = own_weight(vkeys[w]);
        const double own = vkeys[w].s * vkeys[w].s / std::max(1e-9, vkeys[w].n_eff());
        return std::sqrt(wt * wt * own + (1.0 - wt) * (1.0 - wt) * var_line);
    }
    return std::sqrt(var_line);
}

double common_spec_auto::verify_se_diff(int32_t w1, int32_t w2) const {
    if (w1 == w2) {
        return 0.0;
    }
    ensure_fits();
    // each estimate is a_w own_w + (1 - a_w) L(w), L(w) = A + B (w - xm) the line. Their difference:
    //   a1 own1 - a2 own2 + (a2 - a1) A... written out: (1 - a1) L(w1) - (1 - a2) L(w2)
    //     = (a2 - a1) A + B [(1 - a1)(w1 - xm) - (1 - a2)(w2 - xm)]
    // with A and B uncorrelated (A at the weighted mean), the own locations independent, and each line value carrying
    // the line's misfit at its width
    if (std::min(w1, w2) >= 2 && vfit.keys >= 1) {
        auto own_var = [&](int32_t w) {
            const rkey & k = vkeys[w];
            return k.n > 0 ? k.s * k.s / std::max(1e-9, k.n_eff()) : 0.0;
        };
        const double a1 = own_weight(vkeys[w1]), a2 = own_weight(vkeys[w2]);
        const double cb = (1.0 - a1) * (w1 - vfit.xm) - (1.0 - a2) * (w2 - vfit.xm);
        const double mf = vfit.misfit * vfit.misfit;
        const double var = a1 * a1 * own_var(w1) + a2 * a2 * own_var(w2) + (a2 - a1) * (a2 - a1) * vfit.var_level() +
                           cb * cb * vfit.var_slope() + ((1.0 - a1) * (1.0 - a1) + (1.0 - a2) * (1.0 - a2)) * mf;
        return std::sqrt(var);
    }
    const double s1 = verify_se(w1), s2 = verify_se(w2);
    return std::sqrt(s1 * s1 + s2 * s2);
}

double common_spec_auto::draft_ms(int32_t s) const {
    if (s <= 0) {
        return 0.0;
    }
    ensure_fits();
    if (dfit.keys > 0) {
        double v = std::max(1e-3, dfit.eval(s));
        if (s < (int32_t) dkeys.size() && dkeys[s].n > 0) {
            const double wt = own_weight(dkeys[s]);
            v = wt * dkeys[s].m + (1.0 - wt) * v;
        }
        return v;
    }
    return PRIOR_DRAFT_MS * s;
}

common_spec_auto_plan common_spec_auto::plan(int32_t limit, bool shadow_ok) {
    common_spec_auto_plan res;
    res.n_verify = std::max<int32_t>(0, std::min(n_cur, limit));
    res.n_req    = res.n_verify;

    // one more token than verified: shows whether the next position would be accepted. Not while width 0 is probed:
    // its windows are to time the target alone
    if (shadow_ok && res.n_verify == n_cur && n_cur < params.n_max && n_cur + 1 <= limit && !(probing && n_cur == 0)) {
        // in the cold phase (see is_cold) the next position is worth more samples: the width-0 budget. At width 0 a
        // shadow is priced at its measured extra time, and gets less of the time once drafting is off
        const double budget = n_cur == 0 ? (quit ? QUIT_BUDGET : SHADOW_BUDGET0) :
                              (is_cold() ? SHADOW_BUDGET0 : SHADOW_BUDGET);
        const double step   = n_cur == 0 ? shadow0_cost() : std::max(1e-3, draft_ms(n_cur + 1) - draft_ms(n_cur));
        const double cap    = budget * expected_ms(n_cur) / step;
        bool near = rate_up() >= SHADOW_NEAR * rate(n_cur);
        if (near && warm && r[n_cur + 1].slot.n >= START_SAMPLES) {
            // the slot's long run says whether the next length is ever competitive here
            fill_probs(true, pr_slot, pd_slot);
            const double tu = ms_of(n_cur + 1, pd_slot), tc = ms_of(n_cur, pd_slot);
            near = tu > 0.0 && tc > 0.0 &&
                   tokens_of(n_cur + 1, pr_slot) / tu >= SHADOW_NEAR * tokens_of(n_cur, pr_slot) / tc;
        }
        const double want   = near ? SHADOW_HALF / (SHADOW_HALF + r[n_cur + 1].evidence()) : 0.0;
        const double p      = n_cur == 0 ? std::min(SHADOW_MAX0, cap) : std::min(std::max(want, SHADOW_FLOOR), cap);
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
        // the slot's long run with PRIOR_W samples of the prior (a few lucky windows do not read as certainty)
        auto with_prior = [](const pos_est & e, double prior) {
            return (PRIOR_W * prior + e.slot.n * e.slot_long.v) / (PRIOR_W + e.slot.n);
        };
        const double vd = slot_only && d[k].slot.n > 0 ? with_prior(d[k], pd[k - 1]) : d[k].value(pd[k - 1]);
        pd[k] = std::min(pd[k - 1], vd);
        // unseen: the prior (a share of the position before); never above the position before or the drafting
        const double prior = k == 1 ? PRIOR_R1 : pr[k - 1] * PRIOR_RATIO;
        const double vr    = slot_only && r[k].slot.n > 0 ? with_prior(r[k], prior) : r[k].value(prior);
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
    double t = 0.0, same = 0.0;
    for (int32_t j = 0; j <= n; ++j) {
        const double p = j < n ? pd[j] - pd[j + 1] : pd[n];
        if (p <= 0.0) {
            continue;
        }
        const int32_t steps = j < n ? j + 1 : n;
        t += p * (draft_ms(steps) + verify_ms(j + 1));
        same += p * p;
    }
    // a drafter that stops early varies the verify width from window to window, and a window at another shape than
    // the one before pays a rebuild: two successive windows differ with probability 1 - sum_j P(j)^2
    t += (1.0 - same) * rebuild_ms();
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
    // error added (at most up to the position before it).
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

double common_spec_auto::gain_se(int32_t m, int32_t n, bool full_acc) const {
    if (m == n) {
        return 0.0;
    }
    ensure_probs();
    const int32_t lo = std::min(m, n);
    const int32_t hi = std::min<int32_t>(std::max(m, n), (int32_t) pr_cur.size() - 1);
    // acceptance: the tokens accepted at positions lo+1 .. hi per window, X = sum_k 1[accepted >= k]; nested events,
    // so E[1_j 1_k] = r[max(j, k)] and Var X = sum_j sum_k r[max(j, k)] - (sum_k r[k])^2; its mean is known from about
    // the evidence of position hi (the least sampled of them)
    double sp = 0.0, s2 = 0.0;
    for (int32_t j = lo + 1; j <= hi; ++j) {
        sp += pr_cur[j];
        for (int32_t k = lo + 1; k <= hi; ++k) {
            s2 += pr_cur[std::max(j, k)];
        }
    }
    const double var_x = std::max(0.0, s2 - sp * sp);
    const double ev    = r[hi].evidence() + PRIOR_W;
    // log E(hi) - log E(lo) = log(1 + X / E(lo)), whose derivative in X is 1 / E(hi)
    const double u_e   = std::sqrt(var_x / ev) / std::max(1e-9, expected_tokens(hi));
    // costs: the difference of the two widths' verify and draft times
    ensure_fits();
    const double sv = verify_se_diff(m + 1, n + 1);
    double sd = 0.0;
    if (lo == 0) {
        sd = dfit.keys > 0 ? dfit.se_at(hi) : SINGLE_SE * draft_ms(hi);
    } else {
        sd = dfit.keys > 0 ? dfit.se_diff(m, n) : SINGLE_SE * draft_ms(hi) * (hi - lo);
    }
    // log T(m) - log T(n): the times' difference over their geometric mean (both times are of the same order)
    const double u_t = std::sqrt(sv * sv + sd * sd) / std::max(1e-9, std::sqrt(expected_ms(m) * expected_ms(n)));
    // width 0 on clear evidence is judged on its whole uncertainty; other moves on their cost's and a share of their
    // acceptance's
    const double za = full_acc ? 1.0 : Z_ACC;
    return std::sqrt(za * za * u_e * u_e + u_t * u_t);
}

int32_t common_spec_auto::block_len(int32_t n) const {
    // a block long enough that the switch penalty costs at most REBUILD_SHARE of its time: where a switch is dear
    // against a window, the width changes less often
    const double t = std::max(1e-3, expected_ms(n));
    const double b = std::ceil(rebuild_ms() / (REBUILD_SHARE * t));
    return (int32_t) std::clamp<double>(b, params.block, MAX_BLOCK);
}

int32_t common_spec_auto::best_measured() const {
    // judged on the slot's own estimates: between requests there is no request evidence, and the prior would only pull
    // the well-measured slot values down. Only widths measured well count (each position seen START_SAMPLES times,
    // the time predicted from two measured widths or measured itself)
    std::vector<double> pr, pd;
    fill_probs(true, pr, pd);
    ensure_fits();
    int32_t best   = -1;
    double  best_r = -1.0;
    for (int32_t n = params.n_min; n <= params.n_max; ++n) {
        bool ok = n == 0 ? w1_measured() : (vfit.keys >= 2 || vkeys[n + 1].n >= 3);
        for (int32_t k = 1; k <= n && ok; ++k) {
            ok = r[k].slot.n >= START_SAMPLES;
        }
        if (!ok) {
            continue;
        }
        const double t = ms_of(n, pd);
        const double v = t > 0.0 ? tokens_of(n, pr) / t : 0.0;
        if (n == 0) {
            // a new text: 0 only when the slot ended its last request there, and ahead of every other width clearly
            continue;
        }
        if (v > best_r) {
            best_r = v;
            best   = n;
        }
    }
    if (n_cur == 0 && params.n_min == 0 && w1_measured()) {
        const double t0 = ms_of(0, pd);
        const double v0 = t0 > 0.0 ? 1.0 / t0 : 0.0;
        if (best < 0 || v0 > best_r * (1.0 + ZERO_START)) {
            return 0;
        }
    }
    if (best >= 0 && n_cur != best && n_cur > 0) {
        // hysteresis: the current width stays unless the best is ahead by min_gain
        bool ok = vfit.keys >= 2 || vkeys[n_cur + 1].n >= 3;
        for (int32_t k = 1; k <= n_cur && ok; ++k) {
            ok = r[k].slot.n >= START_SAMPLES;
        }
        if (ok) {
            const double t = ms_of(n_cur, pd);
            const double v = t > 0.0 ? tokens_of(n_cur, pr) / t : 0.0;
            if (best_r <= v * (1.0 + params.min_gain)) {
                return n_cur;
            }
        }
    }
    return best;
}

void common_spec_auto::add_penalty(double x, double t_ref) {
    // x: the settling windows' verify time over the settled estimate (signed); t_ref: the settled time of one window
    if (penalty_n < 3) {
        penalty_first[penalty_n++] = x;
        if (penalty_n == 1) {
            penalty = std::min(x, PENALTY_FIRST * SETTLE * t_ref);
        } else if (penalty_n == 2) {
            penalty = std::min(penalty_first[0], penalty_first[1]);
        } else {
            const double a = penalty_first[0], b = penalty_first[1], c = penalty_first[2];
            penalty = std::max(std::min(a, b), std::min(std::max(a, b), c)); // the median
        }
        return;
    }
    const double expect = SETTLE * t_ref + rebuild_ms();
    const double ratio  = (SETTLE * t_ref + x) / std::max(1e-3, expect);
    if (ratio > OUTLIER || ratio < 1.0 / OUTLIER) {
        if (++penalty_run < OUTLIER_RUN) {
            return;
        }
    } else {
        penalty_run = 0;
    }
    penalty_n++;
    const double a = std::max(0.2, 1.0 / penalty_n);
    penalty += a * (x - penalty);
}

bool common_spec_auto::is_cold() const {
    return !warm || n_requests == 0 || (regimes > 0 && windows - regime_at < COLD_REGIME);
}

double common_spec_auto::amort(int32_t n) const {
    return rebuild_ms() / (AMORT * std::max(1e-3, expected_ms(n)));
}

void common_spec_auto::reset_shift() {
    cus_dn = cus_up = 0.0;
    cus_dn_n = cus_up_n = 0;
    cus_dn_sum = cus_up_sum = 0.0;
}

void common_spec_auto::cost_regime(int32_t key) {
    // the time at width key - 1 moved for good (a longer context, another load on the device): every other width's
    // estimate is stale, the draft times and the switch penalty too; measured afresh
    for (int32_t k = 1; k < (int32_t) vkeys.size(); ++k) {
        if (k != key) {
            vkeys[k].reset();
        }
    }
    // the draft calls run on the same device: measured afresh too
    for (auto & dk : dkeys) {
        dk.reset();
    }
    penalty_n   = 0;
    penalty_run = 0;
    fits_ok     = false;
    regime_change("cost");
}

void common_spec_auto::regime_change(const char * why) {
    last_regime = why;
    regime_at   = windows;
    regimes++;
    decisions_since_regime = 0;
    // the costs moved: whether drafting pays is asked again soon
    quit_backoff = QUIT_FIRST;
    if (quit) {
        quit_at = std::min(quit_at, windows + QUIT_FIRST);
    }
}

void common_spec_auto::set_width(int32_t n, int32_t len, bool move) {
    if (n != n_cur) {
        if (move) {
            last_from = n_cur;
        }
        n_cur    = n;
        switched = true;
        switches++;
    }
    if (n > 0) {
        zero_cond_from = -1;
        if (move && quit) {
            quit         = false; // a decision for a drafted width (a move, or a burst that passed) ends the quit
            quit_backoff = QUIT_FIRST;
        }
    }
    left = len;
}

void common_spec_auto::quit_check() {
    if (quit || params.n_min > 0) {
        return;
    }
    // a cheap shadow: width 0 keeps its shadow drafts. Judged on the draft call of one step (a robust per-width value;
    // the shadows' measured extra moves with outlier windows)
    if (draft_ms(1) < QUIT_DEAR * verify_ms(1)) {
        zero_cond_from = -1;
        return;
    }
    double best = 0.0;
    for (int32_t n = 1; n <= params.n_max; ++n) {
        best = std::max(best, rate(n));
    }
    if (best < (1.0 - QUIT_MARGIN) * rate(0)) {
        if (zero_cond_from < 0) {
            zero_cond_from = windows;
        }
        if (windows - zero_cond_from >= QUIT_AFTER) {
            quit           = true;
            quits++;
            quit_at        = windows + quit_backoff;
            zero_cond_from = -1;
        }
    } else {
        zero_cond_from = -1;
    }
}

void common_spec_auto::on_request() {
    // a probe cut short by the request's end: back to the width it left; a burst: back to 0
    if (probing && n_home != n_cur) {
        n_cur = n_home;
        switches++;
    }
    if (bursting && n_cur != 0) {
        n_cur = 0;
        switches++;
    }
    if (req_windows > 0) {
        n_requests++;
    }
    req_windows = 0;
    last_from   = -1;
    first      = true;
    probing    = false;
    bursting   = false;
    probe0_first    = false;
    probe_restarted = false;
    prev_req   = -1;
    shadow0_has  = false;
    zero_cond_from = -1;
    // the burst schedule runs on the slot's windows: restarting it with every request kept a slot that had quit off
    // for every request shorter than the first back-off
    prev_key   = -1; // the request's first window follows the prompt, at another shape
    prev_steps = -1;
    shape_lost = false;
    ep_on      = false;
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
    if (n_cur > 0) {
        quit = false; // a request that starts drafting
    }
    switched = false;
    left     = params.block;
    warm     = true;
}

void common_spec_auto::observe(const common_spec_auto_window & w) {
    windows++;
    req_windows++;
    probs_ok = false;
    fits_ok  = false; // the keys' weights age with every window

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
            // worth at most SHIFT_RESTART_N samples: the stretch since the test last stood at 0 can reach back into
            // the old text, and the new samples must take over quickly
            r[1].req_n = std::clamp<int32_t>(cnt, 1, SHIFT_RESTART_N);
            shifts++;
            left = std::min(left, 1); // decide at once
            reset_shift();
        }
    }

    // times. The verify width of this window, and whether it changed (a request's first window, a move, a draft capped
    // by the token budget or stopped early, a window after a shared batch): the first SETTLE windows after a change
    // are not time samples but measure the switch's penalty (not at a request's start: the prompt rebuilds anyway)
    const int32_t key     = w.n_verified + 1;
    const int32_t steps   = w.n_req > 0 ? (w.n_drafted < w.n_req ? w.n_drafted + 1 : w.n_req) : 0;
    const bool    changed = first || switched || shape_lost || key != prev_key;
    run_v = changed ? 1 : run_v + 1;
    run_d = (first || steps != prev_steps) ? 1 : run_d + 1;
    if (changed) {
        ep_on  = !first && key < (int32_t) vkeys.size();
        ep_sum = 0.0;
        ep_n   = 0;
    }
    prev_key   = key;
    prev_steps = steps;
    shape_lost = !w.cost_ok;

    const bool timed = w.cost_ok && w.t_window_ms > 0.0;
    if (timed && !first) {
        const double t_v = w.t_window_ms - std::max(0.0, w.t_draft_ms);
        if (t_v > 0.0 && key < (int32_t) vkeys.size()) {
            last_cost_at = windows; // a usable time (a settling one too)
            // width 1 (no draft token verified) is width 0's time: the target alone. Only from a window with no draft
            // call in it or in the window before: a shadow draft or a drafter stopped at once, and a server's upkeep of
            // the drafter around a draft call, would read as the target's time
            const bool target_only = key != 1 || (w.n_req == 0 && prev_req == 0);
            if (run_v > SETTLE && !target_only) {
                // not a sample, and not a settling window either
            } else if (run_v > SETTLE) {
                const bool restarted = vkeys[key].add(t_v, windows);
                fits_ok = false;
                if (restarted && key == n_cur + 1 && !probing && !bursting) {
                    cost_regime(key);
                } else if (restarted && key == n_cur + 1) {
                    // a probe's or a burst's width restarted: a cost change when it keeps that width (see decide),
                    // else the home width's own samples will tell
                    probe_restarted = true;
                }
            } else if (ep_on) {
                // the settling windows against the width's own settled time: not the line's, whose error at a width
                // would read as a penalty. A width without settled samples of its own gives no penalty sample
                ep_sum += t_v;
                if (++ep_n == SETTLE) {
                    if (vkeys[key].n >= 3) {
                        add_penalty(ep_sum - SETTLE * vkeys[key].m, vkeys[key].m);
                    }
                    ep_on = false;
                }
            }
        }
        if (w.t_draft_ms > 0.0 && steps > 0 && run_d > SETTLE_D && steps < (int32_t) dkeys.size()) {
            dkeys[steps].add(w.t_draft_ms, windows);
            fits_ok = false;
        }
    } else if (!timed) {
        ep_on = false; // a settling window without a usable time: the episode is incomplete
    }

    // shadow drafts at width 0, accounted apart from width 0's time: a shadow window's time over width 0's, plus the
    // window after it (a drafter's upkeep can spill into it)
    // a burst's own windows (at its width; a draft cut short counts as not accepted past its end)
    if (bursting && plan_verify == n_cur && n_cur > 0) {
        burst_win++;
        for (int32_t k = 1; k <= n_cur && k < (int32_t) burst_acc.size(); ++k) {
            burst_acc[k] += w.n_accepted >= k;
        }
    }

    if (n_cur == 0 && plan_verify == 0 && timed && !first) {
        const double t0 = verify_ms(1);
        zero_ms += w.t_window_ms;
        if (shadowed) {
            if (shadow0_has) {
                shadow0.add(shadow0_pend, ALPHA_SHADOW0); // two in a row: the first one alone
            }
            shadow0_pend = w.t_window_ms - t0;
            shadow0_has  = true;
            shadow0_ms  += shadow0_pend;
        } else if (shadow0_has) {
            const double spill = w.t_window_ms - t0;
            shadow0.add(shadow0_pend + spill, ALPHA_SHADOW0);
            shadow0_ms  += spill;
            shadow0_has  = false;
        }
    } else if (shadow0_has) {
        shadow0.add(shadow0_pend, ALPHA_SHADOW0);
        shadow0_has = false;
    }
    prev_req = w.n_req;

    switched = false;
    first    = false;

    if (--left <= 0) {
        decide();
    }
}

int32_t common_spec_auto::best_move(bool known_only, int32_t * explore) const {
    if (explore) {
        *explore = -1;
    }
    const double r_cur = rate(n_cur);
    if (r_cur <= 0.0) {
        return n_cur;
    }
    int32_t target = n_cur;
    double  best   = 0.0;
    double  best_x = 0.0; // the best point estimate among the widths worth exploring
    auto consider = [&](int32_t m) {
        if (m < params.n_min || m > params.n_max || m == n_cur) {
            return;
        }
        if (known_only && vkeys[m + 1].n == 0) {
            return;
        }
        const bool   up = m == n_cur + 1;
        const double g  = (up ? rate_up() : rate(m)) / r_cur - 1.0;
        // width 0 with a small predicted gain needs sustained low acceptance in this request and two standard errors
        // of the whole gain; with a large one (see ZERO_GAP) it is judged like any other move
        const bool strict0 = m == 0 && g < ZERO_GAP;
        if (strict0 && r[1].req_n < ZERO_MIN) {
            return;
        }
        const double z  = strict0 ? Z_ZERO : (n_cur == 0 ? Z_FROM_ZERO : Z_MOVE);
        const double pi = amort(m);
        // straight back to the width this request just left: that move's penalty is paid again
        const double rev = m == last_from ? pi : 0.0;
        const double gp = g - pi - rev - params.min_gain; // the point estimate's net gain
        const double score = gp - z * gain_se(m, n_cur, strict0 || n_cur == 0);
        if (score > best) {
            best   = score;
            target = m;
        }
        // wins on the point estimate, fails the test, and its time rests mostly on the line: measure it
        if (explore && m > 0 && score <= 0.0 && gp > best_x && vkeys[m + 1].n < EXPLORE_MIN &&
            windows - vkeys[m + 1].at > EXPLORE_GAP) {
            best_x   = gp;
            *explore = m;
        }
    };
    for (int32_t m = params.n_min; m < n_cur; ++m) {
        consider(m);
    }
    consider(n_cur + 1);
    return target;
}

void common_spec_auto::decide() {
    decisions_since_regime++;

    auto probe = [&](int32_t nb, int32_t home) {
        probing = true;
        n_home  = home;
        probe_restarted = false;
        // long enough to get past the settling windows; at width 0 first two timed windows (see below)
        probe0_first = nb == 0;
        set_width(nb, SETTLE + (nb == 0 ? PROBE0_FIRST : params.probe), false);
    };

    const bool cold = is_cold();
    auto blk = [&](int32_t n) { return cold ? std::min(block_len(n), COLD_BLOCK) : block_len(n); };
    if (bursting) {
        // a burst while drafting is off, judged on its own samples (the request's estimates restarted at its start):
        // drafting resumes when the best drafted width, its acceptance past the burst's width extrapolated, passes
        // the test of a move from 0 (which needs little); else the next burst waits twice as long. With a dear drafter
        // width 1 can lose to width 0 on a text that longer widths draft well: the burst's own width alone would never
        // pass there
        bursting = false;
        const int32_t here = n_cur;
        const double  r0   = rate(0);
        double r_best = 0.0;
        std::vector<double> pb;
        const int32_t best = burst_win > 0 ? burst_estimate(here, pb, r_best) : -1;
        const double  g    = r0 > 0.0 && best > 0 ? r_best / r0 - 1.0 : 0.0;
        // the first position's sampling error over the burst's windows
        const double  se   = best > 0 ? std::sqrt(std::max(0.01, pb[1] * (1.0 - pb[1])) / std::max(1, burst_win)) : 1.0;
        if (here > 0 && best > 0 && g - Z_FROM_ZERO * se > params.min_gain) {
            bursts_passed++;
            // the text changed: the request's estimates start from the burst's windows (the extrapolated positions
            // with little weight), so the next decisions do not read the old text into the new one
            for (int32_t k = 1; k < (int32_t) r.size() && k < (int32_t) pb.size(); ++k) {
                r[k].req_v = pb[k];
                r[k].fast  = pb[k];
                r[k].req_n = k <= here ? std::max(burst_win, 2) : 2;
            }
            reset_shift();
            probs_ok = false;
            last_from    = 0; // the burst was the move
            if (probe_restarted) {
                cost_regime(here + 1);
            }
            probe_restarted = false;
            set_width(best, blk(best), best == here); // ends the quit (and resets the back-off)
            if (best != here) {
                quit         = false;
                quit_backoff = QUIT_FIRST;
            }
        } else {
            probe_restarted = false;
            if (shifts > burst_shifts) {
                // the text changed during the burst (its test ran early, on few samples): tried again soon
                quit_at = windows + QUIT_FIRST;
            } else {
                quit_backoff = std::min<int64_t>(2 * quit_backoff, QUIT_MAX);
                quit_at      = windows + quit_backoff;
            }
            set_width(0, params.block, false);
        }
        return;
    }
    if (probing) {
        // a probe of width 0 runs in two steps: after its settling windows and PROBE0_FIRST timed ones it ends at once
        // when even their reading (the smaller of two: optimistic) leaves width 0 short of home by ZERO_GAP; else it
        // runs on until width 0 is measured (W1_MIN windows)
        if (n_cur == 0 && probe0_first) {
            probe0_first = false;
            if (!w1_measured() && vkeys[1].n >= PROBE0_FIRST && windows - vkeys[1].at <= 1 &&
                1.0 / std::max(1e-3, vkeys[1].m) >= rate(n_home) * (1.0 + ZERO_GAP)) {
                left = W1_MIN - PROBE0_FIRST;
                return;
            }
            if (!w1_measured()) {
                // its own windows leave width 0 short (or gave no reading): home at once, not on the line's value
                probing = false;
                probe_restarted = false;
                set_width(n_home, blk(n_home), false);
                return;
            }
        }
        // the probe's width stays when it passes the test a move from home to it would face (its gain over home
        // beyond z standard errors of that gain and min_gain; its switch is paid already): a probe that finds a better
        // width is the move, and a lucky handful of windows does not keep it. Width 0 on its own rule (see best_move)
        probing = false;
        const int32_t here   = n_cur;
        const double  r_home = rate(n_home);
        const double  g      = r_home > 0.0 ? rate(here) / r_home - 1.0 : 0.0;
        bool stay;
        if (here == 0 && g < ZERO_GAP) {
            stay = r[1].req_n >= ZERO_MIN && g - Z_ZERO * gain_se(here, n_home, true) > params.min_gain;
        } else {
            stay = g - Z_MOVE * gain_se(here, n_home, n_home == 0) > params.min_gain;
        }
        if (stay) {
            last_from = n_home; // the probe was the move
            if (probe_restarted) {
                cost_regime(here + 1); // the probe found the costs changed and moves for it: the other keys are stale
            }
            set_width(here, blk(here));
        } else {
            set_width(n_home, blk(n_home), false);
        }
        probe_restarted = false;
        return;
    }

    // no usable time lately (the slot shares every batch with other slots or prompts): a probe would measure nothing.
    // The acceptance is still measured, so the width may move among the widths whose times are known (a slot at width
    // 0 resumes drafting this way); with none known it holds
    if (windows - last_cost_at > 4 * (int64_t) (params.block + SETTLE + params.probe)) {
        const int32_t target = best_move(true);
        set_width(target, target == n_cur ? params.block : block_len(target));
        return;
    }

    auto in_range = [&](int32_t n) { return n >= params.n_min && n <= params.n_max; };

    if (n_cur == 0) {
        quit_check();
    }
    if (quit) {
        // drafting is off: it resumes on a move's test (on what the rare shadow drafts sample), or tries a burst at
        // the best drafted width when one is due; no other probes
        const int32_t target = best_move(false);
        if (target != n_cur) {
            set_width(target, blk(target));
            return;
        }
        if (windows >= quit_at) {
            // the best drafted width on the current estimates, at least 2: a burst then measures two positions, a
            // second draft step and a second verify width, so that wider widths' acceptance and costs extrapolate
            // (a slot that quit early may have timed one draft step only, and the one-key priors overprice width 4)
            int32_t m = -1;
            for (int32_t n = std::max<int32_t>(1, params.n_min); n <= params.n_max; ++n) {
                if (m < 0 || rate(n) > rate(m)) {
                    m = n;
                }
            }
            m = std::max(m, std::min<int32_t>(2, params.n_max));
            if (m > 0) {
                bursting = true;
                bursts++;
                burst_shifts = shifts;
                probe_restarted = false;
                // the burst is a fresh look at the text: counted on its own windows
                burst_win = 0;
                burst_acc.assign(params.n_max + 2, 0);
                set_width(m, SETTLE + params.probe, false);
                return;
            }
        }
        set_width(0, params.block, false);
        return;
    }

    // the verify line needs two widths >= 2: measure a neighbour first (the longer one first)
    ensure_fits();
    if (vfit.keys < 2) {
        for (int32_t nb : { n_cur + 1, n_cur - 1 }) {
            if (in_range(nb) && nb >= 1 && vkeys[nb + 1].n == 0) {
                probe(nb, n_cur);
                return;
            }
        }
    }

    int32_t explore = -1;
    const int32_t target = best_move(false, &explore);
    if (target == n_cur && explore >= 0) {
        probe(explore, n_cur);
        return;
    }
    // width 0 with its time unmeasured: the line's value stands in, which on a device is the higher one (with a
    // separate draft model it also carries the model's upkeep, which width 0 may not pay); when 0 would win by ZERO_GAP
    // at the optimistic end of that estimate and the request has given ZERO_MIN samples, measure it (a probe of width 0
    // is long: W1_MIN timed windows; a near tie is not worth it)
    if (target == n_cur && params.n_min == 0 && n_cur >= 1 && !w1_measured() && r[1].req_n >= ZERO_MIN &&
        windows - vkeys[1].at > EXPLORE_GAP) {
        const double r0_opt = 1.0 / std::max(1e-3, verify_ms(1) * (1.0 - Z_ZERO * W1_SE));
        if (r0_opt > rate(n_cur) * (1.0 + ZERO_GAP)) {
            probe(0, n_cur);
            return;
        }
    }

    // probe a neighbour of the target that is near (its predicted rate within NEAR_STALE of the target's): one not
    // measured lately first, else now and then at random. The line predicts it meanwhile; this keeps the keys that
    // matter fresh, and a far neighbour costs a switch penalty twice for nothing
    const double r_target = rate(target);
    auto near = [&](int32_t nb) { return rate(nb) >= (1.0 - NEAR_STALE) * r_target; };
    int32_t pick = -1;
    int64_t oldest = std::numeric_limits<int64_t>::max();
    for (int32_t nb : { target - 1, target + 1 }) {
        // a neighbour whose time rests on few samples of its own may only look far: probed when stale all the same
        if (!in_range(nb) || (!near(nb) && vkeys[nb + 1].n >= EXPLORE_MIN)) {
            continue;
        }
        const int64_t at = vkeys[nb + 1].at;
        if (windows - at > params.stale && at < oldest) {
            oldest = at;
            pick   = nb;
        }
    }
    if (pick < 0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) < epsilon()) {
        int32_t cand[2];
        int32_t n_cand = 0;
        for (int32_t nb : { target - 1, target + 1 }) {
            if (in_range(nb) && near(nb)) {
                cand[n_cand++] = nb;
            }
        }
        if (n_cand > 0) {
            pick = cand[std::uniform_int_distribution<int32_t>(0, n_cand - 1)(rng)];
        }
    }
    if (pick >= 0) {
        probe(pick, target);
        return;
    }
    set_width(target, blk(target));
}

std::string common_spec_auto::describe() const {
    std::string s;
    char buf[240];
    snprintf(buf, sizeof(buf), "width %d%s, %lld windows, %lld switches, switch penalty %.1f ms, %lld regime changes "
             "(last: %s), %lld shifts, probe probability %.3f |", n_cur, probing ? " (probe)" : "",
             (long long) windows, (long long) switches, rebuild_ms(), (long long) regimes, last_regime,
             (long long) shifts, epsilon());
    s += buf;
    // quitting, and the shadow drafts at width 0: their share of the time spent there and their measured cost each
    snprintf(buf, sizeof(buf), " %s%lld quits, %lld bursts (%lld passed)", quit ? (bursting ?
             "drafting off (burst), " : "drafting off, ") : "", (long long) quits, (long long) bursts,
             (long long) bursts_passed);
    s += buf;
    if (quit && !bursting) {
        snprintf(buf, sizeof(buf), " (next in %lld windows, back-off %lld)", (long long) std::max<int64_t>(0,
                 quit_at - windows), (long long) quit_backoff);
        s += buf;
    }
    snprintf(buf, sizeof(buf), ", width-0 shadows %.1f %% of %.0f ms at width 0 (%.2f ms each%s) |",
             zero_ms > 0.0 ? 100.0 * shadow0_ms / zero_ms : 0.0, zero_ms, shadow0_cost(), shadow0.n > 0 ? "" :
             ", not measured");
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
    s += ") (request";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) r.size(); ++k) {
        snprintf(buf, sizeof(buf), r[k].req_n > 0 ? " %.2f/%d" : " -", r[k].req_v, r[k].req_n);
        s += buf;
    }
    s += ") | drafted/pos";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) d.size(); ++k) {
        snprintf(buf, sizeof(buf), d[k].evidence() > 0 ? " %.2f" : " (%.2f)", prob_d(k));
        s += buf;
    }
    // the fitted times; per key in brackets: its own steady samples and location
    s += " | verify ms/width";
    for (int32_t w = 1; w <= params.n_max + 1; ++w) {
        snprintf(buf, sizeof(buf), " %.1f", verify_ms(w));
        s += buf;
        if (vkeys[w].n > 0) {
            snprintf(buf, sizeof(buf), "[%d:%.1f]", vkeys[w].n, vkeys[w].m);
            s += buf;
        }
    }
    s += " | draft ms/steps";
    for (int32_t k = 1; k <= params.n_max + 1; ++k) {
        snprintf(buf, sizeof(buf), " %.2f", draft_ms(k));
        s += buf;
        if (dkeys[k].n > 0) {
            snprintf(buf, sizeof(buf), "[%d:%.2f]", dkeys[k].n, dkeys[k].m);
            s += buf;
        }
    }
    s += " | tok/s by length";
    for (int32_t n = params.n_min; n <= params.n_max; ++n) {
        snprintf(buf, sizeof(buf), " %d:%.1f", n, 1000.0 * rate(n));
        s += buf;
    }
    return s;
}
