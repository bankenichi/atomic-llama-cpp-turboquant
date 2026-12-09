#include "speculative-auto.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

// smoothing of the estimates: an estimate averages its first samples exactly (rate 1/n) and then follows an
// exponential moving average with these rates
static constexpr double ALPHA_ACC  = 0.03; // acceptance per position: ~30 windows of memory
static constexpr double ALPHA_COST = 0.15; // times: ~6 windows of memory (wall times are far less noisy)

// regime detection: a fast estimate of the first position's acceptance and of the current width's time, compared
// with the slow ones
static constexpr double ALPHA_R1_FAST   = 1.0/16;
static constexpr double COST_JUMP       = 1.3;  // the current width's time moved by this factor
static constexpr double  OUTLIER        = 1.3; // a time sample this factor away from a settled estimate is an outlier
static constexpr int32_t OUTLIER_RUN    = 3;   // ... unless this many come in a row

// the up-move adds this many standard errors of the next position's acceptance (see rate_up)
static constexpr double UP_BONUS_SE     = 0.5;
static constexpr int32_t REGIME_MIN_WINDOWS = 24;

// shadow drafts: frequent while the next position's acceptance has few samples, then this often
static constexpr double SHADOW_FLOOR = 0.05;
static constexpr double SHADOW_HALF  = 16.0;  // samples at which the shadow probability is one half

// with no sample at all: a draft step costs this, and acceptance falls by this factor per position
static constexpr double PRIOR_DRAFT_MS = 1.0;
static constexpr double PRIOR_ACC      = 0.7;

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

    n_cur = params.n_start >= 0 ? params.n_start : std::min<int32_t>(2, params.n_max);
    n_cur = std::clamp(n_cur, params.n_min, params.n_max);
    left  = params.block;
}

void common_spec_auto::on_request() {
    first = true;
}

double common_spec_auto::epsilon() const {
    return params.eps_min + (params.eps_max - params.eps_min) * std::exp(-(double) decisions_since_regime / 8.0);
}

common_spec_auto_plan common_spec_auto::plan(int32_t limit, bool shadow_ok) {
    common_spec_auto_plan res;
    res.n_verify = std::max<int32_t>(0, std::min(n_cur, limit));
    res.n_req    = res.n_verify;

    // one more token than verified: shows whether the next position would be accepted
    if (shadow_ok && res.n_verify == n_cur && n_cur < params.n_max && n_cur + 1 <= limit) {
        const double p = std::max(SHADOW_FLOOR, SHADOW_HALF / (SHADOW_HALF + r[n_cur + 1].n));
        if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p) {
            res.n_req = n_cur + 1;
        }
    }
    return res;
}

double common_spec_auto::prob_d(int32_t k) const {
    if (k <= 0) {
        return 1.0;
    }
    const double prev = prob_d(k - 1);
    if (k < (int32_t) d.size() && d[k].n > 0) {
        return std::min(prev, d[k].v);
    }
    return prev; // unseen: the drafter continues as at the last seen position
}

double common_spec_auto::prob_r(int32_t k) const {
    if (k <= 0) {
        return 1.0;
    }
    const double prev = prob_r(k - 1);
    double res;
    if (k < (int32_t) r.size() && r[k].n > 0) {
        res = r[k].v;
    } else {
        // unseen: continue the last seen per-position ratio
        double ratio = PRIOR_ACC;
        if (k >= 2 && r[k - 1].n > 0) {
            const double before = k >= 3 ? (r[k - 2].n > 0 ? r[k - 2].v : 0.0) : 1.0;
            if (before > 1e-6) {
                ratio = r[k - 1].v / before;
            }
        }
        res = prev * std::clamp(ratio, 0.2, 0.95);
    }
    return std::max(0.0, std::min({ res, prev, prob_d(k) }));
}

double common_spec_auto::expected_tokens(int32_t n) const {
    double e = 1.0;
    for (int32_t k = 1; k <= n; ++k) {
        e += prob_r(k);
    }
    return e;
}

double common_spec_auto::expected_ms(int32_t n) const {
    const auto verify_ms = [&](int32_t w) {
        const double t = verify.eval(w);
        return std::isnan(t) ? 1.0 : t;
    };
    const auto draft_ms = [&](int32_t s) {
        if (s <= 0) {
            return 0.0;
        }
        const double t = draft.eval(s);
        return std::isnan(t) ? PRIOR_DRAFT_MS * s : t;
    };
    if (n <= 0) {
        return verify_ms(1);
    }
    // j tokens drafted with probability P(drafted >= j) - P(drafted >= j + 1); a draft that stops early ran one step
    // more than it produced
    double t = 0.0;
    for (int32_t j = 0; j <= n; ++j) {
        const double p = j < n ? prob_d(j) - prob_d(j + 1) : prob_d(n);
        if (p <= 0.0) {
            continue;
        }
        const int32_t steps = j < n ? j + 1 : n;
        t += p * (draft_ms(steps) + verify_ms(j + 1));
    }
    return t;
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
    const double n_eff = std::min<double>(k < (int32_t) r.size() ? r[k].n : 0, (2.0 - ALPHA_ACC) / ALPHA_ACC);
    const double se    = std::sqrt(std::max(p * (1.0 - p), 0.01) / std::max(1.0, n_eff));
    const double bonus = std::max(0.0, std::min(UP_BONUS_SE * se, prob_r(k - 1) - p));
    return (expected_tokens(k) + bonus) / t;
}

void common_spec_auto::regime_change(const char * why) {
    last_regime = why;
    regimes++;
    decisions_since_regime = 0;
    n_since_regime = 0;
}

void common_spec_auto::observe(const common_spec_auto_window & w) {
    windows++;
    n_since_regime++;

    const int32_t plan_verify = std::max(0, w.n_verify);
    const bool    shadowed    = w.n_req > plan_verify;

    // acceptance and drafting per position
    for (int32_t k = 1; k <= w.n_req && k < (int32_t) d.size(); ++k) {
        d[k].add(w.n_drafted >= k ? 1.0 : 0.0, ALPHA_ACC);
    }
    for (int32_t k = 1; k <= plan_verify && k < (int32_t) r.size(); ++k) {
        r[k].add(w.n_accepted >= k ? 1.0 : 0.0, ALPHA_ACC);
    }
    if (shadowed && w.n_req < (int32_t) r.size()) {
        // the position past the verified ones: not reached (a verified token rejected, or not drafted), or the
        // shadow token against the target's next token
        if (w.n_accepted < plan_verify || w.n_drafted < w.n_req) {
            r[w.n_req].add(0.0, ALPHA_ACC);
        } else if (w.shadow >= 0) {
            r[w.n_req].add(w.shadow > 0 ? 1.0 : 0.0, ALPHA_ACC);
        }
        // shadow < 0 with every verified token accepted: the window ended before the next token was known
    }

    // a shift of the first position's acceptance
    if (plan_verify >= 1) {
        const double x = w.n_accepted >= 1 ? 1.0 : 0.0;
        r1_fast = r1_fast < 0.0 ? x : r1_fast + ALPHA_R1_FAST * (x - r1_fast);
        if (n_since_regime >= REGIME_MIN_WINDOWS && r[1].n >= REGIME_MIN_WINDOWS) {
            const double p   = std::clamp(r[1].v, 0.05, 0.95);
            const double sd  = std::sqrt(p * (1.0 - p) * ALPHA_R1_FAST / (2.0 - ALPHA_R1_FAST));
            if (std::fabs(r1_fast - r[1].v) > std::max(0.15, 3.0 * sd)) {
                // re-learn quickly: the old samples count as few
                for (auto & e : r) { e.n = std::min<int32_t>(e.n, 4); }
                for (auto & e : d) { e.n = std::min<int32_t>(e.n, 4); }
                regime_change("acceptance");
            }
        }
    }

    // times: the first window of a request (prompt catch-up in its draft) and the first after a width change (graph
    // rebuild) do not count
    if (w.cost_ok && w.t_window_ms > 0.0 && !first && !switched) {
        const int32_t key = w.n_verified + 1;
        const double t_v = w.t_window_ms - std::max(0.0, w.t_draft_ms);
        if (t_v > 0.0 && key < (int32_t) verify.v.size() && verify.admit(key, t_v)) {
            verify.add(key, t_v, ALPHA_COST);
            verify.at[key] = windows;
            last_cost_at   = windows;
            // the current width's time against its value when it had settled: when it moved by COST_JUMP, every
            // width's time probably moved (a longer context, another load on the device, a warmer cache), and by
            // how much depends on the width (host-bound or not). The others then count as unmeasured: they are
            // extrapolated from this one until measured, and the neighbours are measured at the next decisions (a
            // first sample replaces an unmeasured value)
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
    switched = false;
    first    = false;

    if (--left <= 0) {
        decide();
    }
}

void common_spec_auto::decide() {
    decisions_since_regime++;

    auto set = [&](int32_t n, int32_t len) {
        if (n != n_cur) {
            n_cur    = n;
            switched = true;
            switches++;
        }
        left = len;
    };

    if (probing) {
        probing = false;
        set(n_home, params.block);
        return;
    }

    // no usable time lately (the slot shares every batch with other slots or prompts): the costs are unknown and a
    // probe would measure nothing, so the length holds until times come again
    if (windows - last_cost_at > 4 * (int64_t) params.block) {
        set(n_cur, params.block);
        return;
    }

    auto in_range = [&](int32_t n) { return n >= params.n_min && n <= params.n_max; };

    // a neighbour whose verify time was never measured: measure it before moving
    for (int32_t nb : { n_cur + 1, n_cur - 1 }) {
        if (in_range(nb) && !verify.known(nb + 1)) {
            probing = true;
            n_home  = n_cur;
            set(nb, params.probe);
            return;
        }
    }

    // move towards the better neighbour
    int32_t target = n_cur;
    double  best   = rate(n_cur);
    for (int32_t nb : { n_cur - 1, n_cur + 1 }) {
        if (in_range(nb)) {
            const double r_nb = nb > n_cur ? rate_up() : rate(nb);
            if (r_nb > best * (1.0 + params.min_gain)) {
                best   = r_nb;
                target = nb;
            }
        }
    }

    // probe a neighbour of the target: an old estimate first, else at random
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
        set(pick, params.probe);
        return;
    }
    set(target, params.block);
}

std::string common_spec_auto::describe() const {
    std::string s;
    char buf[128];
    snprintf(buf, sizeof(buf), "width %d%s, %lld windows, %lld switches, %lld regime changes (last: %s), probe "
             "probability %.3f |", n_cur, probing ? " (probe)" : "", (long long) windows, (long long) switches,
             (long long) regimes, last_regime, epsilon());
    s += buf;
    s += " acc/pos";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) r.size(); ++k) {
        snprintf(buf, sizeof(buf), r[k].n > 0 ? " %.2f" : " (%.2f)", prob_r(k));
        s += buf;
    }
    s += " | drafted/pos";
    for (int32_t k = 1; k <= params.n_max + 1 && k < (int32_t) d.size(); ++k) {
        snprintf(buf, sizeof(buf), d[k].n > 0 ? " %.2f" : " (%.2f)", prob_d(k));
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
        const double t = draft.eval(k);
        snprintf(buf, sizeof(buf), draft.known(k) ? " %.2f" : " (%.2f)", std::isnan(t) ? PRIOR_DRAFT_MS * k : t);
        s += buf;
    }
    s += " | tok/s by length";
    for (int32_t n = params.n_min; n <= params.n_max; ++n) {
        snprintf(buf, sizeof(buf), " %d:%.1f", n, 1000.0 * rate(n));
        s += buf;
    }
    return s;
}
