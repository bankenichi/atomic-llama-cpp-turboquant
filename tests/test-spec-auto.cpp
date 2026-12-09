// The live draft-length controller (common/speculative-auto.h) on synthetic traces: no model, no backend.
//
// A simulated drafter and verifier with known acceptance per position, early stops (as --spec-draft-p-min makes
// them), draft and verify times; the expected tokens per ms of every fixed draft length are computed exactly, so the
// best fixed length is known. The controller must
//   - settle on that length: n = 1 when the verify time grows with every token (experts on the host), n = 3-4 when
//     it is nearly flat (everything on the device), n = 0 when drafting does not pay;
//   - deliver within 2 % of the best fixed length's throughput once settled (exploration included);
//   - settle again after the costs and the acceptance change (regime change), both ways;
//   - work without shadow drafts (rejection sampling) and respect n_min, n_max and the caller's limit;
//   - hold its length while no window time is usable (shared batches, unknown times) instead of probing, settle once
//     times come, shrug off windows slowed by unrelated work, and carry its estimates across requests;
//   - be deterministic for a seed, and cost far less than a microsecond-scale budget per window.

#include "speculative-auto.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...) do {                         \
    if (!(cond)) {                                    \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__);                 \
        fprintf(stderr, "\n");                        \
        g_failures++;                                 \
    }                                                 \
} while (0)

struct scenario {
    const char * name;
    std::vector<double> p;          // acceptance of position k given positions < k accepted and k drafted
    std::vector<double> q;          // the drafter produces position k given it produced k - 1 (p-min stops)
    std::function<double(int)> verify; // ms of a verify window of w tokens (w = drafted + 1)
    double draft_fixed = 0.0;       // ms per draft call
    double draft_step  = 1.0;       // ms per draft step
    double noise       = 0.03;      // relative standard deviation of the times

    double pk(int k) const { return k - 1 < (int) p.size() ? p[k - 1] : p.back(); }
    double qk(int k) const { return q.empty() ? 1.0 : (k - 1 < (int) q.size() ? q[k - 1] : q.back()); }

    // exact expected tokens and ms of a window at a fixed draft length n
    void window(int n, double & e, double & t) const {
        e = 1.0;
        t = 0.0;
        if (n == 0) {
            t = verify(1);
            return;
        }
        double acc = 1.0;       // P(accepted >= k)
        for (int k = 1; k <= n; ++k) {
            acc *= qk(k) * pk(k);
            e += acc;
        }
        double pd = 1.0;        // P(drafted >= j)
        for (int j = 0; j <= n; ++j) {
            const double pd_next = j < n ? pd * qk(j + 1) : 0.0;
            const double pj      = pd - pd_next;
            const int    steps   = j < n ? j + 1 : n;
            t += pj * (draft_fixed + draft_step * steps + verify(j + 1));
            pd = pd_next;
        }
    }

    // exact tokens per ms of a fixed draft length n
    double rate(int n) const {
        double e, t;
        window(n, e, t);
        return e / t;
    }

    int best(int n_min, int n_max) const {
        int b = n_min;
        for (int n = n_min; n <= n_max; ++n) {
            if (rate(n) > rate(b)) {
                b = n;
            }
        }
        return b;
    }
};

// one simulated window: returns the tokens it committed and its time
struct sim {
    std::mt19937 rng;
    explicit sim(uint32_t seed) : rng(seed) {}

    double u() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
    double jitter(double sd) { return std::max(0.5, 1.0 + std::normal_distribution<double>(0.0, sd)(rng)); }

    common_spec_auto_window run(const scenario & s, const common_spec_auto_plan & plan, int & tokens, double & ms) {
        common_spec_auto_window w;
        w.n_verify = plan.n_verify;
        w.n_req    = plan.n_req;
        int drafted = 0;
        while (drafted < plan.n_req && u() < s.qk(drafted + 1)) {
            drafted++;
        }
        w.n_drafted  = drafted;
        w.n_verified = std::min(drafted, plan.n_verify);
        int acc = 0;
        while (acc < w.n_verified && u() < s.pk(acc + 1)) {
            acc++;
        }
        w.n_accepted = acc;
        if (plan.n_req > plan.n_verify && acc == plan.n_verify && drafted == plan.n_req) {
            w.shadow = u() < s.pk(plan.n_req) ? 1 : 0;
        }
        const int steps = plan.n_req == 0 ? 0 : (drafted < plan.n_req ? drafted + 1 : plan.n_req);
        w.t_draft_ms  = plan.n_req == 0 ? 0.0 : (s.draft_fixed + s.draft_step * steps) * jitter(s.noise);
        w.t_window_ms = w.t_draft_ms + s.verify(w.n_verified + 1) * jitter(s.noise);
        tokens = acc + 1;
        ms     = w.t_window_ms;
        return w;
    }
};

struct run_stats {
    double tokens = 0.0;
    double ms     = 0.0;
    int64_t n_shadow = 0;
    std::vector<int64_t> at_width;
    double rate() const { return ms > 0.0 ? tokens / ms : 0.0; }
    double share(int n) const {
        int64_t tot = 0;
        for (auto x : at_width) { tot += x; }
        return tot ? (double) at_width[n] / tot : 0.0;
    }
};

// run windows [0, n) of the scenario chosen by `pick(i)`, collecting stats for windows >= from; `edit` changes what
// the controller is told about window i (a server's shared batches, unknown or slowed times, request boundaries)
using window_edit = std::function<void(int, common_spec_auto &, common_spec_auto_window &, double &)>;

run_stats drive(common_spec_auto & ctl, sim & sm, int n, int from, int n_max, bool shadow_ok,
                const std::function<const scenario &(int)> & pick, int limit = 1 << 20,
                const window_edit & edit = nullptr) {
    run_stats st;
    st.at_width.assign(n_max + 1, 0);
    for (int i = 0; i < n; ++i) {
        const scenario & s = pick(i);
        const auto plan = ctl.plan(limit, shadow_ok);
        int tokens = 0;
        double ms = 0.0;
        auto w = sm.run(s, plan, tokens, ms);
        if (edit) {
            edit(i, ctl, w, ms);
        }
        ctl.observe(w);
        if (i >= from) {
            st.tokens += tokens;
            st.ms     += ms;
            st.n_shadow += plan.n_req > plan.n_verify;
            st.at_width[std::min(plan.n_verify, n_max)]++;
        }
    }
    return st;
}

// a 3-bit MoE with most experts in host memory on a 16 GB card: every verified token adds ~19 ms of host expert reads
// (fitted to a measured n_max sweep), draft steps 1.6 ms; best n = 1
scenario host_bound() {
    scenario s;
    s.name       = "host-bound";
    s.p          = { 0.76, 0.67, 0.61, 0.55, 0.50, 0.45, 0.40 };
    s.verify     = [](int w) { return 20.0 + 19.0 * w; };
    s.draft_step = 1.6;
    return s;
}

// everything on the device: a step from one token (vector kernels) to two, then nearly flat; best n = 3 or 4
scenario flat() {
    scenario s;
    s.name       = "flat";
    s.p          = { 0.78, 0.67, 0.62, 0.60, 0.55, 0.50, 0.45 };
    s.verify     = [](int w) { return w == 1 ? 9.1 : 12.6 + 0.15 * w; };
    s.draft_step = 1.2;
    return s;
}

// flat, with a fourth position good enough that n = 4 beats n = 3 by ~2 %: the step up must be found although the
// fourth position is seen only through shadow drafts while the length is 3
scenario flat_four() {
    scenario s = flat();
    s.name = "flat, 4 better by 2 %";
    s.p    = { 0.78, 0.67, 0.62, 0.85, 0.50, 0.45, 0.40 };
    return s;
}

// flat costs and a drafter that stops early (p-min) more often at later positions
scenario flat_pmin() {
    scenario s = flat();
    s.name = "flat + p-min stops";
    s.q    = { 0.97, 0.85, 0.75, 0.70, 0.65, 0.60, 0.55 };
    s.p    = { 0.80, 0.75, 0.72, 0.70, 0.68, 0.65, 0.60 }; // what survives p-min is accepted more often
    return s;
}

// drafting does not pay: low acceptance, host-bound costs; best n = 0
scenario hopeless() {
    scenario s = host_bound();
    s.name = "low acceptance";
    s.p    = { 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20 };
    return s;
}

// a block drafter: one pass gives every draft (constant draft time), verify nearly flat; best n = cap
scenario block_drafter() {
    scenario s = flat();
    s.name        = "block drafter";
    s.p           = { 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78 };
    s.draft_fixed = 2.0;
    s.draft_step  = 0.0;
    return s;
}

common_spec_auto_params params_for(int n_min, int n_max, uint32_t seed = 1234) {
    common_spec_auto_params p;
    p.n_min = n_min;
    p.n_max = n_max;
    p.seed  = seed;
    return p;
}

// the time spent at each length at that length's exact rate, against the best length's: the cost of the choices
// (exploration, wrong moves), free of the sampling noise of a finite trace (~0.7 % s.d. over a few thousand windows)
double choice_ratio(const scenario & s, const run_stats & st, int n_min, int n_max) {
    double e = 0.0, t = 0.0;
    for (int n = n_min; n <= n_max; ++n) {
        double en, tn;
        s.window(n, en, tn);
        e += st.share(n) * en;
        t += st.share(n) * tn;
    }
    return t > 0.0 ? (e / t) / s.rate(s.best(n_min, n_max)) : 0.0;
}

void report(const char * what, const scenario & s, const run_stats & st, int n_min, int n_max) {
    const int b = s.best(n_min, n_max);
    printf("%-34s best fixed n = %d (%.1f tok/s), controller %.1f tok/s = %.1f %%; share of windows by n:", what, b,
           1000.0 * s.rate(b), 1000.0 * st.rate(), 100.0 * st.rate() / s.rate(b));
    int64_t tot = 0;
    for (int n = n_min; n <= n_max; ++n) {
        printf(" %d:%.2f", n, st.share(n));
        tot += st.at_width[n];
    }
    printf("; shadow drafts %.3f; at the lengths' exact rates %.1f %%\n", tot ? (double) st.n_shadow / tot : 0.0,
           100.0 * choice_ratio(s, st, n_min, n_max));
}

// settles on the best fixed length and stays within 2 % of its throughput
void test_converges(const scenario & s, int n_min, int n_max, bool shadow_ok, double min_ratio, double min_share,
                    const char * label) {
    const int b = s.best(n_min, n_max);
    common_spec_auto ctl(params_for(n_min, n_max));
    sim sm(42);
    const auto st = drive(ctl, sm, 6000, 1000, n_max, shadow_ok, [&](int) -> const scenario & { return s; });
    report(label, s, st, n_min, n_max);
    const double cr = choice_ratio(s, st, n_min, n_max);
    CHECK(cr >= min_ratio, "%s: the lengths chosen give %.4f of the best fixed length's rate, expected >= %.2f", label, cr,
          min_ratio);
    // the trace's own throughput, shadow steps included (its sampling noise is ~0.7 %)
    CHECK(st.rate() >= (min_ratio - 0.01) * s.rate(b), "%s: %.4f tok/ms < %.2f x best %.4f", label, st.rate(),
          min_ratio - 0.01, s.rate(b));
    // near ties (within 1 %) count as the best
    double share = 0.0;
    for (int n = n_min; n <= n_max; ++n) {
        if (s.rate(n) >= 0.99 * s.rate(b)) {
            share += st.share(n);
        }
    }
    CHECK(share >= min_share, "%s: %.2f of the windows at the best length(s), expected >= %.2f", label, share, min_share);
}

// the costs and the acceptance change at window `at`: the controller settles on the new best within `settle`
void test_regime(const scenario & a, const scenario & b, int n_min, int n_max, const char * label) {
    for (uint32_t seed : { 7u, 8u }) {
        common_spec_auto ctl(params_for(n_min, n_max, 99 + seed));
        sim sm(seed);
        const int at = 3000, settle = 600, n = 7000;
        drive(ctl, sm, at, at, n_max, true, [&](int) -> const scenario & { return a; });
        const int64_t regimes0 = ctl.n_regime_changes();
        const auto st = drive(ctl, sm, n - at, settle, n_max, true, [&](int) -> const scenario & { return b; });
        report(label, b, st, n_min, n_max);
        printf("  %s\n", ctl.describe().c_str());
        const int nb = b.best(n_min, n_max);
        const double cr = choice_ratio(b, st, n_min, n_max);
        CHECK(cr >= 0.98, "%s (seed %u): after the change the lengths chosen give %.4f of the best", label, seed, cr);
        CHECK(st.rate() >= 0.96 * b.rate(nb), "%s (seed %u): after the change %.4f tok/ms < 0.96 x best %.4f", label,
              seed, st.rate(), b.rate(nb));
        CHECK(ctl.n_regime_changes() > regimes0, "%s (seed %u): no regime change detected", label, seed);
    }
}

// what a server can feed the controller besides clean samples
void test_server_conditions() {
    const scenario fl = flat();
    const scenario hb = host_bound();

    // no usable time at all (the slot always shares its batches): the length holds, no probing back and forth
    for (const bool unknown : { false, true }) {
        common_spec_auto ctl(params_for(0, 6));
        sim sm(31);
        drive(ctl, sm, 3000, 0, 6, true, [&](int) -> const scenario & { return fl; }, 1 << 20,
              [&](int, common_spec_auto &, common_spec_auto_window & w, double &) {
                  if (unknown) { w.t_window_ms = -1.0; } else { w.cost_ok = false; }
              });
        printf("%-34s width %d, %lld switches in 3000 windows\n", unknown ? "times unknown" : "batches always shared",
               ctl.width(), (long long) ctl.n_switches());
        CHECK(ctl.width() == 2 && ctl.n_switches() <= 2, "%s: width %d after %lld switches (expected to hold 2)",
              unknown ? "unknown times" : "shared batches", ctl.width(), (long long) ctl.n_switches());
    }

    // shared batches first, then the slot alone: it settles once times come
    {
        common_spec_auto ctl(params_for(0, 6));
        sim sm(32);
        const auto st = drive(ctl, sm, 6000, 2000, 6, true, [&](int) -> const scenario & { return hb; }, 1 << 20,
                              [&](int i, common_spec_auto &, common_spec_auto_window & w, double &) {
                                  if (i < 1000) { w.cost_ok = false; }
                              });
        report("shared, then alone (host-bound)", hb, st, 0, 6);
        CHECK(choice_ratio(hb, st, 0, 6) >= 0.98, "shared then alone: %.4f of the best", choice_ratio(hb, st, 0, 6));
    }

    // one window in 20 slowed 2-5x by unrelated work (the server's queue): the choice holds up and no regime change
    // fires for it
    for (const scenario * s : { &hb, &fl }) {
        common_spec_auto ctl(params_for(0, 6));
        sim sm(33);
        std::mt19937 rng(34);
        const auto st = drive(ctl, sm, 6000, 1000, 6, true, [&](int) -> const scenario & { return *s; }, 1 << 20,
                              [&](int, common_spec_auto &, common_spec_auto_window & w, double & ms) {
                                  if (rng() % 20 == 0) {
                                      const double f = 2.0 + 3.0 * (rng() % 1000) / 1000.0;
                                      w.t_window_ms = w.t_draft_ms + (w.t_window_ms - w.t_draft_ms) * f;
                                      ms = w.t_window_ms;
                                  }
                              });
        const std::string label = std::string("slow windows (") + s->name + ")";
        report(label.c_str(), *s, st, 0, 6);
        CHECK(choice_ratio(*s, st, 0, 6) >= 0.98, "%s: %.4f of the best", label.c_str(), choice_ratio(*s, st, 0, 6));
        CHECK(ctl.n_regime_changes() <= 2, "%s: %lld regime changes", label.c_str(), (long long) ctl.n_regime_changes());
    }

    // requests of 60 windows: each request's first window is untimed (on_request), the estimates carry over
    {
        common_spec_auto ctl(params_for(0, 6));
        sim sm(35);
        const auto st = drive(ctl, sm, 6000, 1000, 6, true, [&](int) -> const scenario & { return fl; }, 1 << 20,
                              [&](int i, common_spec_auto & c, common_spec_auto_window &, double &) {
                                  if (i % 60 == 0) { c.on_request(); }
                              });
        report("requests of 60 windows (flat)", fl, st, 0, 6);
        CHECK(choice_ratio(fl, st, 0, 6) >= 0.98, "requests: %.4f of the best", choice_ratio(fl, st, 0, 6));
    }
}

void test_limits() {
    // n_max and the caller's limit bound the plan; n_min bounds the width
    common_spec_auto ctl(params_for(1, 4));
    sim sm(3);
    const scenario s = hopeless();
    for (int i = 0; i < 3000; ++i) {
        const int limit = (i % 50 == 0) ? 1 : 100;
        const auto plan = ctl.plan(limit, true);
        CHECK(plan.n_verify >= 0 && plan.n_verify <= 4, "n_verify %d outside [0, 4]", plan.n_verify);
        CHECK(plan.n_verify <= limit && plan.n_req <= limit, "plan %d/%d over the limit %d", plan.n_verify, plan.n_req, limit);
        CHECK(plan.n_req == plan.n_verify || plan.n_req == plan.n_verify + 1, "n_req %d vs n_verify %d", plan.n_req, plan.n_verify);
        CHECK(plan.n_req <= 4, "n_req %d above n_max", plan.n_req);
        CHECK(ctl.width() >= 1, "width %d below n_min 1", ctl.width());
        int tokens; double ms;
        ctl.observe(sm.run(s, plan, tokens, ms));
    }
    // with n_min = 1 the hopeless case stays at 1
    CHECK(ctl.width() == 1, "hopeless with n_min 1: width %d, expected 1", ctl.width());

    // no shadow request without permission
    common_spec_auto c2(params_for(0, 6));
    for (int i = 0; i < 500; ++i) {
        const auto plan = c2.plan(100, false);
        CHECK(plan.n_req == plan.n_verify, "a shadow draft without permission");
        int tokens; double ms;
        c2.observe(sm.run(flat(), plan, tokens, ms));
    }
    // a width of 0 with a limit of 0
    const auto plan0 = c2.plan(0, true);
    CHECK(plan0.n_verify == 0 && plan0.n_req == 0, "limit 0: plan %d/%d", plan0.n_verify, plan0.n_req);
}

void test_determinism() {
    std::vector<int> w1, w2;
    for (auto * w : { &w1, &w2 }) {
        common_spec_auto ctl(params_for(0, 6, 555));
        sim sm(11);
        const scenario s = flat();
        for (int i = 0; i < 2000; ++i) {
            const auto plan = ctl.plan(100, true);
            w->push_back(plan.n_verify * 10 + plan.n_req);
            int tokens; double ms;
            ctl.observe(sm.run(s, plan, tokens, ms));
        }
    }
    CHECK(w1 == w2, "two controllers with the same seed and inputs chose differently");
}

void test_overhead() {
    common_spec_auto ctl(params_for(0, 6));
    sim sm(5);
    const scenario s = flat();
    // pre-simulate the windows so that only the controller is timed
    std::vector<common_spec_auto_window> ws;
    {
        common_spec_auto pre(params_for(0, 6));
        for (int i = 0; i < 200000; ++i) {
            const auto plan = pre.plan(100, true);
            int tokens; double ms;
            const auto w = sm.run(s, plan, tokens, ms);
            pre.observe(w);
            ws.push_back(w);
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    int64_t sink = 0;
    for (const auto & w : ws) {
        const auto plan = ctl.plan(100, true);
        sink += plan.n_req;
        ctl.observe(w);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ws.size();
    printf("controller cost: %.3f us per window (plan + observe, decisions included; sink %lld)\n", us, (long long) sink);
    // the shortest windows measured are ~6 ms (everything on the device): 1 % of that is 60 us; a loaded or
    // unoptimized build stays far below this bound
    CHECK(us < 50.0, "controller cost %.3f us per window", us);
}

void test_estimates() {
    // after a long stable run the estimates match the simulated truth
    const scenario s = host_bound();
    common_spec_auto ctl(params_for(0, 6));
    sim sm(21);
    drive(ctl, sm, 8000, 0, 6, true, [&](int) -> const scenario & { return s; });
    printf("estimates after 8000 windows (%s): %s\n", s.name, ctl.describe().c_str());
    // r1 and the time of the settled width
    const double r1 = ctl.expected_tokens(1) - 1.0;
    CHECK(std::fabs(r1 - s.pk(1)) < 0.08, "acceptance of position 1: %.3f, truth %.3f", r1, s.pk(1));
    const double t1 = ctl.expected_ms(1);
    const double t1_true = s.draft_step + s.verify(2);
    CHECK(std::fabs(t1 / t1_true - 1.0) < 0.05, "time at n = 1: %.2f ms, truth %.2f", t1, t1_true);
    CHECK(ctl.epsilon() < 0.05, "probe probability %.3f after a stable run", ctl.epsilon());

    // the acceptance one position past the settled length is learned from shadow drafts: its estimate, averaged over
    // a long run, matches the truth (no bias from how the shadow outcome is recorded)
    for (const scenario & sc : { host_bound(), flat() }) {
        common_spec_auto c2(params_for(0, 6, 77));
        sim s2(78);
        drive(c2, s2, 2000, 2000, 6, true, [&](int) -> const scenario & { return sc; });
        const int n = c2.width();
        double sum = 0.0, truth = 1.0;
        int cnt = 0;
        for (int k = 1; k <= n + 1; ++k) {
            truth *= sc.pk(k);
        }
        // sampled at fixed intervals whatever the width (sampling only at width n would select the low estimates:
        // a high one moves the width to n + 1)
        for (int i = 0; i < 400; ++i) {
            drive(c2, s2, 50, 50, 6, true, [&](int) -> const scenario & { return sc; });
            sum += c2.expected_tokens(n + 1) - c2.expected_tokens(n);
            cnt++;
        }
        const double mean = cnt ? sum / cnt : 0.0;
        printf("%s: acceptance of position %d (shadow drafts) averaged over %d samples: %.3f, truth %.3f\n", sc.name,
               n + 1, cnt, mean, truth);
        // adaptive sampling leaves this estimate somewhat low on average (see rate_up()); the decisions add the
        // estimate's standard error, and test_converges("flat, 4 better by 2 %") checks that they still find n + 1
        CHECK(cnt > 100 && std::fabs(mean - truth) < 0.06, "%s: position %d estimate %.3f, truth %.3f", sc.name, n + 1,
              mean, truth);
    }
}

} // namespace

int main() {
    const scenario hb = host_bound(), fl = flat(), f4 = flat_four(), fp = flat_pmin(), hp = hopeless(),
                   bd = block_drafter();

    printf("exact rates (tok/s) by fixed draft length:\n");
    for (const scenario * s : { &hb, &fl, &f4, &fp, &hp, &bd }) {
        printf("  %-20s", s->name);
        for (int n = 0; n <= 6; ++n) {
            printf(" %d:%.1f", n, 1000.0 * s->rate(n));
        }
        printf("  best %d\n", s->best(0, 6));
    }
    // the scenarios are what they claim to be
    CHECK(hb.best(0, 6) == 1, "host-bound best %d", hb.best(0, 6));
    CHECK(fl.best(0, 6) >= 3 && fl.best(0, 6) <= 4, "flat best %d", fl.best(0, 6));
    CHECK(hp.best(0, 6) == 0, "hopeless best %d", hp.best(0, 6));
    CHECK(f4.best(0, 6) == 4 && f4.rate(4) > 1.015 * f4.rate(3), "flat-four best %d", f4.best(0, 6));
    CHECK(bd.best(0, 6) == 6, "block drafter best %d", bd.best(0, 6));

    test_converges(hb, 0, 6, true,  0.98, 0.85, "host-bound, shadow drafts");
    test_converges(fl, 0, 6, true,  0.98, 0.80, "flat, shadow drafts");
    test_converges(f4, 0, 6, true,  0.985, 0.75, "flat, 4 better by 2 %");
    test_converges(fp, 0, 6, true,  0.98, 0.70, "flat + p-min stops");
    test_converges(hp, 0, 6, true,  0.98, 0.85, "low acceptance (best: no draft)");
    test_converges(bd, 0, 6, true,  0.98, 0.80, "block drafter (best: the cap)");
    test_converges(hb, 0, 6, false, 0.97, 0.75, "host-bound, no shadow (rejection)");
    test_converges(fl, 0, 6, false, 0.97, 0.70, "flat, no shadow (rejection)");
    test_converges(fl, 1, 2, true,  0.98, 0.85, "flat, n_max 2 (best: the cap)");

    test_regime(fl, hb, 0, 6, "regime: flat -> host-bound");
    test_regime(hb, fl, 0, 6, "regime: host-bound -> flat");

    test_server_conditions();
    test_limits();
    test_determinism();
    test_estimates();
    test_overhead();

    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
