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
#include <memory>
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

// within one request on host-bound costs: drafting pays, then the text changes and acceptance collapses (drafting off
// pays), then it recovers. Drafting must stop within a few windows and come back within a few dozen (shadow drafts at
// width 0 are the probe back)
void test_off_and_back() {
    const scenario good = host_bound(); // best 1
    const scenario bad  = hopeless();   // best 0
    common_spec_auto ctl(params_for(0, 4, 4242));
    sim sm(51);
    drive(ctl, sm, 200, 200, 4, true, [&](int) -> const scenario & { return good; }); // a first request warms the slot
    ctl.on_request();
    int off_at = -1, back_at = -1;
    for (int i = 0; i < 600; ++i) {
        const scenario & s = (i < 200 || i >= 400) ? good : bad;
        const auto plan = ctl.plan(1 << 20, true);
        int tokens; double ms;
        ctl.observe(sm.run(s, plan, tokens, ms));
        if (i >= 200 && i < 400 && off_at < 0 && ctl.width() == 0) {
            off_at = i - 200 + 1;
        }
        if (i >= 400 && back_at < 0 && ctl.width() >= 1) {
            back_at = i - 400 + 1;
        }
    }
    printf("%-34s drafting stops %d windows after acceptance collapses, resumes %d windows after it recovers "
           "(%lld shifts detected)\n", "off and back within a request", off_at, back_at, (long long) ctl.n_shifts());
    CHECK(off_at >= 1 && off_at <= 16, "drafting stopped %d windows after the collapse (expected within 16)", off_at);
    CHECK(back_at >= 1 && back_at <= 48, "drafting resumed %d windows after the recovery (expected within 48)", back_at);
}

// what a server can feed the controller besides clean samples
void test_server_conditions() {
    const scenario fl = flat();
    const scenario hb = host_bound();

    // no usable time at all (the slot always shares its batches): the length holds at the cold start (1), no probing
    // back and forth
    for (const bool unknown : { false, true }) {
        common_spec_auto ctl(params_for(0, 6));
        sim sm(31);
        drive(ctl, sm, 3000, 0, 6, true, [&](int) -> const scenario & { return fl; }, 1 << 20,
              [&](int, common_spec_auto &, common_spec_auto_window & w, double &) {
                  if (unknown) { w.t_window_ms = -1.0; } else { w.cost_ok = false; }
              });
        printf("%-34s width %d, %lld switches in 3000 windows\n", unknown ? "times unknown" : "batches always shared",
               ctl.width(), (long long) ctl.n_switches());
        CHECK(ctl.width() == 1 && ctl.n_switches() <= 2, "%s: width %d after %lld switches (expected to hold 1)",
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

// ---------------------------------------------------------------------------------------------------------------------
// Replay of measured runs: 24 held-out prompts back to back on one slot, each with its own acceptance, as a server
// serves them. The profiles are per request: from fixed-n_max runs of the same prompts with the same draft head, the
// cumulative acceptance S_n = accepted / windows of each request at n_max = n, r_n = S_n - S_{n-1} (made non-increasing,
// >= 0), p_k = r_k / r_{k-1} (the runs' texts diverge, so a request's profile is a noisy fit). The window costs are
// fitted so that the replay's expected rate of every fixed n equals the measured token-weighted rate (verify time of
// width n + 1 = window time - the measured draft-call time).
//
// - "incumbent": a 3-bit MoE with the experts of 42 of 48 blocks in host RAM, a small MTP head (best fixed n = 1;
//   measured 26.2 / 29.1 / 27.9 / 24.9 / 20.9 / 18.9 tok/s at n = 0..5);
// - "student": a 1-bit-expert model entirely on the card with its own MTP head (best fixed n = 4; measured 109.6 /
//   129.2 / 142.7 / 158.4 / 165.5 / 155.0 / 149.1 tok/s at n = 0..6).

struct request_profile {
    int    tokens;  // tokens generated (the first comes from the prompt, the rest from verify windows)
    double p[6];    // acceptance of position k given positions < k accepted
};

// {tokens, {p_1 .. p_6}} per request, in the order they were served
static const request_profile INCUMBENT_PROFILES[] = {
    { 128, { 0.896, 0.966, 0.886, 0.418, 1.000, 0.0 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.0 } },
    {  10, { 0.800, 1.000, 0.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.671, 0.562, 0.374, 0.000, 0.000, 0.0 } },
    { 128, { 0.568, 0.733, 0.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.789, 0.714, 1.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.896, 0.838, 1.000, 0.404, 1.000, 0.0 } },
    {   8, { 1.000, 0.000, 0.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.896, 0.720, 0.865, 0.772, 0.745, 0.0 } },
    { 128, { 0.649, 0.379, 0.489, 0.000, 0.000, 0.0 } },
    { 128, { 0.896, 0.611, 0.935, 0.593, 1.000, 0.0 } },
    { 128, { 0.740, 0.950, 0.453, 1.000, 0.000, 0.0 } },
    { 128, { 0.954, 0.846, 0.720, 0.871, 1.000, 0.0 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.0 } },
    {  62, { 0.906, 0.589, 1.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.693, 0.561, 1.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.740, 0.463, 1.000, 0.158, 0.000, 0.0 } },
    {  53, { 0.857, 0.722, 0.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.841, 0.608, 0.469, 0.704, 0.742, 0.0 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.896, 0.778, 0.620, 0.538, 0.757, 0.0 } },
    { 128, { 0.396, 0.387, 1.000, 0.000, 0.000, 0.0 } },
    { 128, { 0.608, 0.897, 0.000, 0.000, 0.000, 0.0 } },
    {   6, { 0.667, 0.000, 0.000, 0.000, 0.000, 0.0 } },
};

static const request_profile STUDENT_PROFILES[] = {
    { 128, { 0.924, 0.722, 1.000, 0.480, 0.375, 1.000 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 } },
    {  11, { 1.000, 0.500, 0.000, 0.000, 0.000, 0.000 } },
    { 128, { 0.764, 0.608, 0.267, 1.000, 0.518, 0.000 } },
    { 128, { 0.649, 0.516, 0.094, 1.000, 0.000, 0.000 } },
    { 128, { 0.814, 0.830, 0.789, 0.596, 0.583, 1.000 } },
    { 128, { 0.896, 0.611, 1.000, 0.747, 0.480, 0.000 } },
    {   8, { 1.000, 0.000, 0.000, 0.000, 0.000, 0.000 } },
    { 128, { 0.789, 0.714, 0.949, 0.257, 0.537, 1.000 } },
    { 128, { 0.954, 0.615, 0.591, 0.397, 1.000, 0.000 } },
    { 128, { 0.764, 0.557, 0.823, 1.000, 0.956, 0.285 } },
    { 128, { 0.841, 0.894, 0.673, 0.314, 1.000, 1.000 } },
    { 128, { 0.924, 0.842, 0.608, 0.544, 1.000, 0.964 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 } },
    {  68, { 0.914, 0.904, 0.544, 1.000, 0.000, 0.000 } },
    { 128, { 0.671, 0.951, 0.616, 0.000, 0.000, 0.000 } },
    { 128, { 0.764, 0.770, 0.000, 0.000, 0.000, 0.000 } },
    {   4, { 0.500, 0.000, 0.000, 0.000, 0.000, 0.000 } },
    { 128, { 0.764, 0.888, 0.857, 1.000, 0.195, 1.000 } },
    {   1, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 } },
    { 128, { 0.924, 0.612, 0.700, 1.000, 0.228, 1.000 } },
    { 128, { 0.337, 0.365, 0.000, 0.000, 0.000, 0.000 } },
    { 128, { 0.764, 0.289, 1.000, 0.201, 0.000, 0.000 } },
    {   2, { 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 } },
};

static const int N_PROFILES = 24;

struct replay_costs {
    const char * name;
    double verify[8];   // [w], w = 1..7: ms of a verify window of width w, without the draft call
    double draft[8];    // [s], s = 1..7: ms of a draft call of s steps
    double rebuild_ms;  // a verify window whose width differs from the previous one rebuilds the graph
    double noise;       // relative s.d. of the times
};

// fitted as above (the last width and step extrapolated)
static replay_costs incumbent_costs(double rebuild) {
    return { "incumbent", { 0, 38.12, 58.83, 77.86, 97.67, 119.25, 133.57, 150.0 },
             { 0, 1.46, 2.83, 4.83, 7.73, 10.04, 12.5, 15.0 }, rebuild, 0.03 };
}

static replay_costs student_costs(double rebuild) {
    return { "student", { 0, 9.12, 12.53, 13.38, 12.64, 11.90, 12.49, 12.54 },
             { 0, 1.21, 2.61, 3.63, 4.62, 5.63, 6.57, 7.5 }, rebuild, 0.03 };
}

// a policy: the controller, a fixed length, or the per-request oracle
struct policy {
    virtual ~policy() = default;
    virtual void on_request(int /*i*/) {}
    virtual common_spec_auto_plan plan(int limit) = 0;
    virtual void observe(const common_spec_auto_window &) {}
};

struct fixed_policy : policy {
    int n;
    explicit fixed_policy(int n) : n(n) {}
    common_spec_auto_plan plan(int limit) override {
        common_spec_auto_plan p;
        p.n_verify = p.n_req = std::max(0, std::min(n, limit));
        return p;
    }
};

// the expected tokens per ms of request profile pr at fixed n under costs c (no rebuilds within a request)
static double profile_rate(const request_profile & pr, int n, const replay_costs & c) {
    double e = 1.0, r = 1.0;
    for (int k = 1; k <= n; ++k) {
        r *= pr.p[k - 1];
        e += r;
    }
    return e / (c.verify[n + 1] + (n > 0 ? c.draft[n] : 0.0));
}

struct oracle_policy : fixed_policy {
    const request_profile * prof;
    const replay_costs *    costs;
    int                     cap;
    oracle_policy(const request_profile * prof, const replay_costs * costs, int cap) : fixed_policy(0), prof(prof), costs(costs), cap(cap) {}
    void on_request(int i) override {
        n = 0;
        for (int m = 1; m <= cap; ++m) {
            if (profile_rate(prof[i], m, *costs) > profile_rate(prof[i], n, *costs)) {
                n = m;
            }
        }
    }
};

struct auto_policy : policy {
    common_spec_auto ctl;
    explicit auto_policy(const common_spec_auto_params & p) : ctl(p) {}
    void on_request(int) override { ctl.on_request(); }
    common_spec_auto_plan plan(int limit) override { return ctl.plan(limit, true); }
    void observe(const common_spec_auto_window & w) override { ctl.observe(w); }
};

struct replay_stats {
    double tokens = 0.0, ms = 0.0;
    std::vector<double> win_by_n = std::vector<double>(8, 0.0);
    void add(const replay_stats & o) {
        tokens += o.tokens;
        ms     += o.ms;
        for (size_t i = 0; i < win_by_n.size(); ++i) { win_by_n[i] += o.win_by_n[i]; }
    }
    double rate() const { return ms > 0.0 ? 1000.0 * tokens / ms : 0.0; } // tok/s
};

// serve the requests [first, last) of prof under costs c with policy pol; one rng per (seed, request) so that every
// policy meets the same luck request by request as far as its draws go
static replay_stats replay(policy & pol, const request_profile * prof, int first, int last, const replay_costs & c,
                           uint32_t seed) {
    replay_stats st;
    int prev_width = -1;
    for (int i = first; i < last; ++i) {
        std::mt19937 rng(seed * 7919u + (uint32_t) i);
        auto u = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
        auto jitter = [&] { return std::max(0.5, 1.0 + std::normal_distribution<double>(0.0, c.noise)(rng)); };
        pol.on_request(i);
        int remaining = prof[i].tokens - 1;
        while (remaining > 0) {
            const auto plan = pol.plan(remaining - 1);
            common_spec_auto_window w;
            w.n_verify   = plan.n_verify;
            w.n_req      = plan.n_req;
            w.n_drafted  = plan.n_req;              // no p-min stops in the measured runs
            w.n_verified = std::min(w.n_drafted, plan.n_verify);
            int acc = 0;
            while (acc < w.n_verified && u() < prof[i].p[acc]) {
                acc++;
            }
            w.n_accepted = acc;
            if (plan.n_req > plan.n_verify && acc == plan.n_verify) {
                w.shadow = u() < prof[i].p[plan.n_verify] ? 1 : 0;
            }
            const int width = w.n_verified + 1;
            w.t_draft_ms = plan.n_req > 0 ? c.draft[plan.n_req] * jitter() : 0.0;
            double t_v = c.verify[width] * jitter();
            if (width != prev_width) {
                t_v += c.rebuild_ms; // a new verify shape (the first window of every request too: after the prompt)
            }
            prev_width = width;
            w.t_window_ms = w.t_draft_ms + t_v;
            // TEST_SPEC_AUTO_TRACE=<seed>: the controller's window lengths of that seed on stderr, "request:length[s]"
            // (s: a shadow draft), to see how it moves request by request
            static const char * trace = getenv("TEST_SPEC_AUTO_TRACE");
            if (trace && seed == (uint32_t) atoi(trace) && dynamic_cast<auto_policy *>(&pol)) {
                fprintf(stderr, "%d:%d%s ", i, plan.n_verify, plan.n_req > plan.n_verify ? "s" : "");
            }
            const int produced = std::min(acc + 1, remaining);
            remaining -= produced;
            st.tokens += produced;
            st.ms     += w.t_window_ms;
            st.win_by_n[std::min(plan.n_verify, 7)] += 1.0;
            pol.observe(w);
        }
        prev_width = -1; // the prompt of the next request runs at another shape
    }
    return st;
}

static const int REPLAY_SEEDS = 16;

// one policy over every seed (a fresh policy per seed: each seed is a fresh server)
template <typename make_t>
static replay_stats replay_seeds(const make_t & make, const request_profile * prof, int first, int last,
                                 const replay_costs & c) {
    replay_stats all;
    for (int s = 0; s < REPLAY_SEEDS; ++s) {
        auto pol = make(s);
        all.add(replay(*pol, prof, first, last, c, 1000u + (uint32_t) s));
    }
    return all;
}

static common_spec_auto_params replay_params(int cap, int s) {
    common_spec_auto_params p;
    p.n_min = 0;
    p.n_max = cap;
    p.seed  = 0x5eedu + (uint32_t) s;
    return p;
}

// auto against every fixed length and the per-request oracle on one profile set; returns auto / best fixed
static double replay_case(const char * label, const request_profile * prof, const replay_costs & c, int cap,
                          double gate) {
    printf("replay %-30s (rebuild %4.1f ms), token-weighted tok/s over %d seeds:", label, c.rebuild_ms, REPLAY_SEEDS);
    double best_fixed = 0.0;
    int    best_n     = 0;
    for (int n = 0; n <= cap; ++n) {
        const auto st = replay_seeds([&](int) { return std::unique_ptr<policy>(new fixed_policy(n)); }, prof, 0,
                                     N_PROFILES, c);
        printf(" n%d %.2f", n, st.rate());
        if (st.rate() > best_fixed) {
            best_fixed = st.rate();
            best_n     = n;
        }
    }
    const auto orc = replay_seeds([&](int) { return std::unique_ptr<policy>(new oracle_policy(prof, &c, cap)); }, prof,
                                  0, N_PROFILES, c);
    replay_stats au;
    double switches = 0.0, rebuild = 0.0;
    for (int s = 0; s < REPLAY_SEEDS; ++s) {
        auto_policy pol(replay_params(cap, s));
        au.add(replay(pol, prof, 0, N_PROFILES, c, 1000u + (uint32_t) s));
        switches += pol.ctl.n_switches();
        rebuild  += pol.ctl.rebuild_ms();
    }
    double tot = 0.0;
    for (double x : au.win_by_n) { tot += x; }
    printf(" | oracle %.2f | auto %.2f = %.1f %% of n%d, %.1f %% of the oracle; auto's windows by n:", orc.rate(),
           au.rate(), 100.0 * au.rate() / best_fixed, best_n, 100.0 * au.rate() / orc.rate());
    for (int n = 0; n <= cap; ++n) {
        printf(" %d:%.2f", n, au.win_by_n[n] / std::max(1.0, tot));
    }
    printf("; %.1f switches per request, rebuild measured %.1f ms\n", switches / (REPLAY_SEEDS * N_PROFILES),
           rebuild / REPLAY_SEEDS);
    if (gate > 0.0) {
        CHECK(au.rate() >= gate * best_fixed, "replay %s: auto %.2f tok/s < %.3f x best fixed n%d %.2f", label,
              au.rate(), gate, best_n, best_fixed);
    }
    return au.rate() / best_fixed;
}

// one slot serves the requests of one setup, then of the other (a cost and acceptance regime change between them);
// the second half against the best fixed length of the second half
static void replay_regime(const char * label, const request_profile * pa, const replay_costs & ca,
                          const request_profile * pb, const replay_costs & cb, int cap, double gate) {
    replay_stats au_b;
    for (int s = 0; s < REPLAY_SEEDS; ++s) {
        auto_policy pol(replay_params(cap, s));
        replay(pol, pa, 0, N_PROFILES, ca, 2000u + (uint32_t) s);
        au_b.add(replay(pol, pb, 0, N_PROFILES, cb, 3000u + (uint32_t) s));
    }
    double best_fixed = 0.0;
    int    best_n     = 0;
    for (int n = 0; n <= cap; ++n) {
        replay_stats st;
        for (int s = 0; s < REPLAY_SEEDS; ++s) {
            fixed_policy pol(n);
            st.add(replay(pol, pb, 0, N_PROFILES, cb, 3000u + (uint32_t) s));
        }
        if (st.rate() > best_fixed) {
            best_fixed = st.rate();
            best_n     = n;
        }
    }
    printf("replay %-30s second half: auto %.2f tok/s = %.1f %% of the best fixed n%d (%.2f)\n", label, au_b.rate(),
           100.0 * au_b.rate() / best_fixed, best_n, best_fixed);
    CHECK(au_b.rate() >= gate * best_fixed, "replay %s: second half %.2f < %.3f x %.2f", label, au_b.rate(), gate,
          best_fixed);
}

static void test_replay() {
    // the gate: the measured setups with a moderate rebuild cost
    replay_case("incumbent, cap 4",         INCUMBENT_PROFILES, incumbent_costs(5.0), 4, 0.985);
    replay_case("student, cap 6",           STUDENT_PROFILES,   student_costs(1.0),   6, 0.985);
    // how the result depends on what a width change costs (not gated: the rebuild cost is measured on the GPU)
    replay_case("incumbent, cap 4",         INCUMBENT_PROFILES, incumbent_costs(0.0), 4, 0.0);
    replay_case("incumbent, cap 4",         INCUMBENT_PROFILES, incumbent_costs(20.0), 4, 0.0);
    replay_case("incumbent, cap 6",         INCUMBENT_PROFILES, incumbent_costs(5.0), 6, 0.0);
    replay_case("student, cap 6",           STUDENT_PROFILES,   student_costs(0.0),   6, 0.0);
    replay_case("student, cap 6",           STUDENT_PROFILES,   student_costs(4.0),   6, 0.0);
    // regime changes both ways on one slot
    replay_regime("incumbent -> student",   INCUMBENT_PROFILES, incumbent_costs(5.0), STUDENT_PROFILES,
                  student_costs(1.0), 6, 0.98);
    replay_regime("student -> incumbent",   STUDENT_PROFILES, student_costs(1.0), INCUMBENT_PROFILES,
                  incumbent_costs(5.0), 6, 0.98);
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
    test_converges(f4, 0, 6, true,  0.985, 0.60, "flat, 4 better by 2 %");
    test_converges(fp, 0, 6, true,  0.98, 0.70, "flat + p-min stops");
    test_converges(hp, 0, 6, true,  0.98, 0.85, "low acceptance (best: no draft)");
    test_converges(bd, 0, 6, true,  0.98, 0.80, "block drafter (best: the cap)");
    test_converges(hb, 0, 6, false, 0.97, 0.75, "host-bound, no shadow (rejection)");
    test_converges(fl, 0, 6, false, 0.97, 0.70, "flat, no shadow (rejection)");
    test_converges(fl, 1, 2, true,  0.98, 0.85, "flat, n_max 2 (best: the cap)");

    test_regime(fl, hb, 0, 6, "regime: flat -> host-bound");
    test_regime(hb, fl, 0, 6, "regime: host-bound -> flat");

    test_replay();
    test_off_and_back();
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
