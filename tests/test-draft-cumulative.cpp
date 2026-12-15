// Basalt's draft-length rules (its draft-rule header, through common/draft-cumulative.h) on the CPU: the bin tables,
// the cumulative products and the stop index, the per-request threshold's movement, the CPU-bytes scale, and the
// cost-aware rule (chance, keep, window, the adapt state's fill and cost). Basalt ships no tests for this header;
// every expected value here was computed by hand from Basalt's source (fork addition, Basalt port round K, design e).
// Written by an AI agent (Claude Opus 5.5).

#include "../common/draft-cumulative.h"
#include "../common/speculative-mtp-rule.h"

#include <cmath>
#include <cstdio>

using namespace basalt::core;

static int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); g_failures++; } } while (0)

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static void test_bins() {
    // MTP: p < 0.30 -> 0.12, < 0.50 -> 0.26, < 0.70 -> 0.43, < 0.80 -> 0.51, < 0.90 -> 0.59, < 0.95 -> 0.66,
    // < 0.99 -> 0.79, else 0.96 (each bin's lower edge belongs to it)
    CHECK(draft_cumulative_acc(draft_cumulative_table::Mtp, 0.25f)  == 0.12f);
    CHECK(draft_cumulative_acc(draft_cumulative_table::Mtp, 0.30f)  == 0.26f);
    CHECK(draft_cumulative_acc(draft_cumulative_table::Mtp, 0.85f)  == 0.59f);
    CHECK(draft_cumulative_acc(draft_cumulative_table::Mtp, 0.97f)  == 0.79f);
    CHECK(draft_cumulative_acc(draft_cumulative_table::Mtp, 0.995f) == 0.96f);
    // DFlash2: 0.12, 0.32, 0.50, 0.64, 0.75, 0.85, 0.93, 0.99 on the same edges
    CHECK(draft_cumulative_acc(draft_cumulative_table::Dflash2, 0.6f)  == 0.50f);
    CHECK(draft_cumulative_acc(draft_cumulative_table::Dflash2, 0.97f) == 0.93f);
}

static void test_keep() {
    // products 0.96, 0.96 * 0.79 = 0.7584, * 0.59 = 0.447456, * 0.59 = 0.26399904: against 0.35 the first stop is j = 3
    const float probs[4] = { 0.995f, 0.97f, 0.85f, 0.85f };
    CHECK( draft_keep(draft_cumulative_table::Mtp, probs, 0, draft_cumulative_base0));
    CHECK( draft_keep(draft_cumulative_table::Mtp, probs, 1, draft_cumulative_base0));
    CHECK( draft_keep(draft_cumulative_table::Mtp, probs, 2, draft_cumulative_base0));
    CHECK(!draft_keep(draft_cumulative_table::Mtp, probs, 3, draft_cumulative_base0));
    // the adapt state with nothing observed keeps the base threshold
    draft_cumulative_adapt a(draft_cumulative_table::Mtp);
    CHECK(a.th() == draft_cumulative_base0);
    CHECK( a.keep(probs, 2));
    CHECK(!a.keep(probs, 3));
}

static void test_adapt() {
    // window 1: drafts {0.995, 0.97}, both accepted. e = 0.96 + 0.7584 = 1.7184, obs 2 -> ratio 1.1639 >= 1.1, t = 1,
    // the threshold falls to min(kLo, base) = 0.25
    const float probs[2] = { 0.995f, 0.97f };
    draft_cumulative_adapt a(draft_cumulative_table::Mtp);
    a.observe(probs, 2, 2);
    CHECK(near(a.exp, 1.7184, 1e-6));
    CHECK(near(a.obs, 2.0, 1e-12));
    CHECK(near(a.th(), 0.25, 1e-6));
    // now a stop at j = 3 above moves out: 0.26399904 >= 0.25
    const float probs4[4] = { 0.995f, 0.97f, 0.85f, 0.85f };
    CHECK(a.keep(probs4, 3));
    // window 2: the same drafts, none accepted. obs 2 * 0.97 = 1.94, exp 1.7184 * 0.97 + 1.7184 = 3.385248,
    // ratio 0.573 <= 0.9, t = 0, back at the base
    a.observe(probs, 2, 0);
    CHECK(near(a.obs, 1.94, 1e-9));
    CHECK(near(a.exp, 3.385248, 1e-6));
    CHECK(near(a.th(), 0.35, 1e-6));
    // an expected count below 0.5 leaves the threshold alone: e = 0.12
    draft_cumulative_adapt b(draft_cumulative_table::Mtp);
    const float low[1] = { 0.25f };
    b.observe(low, 1, 1);
    CHECK(near(b.exp, 0.12, 1e-6));
    CHECK(b.th() == draft_cumulative_base0);
    // no drafts: nothing moves
    b.observe(low, 0, 0);
    CHECK(near(b.exp, 0.12, 1e-6));
}

static void test_scale() {
    // the CPU-served expert MB ramp from 1.1 to 3.5 maps the scale from 1 to 1.5
    draft_cumulative_cpu_mb() = 0.0f;
    CHECK(near(draft_cumulative_scale(), 1.0, 1e-6));
    draft_cumulative_cpu_mb() = 2.3f;
    CHECK(near(draft_cumulative_scale(), 1.25, 1e-6));
    CHECK(near(draft_cumulative_base(), 0.4375, 1e-6));
    draft_cumulative_cpu_mb() = 5.0f;
    CHECK(near(draft_cumulative_scale(), 1.5, 1e-6));
    draft_cumulative_cpu_mb() = 0.0f;
}

static void test_rule() {
    // log-odds blend: 0.35 * ln(0.8 / 0.2) + 0.65 * ln(0.9 / 0.1) = 1.913399, sigmoid 0.871399
    CHECK(near(draft_rule_chance(0.8f, 0.9f), 0.871399, 1e-4));
    CHECK(near(draft_rule_chance(0.5f, 0.5f), 0.5, 1e-6));

    // hist 0.5 and p 0.5 everywhere (chance 0.5), cost[t] = 1 + 0.17 (t - 1), cost[0] = 1:
    //   j = 0: 0.5 * 1.00 = 0.5    >= 1.00 * 0.17 = 0.17   keep
    //   j = 1: 0.25 * 1.17 = 0.2925 >= 1.50 * 0.17 = 0.255  keep
    //   j = 2: 0.125 * 1.34 = 0.1675 <  1.75 * 0.17 = 0.2975 stop
    DraftRule r;
    r.on = 1.0f;
    r.cost[0] = 1.0f;
    for (int t = 1; t <= kDraftRuleMax + 1; ++t) {
        r.cost[t] = 1.0f + 0.17f * (float) (t - 1);
    }
    for (int j = 0; j < kDraftRuleMax; ++j) {
        r.hist[j] = 0.5f;
    }
    const float probs[5] = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
    CHECK( draft_rule_keep(probs, 0, r));
    CHECK( draft_rule_keep(probs, 1, r));
    CHECK(!draft_rule_keep(probs, 2, r));
    // tokens per cost: t = 1: 1, t = 2: 1.5 / 1.17 = 1.282, t = 3: 1.75 / 1.34 = 1.306, t = 4: 1.875 / 1.51 = 1.242
    CHECK(DraftRuleAdapt::window(r, probs, 5, 17) == 3);
    CHECK(DraftRuleAdapt::window(r, probs, 5, 2) == 2);
    // with no drafts made yet: survival 0.5 alone already pays at t = 2 (1.5 / 1.17 > 1)
    CHECK(!DraftRuleAdapt::skip_drafts(r, 17));
    // a dear window makes no-draft rounds the better choice
    DraftRule dear = r;
    for (int t = 2; t <= kDraftRuleMax + 1; ++t) {
        dear.cost[t] = 2.0f * (float) t;
    }
    CHECK(DraftRuleAdapt::skip_drafts(dear, 17));
    // the deepest draft never stays: j + 2 > kDraftRuleMax + 1
    float many[kDraftRuleMax] = {};
    CHECK(!draft_rule_keep(many, kDraftRuleMax, r));
}

static void test_rule_adapt() {
    // one window of 3 drafts with 1 accepted: depths 0 and 1 were tested, depth 0 accepted.
    //   emp0 = (2.4 + 1) / (3.4 + 1) = 0.772727 (>= 2.4 / 3.4, so the deeper prior stays 2.4)
    //   hist[1] = (2.4 + 0) / (3.4 + 1) = 0.545454, hist[2] = 2.4 / 3.4 = 0.705882
    DraftRuleAdapt s;
    s.observe(3, 1);
    CHECK(near(s.attempts[0], 1.0, 1e-6) && near(s.accepts[0], 1.0, 1e-6));
    CHECK(near(s.attempts[1], 1.0, 1e-6) && near(s.accepts[1], 0.0, 1e-6));
    CHECK(near(s.attempts[2], 0.0, 1e-6));
    DraftRule r;
    s.fill(r);
    CHECK(r.on == 1.0f);
    CHECK(near(r.hist[0], 0.772727, 1e-5));
    CHECK(near(r.hist[1], 0.545454, 1e-5));
    CHECK(near(r.hist[2], 0.705882, 1e-5));
    // no round measured: cost(t) = 1 + 0.17 (t - 1), cost[0] = cost[1]
    CHECK(near(r.cost[1], 1.0, 1e-6));
    CHECK(near(r.cost[5], 1.68, 1e-6));
    CHECK(near(r.cost[0], 1.0, 1e-6));
    // a weak first depth weakens the deeper prior: a window of 1 draft, none accepted, after the one above.
    //   decay 0.92: attempts[0] = 0.92 + 1, accepts[0] = 0.92; emp0 = (2.4 + 0.92) / (3.4 + 1.92) = 0.624060
    //   below 2.4 / 3.4, so deeper = 3.4 * 0.624060 = 2.121805; hist[1] = (2.121805 + 0) / (3.4 + 0.92) = 0.491159
    s.observe(1, 0);
    s.fill(r);
    CHECK(near(r.hist[0], 0.624060, 1e-5));
    CHECK(near(r.hist[1], 0.491159, 1e-5));

    // round times: a size's first two rounds only warm up; the third sets its EMA
    DraftRuleAdapt m;
    m.observe_ms(2, 5.0);
    m.observe_ms(2, 5.0);
    CHECK(m.n[2] == 0.0);
    m.observe_ms(2, 5.0);
    CHECK(near(m.n[2], 1.0, 1e-12) && near(m.ms[2], 5.0, 1e-12));
    // one size measured: the line through it takes the resident shape's slope, 0.17 * 5 / 1.17 = 0.726496 a row
    CHECK(near(m.cost(3), 5.726496, 1e-5));
    CHECK(near(m.cost(1), 4.273504, 1e-5));
    // rounds outside the table are ignored
    m.observe_ms(kDraftRuleMax + 2, 5.0);
    m.observe_ms(3, 0.0);
    CHECK(m.warm[3] == 0);
}

// The MTP draft loop's per-sequence window (common_mtp_cumulative_seq, common/speculative-mtp-rule.h), review of round
// K, S3: a verdict moves the threshold only when it is about this window's drafts. Before the fix the loop observed a
// verdict given for another drafter's window (is_other) and a window dropped before verification (fewer than n_min
// drafts).
static void test_window() {
    using seq = common_mtp_cumulative_seq<draft_cumulative_adapt>;
    const float p[4] = { 0.995f, 0.97f, 0.85f, 0.85f };

    // offer: drafts 0 to 2 join the window, draft 3 stops it (test_keep's products against 0.35)
    seq s{ draft_cumulative_adapt(draft_cumulative_table::Mtp) };
    s.begin();
    CHECK( s.offer(p[0]) && s.offer(p[1]) && s.offer(p[2]));
    CHECK(!s.offer(p[3]));
    CHECK(s.probs.size() == 3);

    // a verdict on another drafter's window: nothing observed, the window is closed
    s.accept(3, /*is_other =*/ true);
    CHECK(s.adapt.exp == 0.0 && s.adapt.obs == 0.0);
    CHECK(s.probs.empty());

    // a window dropped before verification, then a verdict (the server's count for the step): nothing observed
    s.begin();
    CHECK(s.offer(p[0]) && s.offer(p[1]));
    s.discard();
    s.accept(0, false);
    CHECK(s.adapt.exp == 0.0 && s.adapt.obs == 0.0);

    // this window's verdict: observed as test_adapt's window 1 (both accepted: the threshold falls to 0.25)
    s.begin();
    CHECK(s.offer(p[0]) && s.offer(p[1]));
    s.accept(2, false);
    CHECK(near(s.adapt.exp, 1.7184, 1e-6));
    CHECK(near(s.adapt.th(), 0.25, 1e-6));
    CHECK(s.probs.empty());
    // a count above the window's drafts counts the window's drafts only
    s.begin();
    CHECK(s.offer(p[0]));
    s.accept(5, false);
    CHECK(near(s.adapt.obs, 2.0*0.97 + 1.0, 1e-9));
}

int main() {
    test_bins();
    test_keep();
    test_adapt();
    test_scale();
    test_rule();
    test_rule_adapt();
    test_window();
    if (g_failures) {
        std::fprintf(stderr, "test-draft-cumulative: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-draft-cumulative: all checks passed\n");
    return 0;
}
