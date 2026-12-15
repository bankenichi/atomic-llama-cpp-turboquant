// The MoE cache's residency table (src/llama-moe-cache-lru.h) lending its last slots and taking them back, on the CPU:
// the trades that move the experts used lately out of the lent slots before a loan (Basalt's plan_routed_trades), the
// entries a loan takes, their refill after it in Basalt's order (order_loan_return: the most used first) with the two
// skips (an expert that entered another slot during the loan, a slot that holds an expert again), and the loan's size
// (Basalt's loan_plan: the largest chunk on the 256-token grid that leaves the cache its floor). Expected slots are
// worked out by hand from the table's rules. Fork addition, Basalt port round K, design d.
// Written by an AI agent (Claude Opus 5.5).

#include "../src/llama-moe-cache-lru.h"

#include <cstdio>
#include <vector>

using llama_moe::moe_cache_lru;
namespace llama_moe_loan = llama_moe::loan;

static int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); g_failures++; } } while (0)

// one layer of n_expert experts in n_slots slots, warm-started with experts 0..n_place-1 in slots 0..n_place-1, each
// one more used than the last (place() in order of increasing frequency, as the cache's profile start does)
struct table {
    moe_cache_lru lru;
    std::vector<int32_t> map;

    table(int32_t n_expert, int32_t n_slots, int32_t n_place) {
        lru.init(1, n_expert, n_slots);
        map.assign(n_expert, lru.empty);
        lru.slot_map[0] = map.data();
        for (int32_t e = 0; e < n_place; ++e) {
            CHECK(lru.place(lru.make_key(0, e), 0.01f*(e + 1)) == e);
        }
    }

    // a ubatch of one token that selects expert e
    void select(int32_t e) {
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        CHECK(lru.plan(0, &e, 1, 1, 1, 0, [](size_t) { return (size_t) 0; }, fills, cpu, n_hit));
    }
};

// a loan of the top three slots without trades: the entries it takes, and all three back in their slots, the most used
// first
static void test_lend_refill() {
    table t(8, 8, 8);
    t.lru.lend(5, 8);
    CHECK(t.lru.n_lent == 3 && t.lru.n_filled == 5);
    CHECK(t.lru.lent.size() == 3);
    CHECK(t.lru.lent[0].first == 5 && t.lru.lent[0].second == 5);
    CHECK(t.lru.lent[2].first == 7 && t.lru.lent[2].second == 7);
    CHECK(t.map[5] == t.lru.empty && t.map[6] == t.lru.empty && t.map[7] == t.lru.empty);

    t.lru.give_back();
    const auto back = t.lru.refill();
    CHECK(back.size() == 3);
    // expert 7 was placed most used, then 6, then 5
    CHECK(back.size() == 3 && back[0].first == 7 && back[1].first == 6 && back[2].first == 5);
    CHECK(t.map[5] == 5 && t.map[6] == 6 && t.map[7] == 7);
    CHECK(t.lru.key_of[5] == 5 && t.lru.key_of[6] == 6 && t.lru.key_of[7] == 7);
    CHECK(t.lru.n_filled == 8);
    CHECK(t.lru.lent.empty());
    // a second refill has nothing to give back
    CHECK(t.lru.refill().empty());
}

// during the loan expert 7 enters the cache again: it takes the first slot given back (5), so expert 7 is not refilled
// (already cached) and expert 5 is not either (its slot holds 7); only 6 goes back
static void test_refill_skips() {
    table t(8, 8, 8);
    t.lru.lend(5, 8);
    t.lru.give_back();
    t.select(7);
    CHECK(t.map[7] == 5);
    const auto back = t.lru.refill();
    CHECK(back.size() == 1 && back[0].first == 6 && back[0].second == 6);
    CHECK(t.map[6] == 6 && t.map[7] == 5 && t.map[5] == t.lru.empty);
    CHECK(t.lru.n_filled == 7);
}

// six experts in six slots, the loan takes slots 4 and 5, which hold the two most used: they trade with the two least
// used below (5 with 0, 4 with 1), the loan takes 0 and 1 instead, and the refill brings those back, so all six stay
static void test_trades() {
    table t(8, 6, 6);
    std::vector<llama_moe_loan::RoutedTrade> trades;
    t.lru.trade_before_lend(4, trades);
    CHECK(trades.size() == 2);
    if (trades.size() == 2) {
        CHECK(trades[0].hot == 5 && trades[0].cold == 0 && trades[0].from == 5 && trades[0].to == 0 && !trades[0].from_ram);
        CHECK(trades[1].hot == 4 && trades[1].cold == 1 && trades[1].from == 4 && trades[1].to == 1 && !trades[1].from_ram);
    }
    CHECK(t.map[5] == 0 && t.map[4] == 1 && t.map[0] == 5 && t.map[1] == 4);
    CHECK(t.lru.key_of[0] == 5 && t.lru.key_of[1] == 4 && t.lru.key_of[4] == 1 && t.lru.key_of[5] == 0);

    t.lru.lend(4, 6);
    CHECK(t.lru.lent.size() == 2);
    CHECK(t.map[0] == t.lru.empty && t.map[1] == t.lru.empty);
    CHECK(t.map[5] == 0 && t.map[4] == 1 && t.map[2] == 2 && t.map[3] == 3);

    t.lru.give_back();
    const auto back = t.lru.refill();
    CHECK(back.size() == 2 && back[0].first == 1 && back[1].first == 0);
    CHECK(t.map[0] == 5 && t.map[1] == 4 && t.map[5] == 0 && t.map[4] == 1);
    CHECK(t.lru.n_filled == 6);
    // the lists still give a victim: an expert not cached takes a slot, and the table stays at six experts
    t.select(6);
    CHECK(t.map[6] >= 0 && t.map[6] < 6);
    CHECK(t.lru.n_filled == 6);
}

// no trade when nothing is below the loan, or when the loan's slots hold nothing
static void test_no_trades() {
    std::vector<llama_moe_loan::RoutedTrade> trades;
    {
        // a loan of every slot has nothing below it to trade with
        table t(8, 6, 6);
        t.lru.trade_before_lend(0, trades);
        CHECK(trades.empty());
    }
    {
        table t(8, 6, 3);
        t.lru.trade_before_lend(4, trades); // slots 4 and 5 are empty
        CHECK(trades.empty());
    }
}

// Basalt's loan_plan without its auto mode, with a slot per 64 tokens of chunk
static void test_loan_size() {
    const auto slots_for = [](int64_t c) { return c/64; };
    int64_t chunk = -1;
    // 16,384 tokens take 256 slots, and 600 - 256 leaves more than 128
    CHECK(moe_cache_lru::loan_first(chunk, 16384, 600, 128, slots_for) == 344 && chunk == 16384);
    // 300 slots: 16,384 leaves 44, 8,192 (128 slots) leaves 172
    CHECK(moe_cache_lru::loan_first(chunk, 16384, 300, 128, slots_for) == 172 && chunk == 8192);
    // a chunk off the grid halves onto it: 16,413 -> 8,192
    CHECK(moe_cache_lru::loan_first(chunk, 16413, 300, 128, slots_for) == 172 && chunk == 8192);
    // 130 slots: even 256 tokens (4 slots) leave fewer than 128
    CHECK(moe_cache_lru::loan_first(chunk, 16384, 130, 128, slots_for) == -1 && chunk == 0);

    CHECK(moe_cache_lru::slots_for_bytes(0, 100) == 0);
    CHECK(moe_cache_lru::slots_for_bytes(1, 100) == 1);
    CHECK(moe_cache_lru::slots_for_bytes(100, 100) == 1);
    CHECK(moe_cache_lru::slots_for_bytes(101, 100) == 2);
}

// Basalt's batches of a loan's return: 64 entries each, the last one short
static void test_batches() {
    CHECK(llama_moe_loan::loan_return_batch_end(0, 130) == 64);
    CHECK(llama_moe_loan::loan_return_batch_end(64, 130) == 128);
    CHECK(llama_moe_loan::loan_return_batch_end(128, 130) == 130);
}

// every slot is in exactly one class list, its links agree both ways, and the lists hold the slots not lent or retired
static bool lists_ok(const moe_cache_lru & lru) {
    int32_t n = 0;
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        int32_t p = -1;
        for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
            if (s >= lru.n_slots || lru.prev[s] != p || lru.list_of[s] != c || ++n > lru.n_slots) {
                return false;
            }
            p = s;
        }
        if (lru.tail[c] != p) {
            return false;
        }
    }
    return n == lru.n_slots - lru.n_lent - lru.n_retired;
}

// an expert the adaptive tier puts in a slot (llama-moe-cache.cpp's tier_place: the slot maps only, the table's plan()
// does not run in the tier's decode windows), so its CRF stays 0
static void tier_put(table & t, int32_t s, int32_t e) {
    CHECK(t.lru.key_of[s] < 0);
    t.lru.key_of[s] = t.lru.make_key(0, e);
    t.map[e]        = s;
    t.lru.n_filled++;
    t.lru.touch(0);
}

// a CRF below 1 is class 0: the experts the adaptive tier placed (CRF 0, whose log2 is -inf) in a loan's slots come
// back in list 0, and a tier-placed expert below a loan trades as the coldest; the card's crash (round L piece 3's
// smoke): the refill and the trade read a class list at index INT_MIN
static void test_tier_placed() {
    {
        table t(9, 8, 0);
        t.lru.crf[0] = 0.0f;
        t.lru.crf[1] = 0.3f;
        t.lru.crf[2] = 1.0f;
        t.lru.crf[3] = 3.0f;
        CHECK(t.lru.class_of(0) == 0 && t.lru.class_of(1) == 0 && t.lru.class_of(2) == 0 && t.lru.class_of(3) == 1);
        if (t.lru.class_of(0) != 0 || t.lru.class_of(1) != 0) {
            return; // the rest would index a class list out of its array
        }
    }
    {
        // experts 0..5 placed in slots 0..5, the tier puts 6 and 7 in slots 6 and 7; a loan of slots 5..7
        table t(9, 8, 6);
        tier_put(t, 6, 6);
        tier_put(t, 7, 7);
        t.lru.lend(5, 8);
        CHECK(t.lru.lent.size() == 3);
        t.lru.give_back();
        const auto back = t.lru.refill();
        // expert 5 has the CRF of its placement, 6 and 7 have none: 5 first, then 6 and 7 by key
        CHECK(back.size() == 3 && back[0].first == 5 && back[1].first == 6 && back[2].first == 7);
        CHECK(t.map[5] == 5 && t.map[6] == 6 && t.map[7] == 7);
        CHECK(t.lru.list_of[6] == 0 && t.lru.list_of[7] == 0);
        CHECK(t.lru.n_filled == 8);
        CHECK(lists_ok(t.lru));
        // the lists still give a victim
        t.select(8);
        CHECK(t.map[8] >= 0 && t.map[8] < 8);
        CHECK(t.lru.n_filled == 8);
        CHECK(lists_ok(t.lru));
    }
    {
        // the tier puts expert 6 in slot 0, experts 0..4 are placed in slots 1..5; a loan of slots 4 and 5 (experts 3
        // and 4): 4 trades with the tier's 6 (no use), 3 with 0 (the least used placed one)
        table t(8, 6, 0);
        tier_put(t, 0, 6);
        for (int32_t e = 0; e < 5; ++e) {
            CHECK(t.lru.place(t.lru.make_key(0, e), 0.01f*(e + 1)) == e + 1);
        }
        std::vector<llama_moe_loan::RoutedTrade> trades;
        t.lru.trade_before_lend(4, trades);
        CHECK(trades.size() == 2);
        if (trades.size() == 2) {
            CHECK(trades[0].hot == 4 && trades[0].cold == 6 && trades[0].from == 5 && trades[0].to == 0);
            CHECK(trades[1].hot == 3 && trades[1].cold == 0 && trades[1].from == 4 && trades[1].to == 1);
        }
        CHECK(t.map[4] == 0 && t.map[6] == 5 && t.map[3] == 1 && t.map[0] == 4);
        CHECK(t.lru.list_of[5] == 0);
        CHECK(lists_ok(t.lru));
    }
}

// the caller's routing in place of the table's CRF (the adaptive tier's routed counts and profile rank): the trades and
// the refill's order follow it. Six experts in six slots as in test_trades, but the tier routed only expert 4 (5.0)
// and expert 2 (1.0) lately: 4 trades with 3 (unrouted, the highest slot of the unrouted below), 5 (unrouted) stays;
// the loan of slots 4 and 5 then takes 3 and 5, which come back by the profile rank (5 before 3), both unrouted
static void test_tier_ranked() {
    table t(8, 6, 6);
    const std::vector<float>   use  = { 0.0f, 0.0f, 1.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f };
    const std::vector<int32_t> prof = { 7, 6, 5, 1, 4, 0, 3, 2 };
    std::vector<llama_moe_loan::RoutedTrade> trades;
    t.lru.trade_before_lend(4, trades, use.data());
    CHECK(trades.size() == 1);
    if (trades.size() == 1) {
        CHECK(trades[0].hot == 4 && trades[0].cold == 3 && trades[0].from == 4 && trades[0].to == 3);
    }
    CHECK(t.map[4] == 3 && t.map[3] == 4 && t.map[5] == 5);
    t.lru.lend(4, 6);
    CHECK(t.lru.lent.size() == 2);
    t.lru.give_back();
    const auto back = t.lru.refill(use.data(), prof.data());
    CHECK(back.size() == 2 && back[0].first == 5 && back[1].first == 3);
    CHECK(t.map[3] == 4 && t.map[5] == 5 && t.lru.n_filled == 6);
    CHECK(lists_ok(t.lru));
}

int main() {
    test_lend_refill();
    test_refill_skips();
    test_trades();
    test_no_trades();
    test_loan_size();
    test_batches();
    test_tier_placed();
    test_tier_ranked();
    if (g_failures) {
        std::fprintf(stderr, "test-moe-cache-loan: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-moe-cache-loan: all checks passed\n");
    return 0;
}
