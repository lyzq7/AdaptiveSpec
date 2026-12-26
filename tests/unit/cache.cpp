#include "adaptivespec/cache.hpp"
#include "../fake.hpp"
#include "adaptivespec/engine.hpp"
#include <gtest/gtest.h>
using namespace aspec;
TEST(Cache, RollbackFallback) {
    Fake b;
    KVCache kv(b);
    Tokens prompt{1, 2, 3};
    kv.adopt_prefill(prompt, b.ingest(prompt, 0));
    EXPECT_EQ(kv.committed(), 4u);
    EXPECT_EQ(kv.computed(), 3);
    EXPECT_THROW(kv.settle(0, 0), std::logic_error);
    EXPECT_THROW(kv.stage(Tokens(32)), std::length_error);
    EXPECT_THROW(kv.adopt_path({}), std::logic_error);
    EXPECT_EQ(kv.stage(Tokens{1, 9, 9}), (Tokens{1, 2, 2, 2}));
    EXPECT_TRUE(kv.staged());
    EXPECT_EQ(kv.computed(), 7);
    EXPECT_THROW(kv.stage({}), std::logic_error);
    EXPECT_THROW(kv.rebuild(), std::logic_error);
    EXPECT_THROW(kv.truncate(2), std::out_of_range);
    EXPECT_THROW(kv.settle(4, 1), std::logic_error);
    EXPECT_THROW(kv.settle(0, -1), std::invalid_argument);
    b.allow_rm = false;
    kv.settle(1, 2);
    EXPECT_EQ(kv.rebuilds(), 1u);
    EXPECT_EQ(b.kv[0], (Tokens{1, 2, 3, 4, 1}));
    EXPECT_EQ(kv.history().back(), 2);
    EXPECT_TRUE(kv.pending());
    b.clear();
    EXPECT_THROW(kv.audit(), std::logic_error);
    kv.rebuild();
    EXPECT_EQ(kv.stage({}), Tokens{3});
    kv.settle(0, std::nullopt);
    EXPECT_FALSE(kv.pending());
    kv.truncate(0);
    EXPECT_EQ(kv.committed(), 0u);
    kv.reset();
    EXPECT_THROW(kv.adopt_prefill({}, 0), std::invalid_argument);
}
TEST(Cache, FaultLeavesCleanState) {
    Fake b;
    KVCache kv(b);
    Tokens p{3, 4};
    kv.adopt_prefill(p, b.ingest(p, 0));
    b.fail_call = 2;
    EXPECT_THROW(kv.stage({}), std::runtime_error);
    EXPECT_EQ(kv.computed(), 0);
    EXPECT_EQ(kv.committed(), 0u);
    b.fail_call = 4;
    kv.adopt_prefill(p, b.ingest(p, 0));
    EXPECT_THROW(kv.rebuild(), std::runtime_error);
    EXPECT_EQ(kv.computed(), 0);
    EXPECT_NO_THROW(baseline(b, {"ok", 2}));
}
TEST(Backend, BoundsAndProtocol) {
    Fake b;
    EXPECT_THROW(b.run({}), std::invalid_argument);
    for (auto row : std::array<Row, 5>{{{1, 0, 0}, {-1, 0}, {1, -1}, {1, 0, 16}, {1, 0, 1, false}}})
        EXPECT_THROW(b.run({&row, 1}), std::invalid_argument);
    Row wrong{2, 3};
    EXPECT_THROW(b.run({&wrong, 1}), std::logic_error);
    EXPECT_THROW(b.linear({}, 0, false), std::invalid_argument);
    EXPECT_THROW(b.ingest({}, 0), std::invalid_argument);
    b.wrong_count = true;
    EXPECT_THROW(b.ingest(Tokens{1}, 0), std::logic_error);
    b.wrong_count = false;
    b.miss_write = true;
    EXPECT_THROW(b.ingest(Tokens{1}, 0), std::logic_error);
    EXPECT_EQ(b.past(), 0);
}
TEST(Baseline, LimitsEosAndInterrupt) {
    Fake b({8, 3, 1, 1});
    EXPECT_THROW(baseline(b, {"", 1}), std::invalid_argument);
    EXPECT_THROW(baseline(b, {"p", 0}), std::invalid_argument);
    EXPECT_THROW(baseline(b, {"abcdefgh", 1}), std::length_error);
    EXPECT_THROW(baseline(b, {"x", 1}, Control{{}, Clock::now()}), Interrupted);
    std::stop_source cancel;
    b.hook = [&] { cancel.request_stop(); };
    EXPECT_THROW(baseline(b, {"abcd", 3}, Control{cancel.get_token()}), Interrupted);
    EXPECT_EQ(b.past(), 0);
    b.hook = {};
    int count = 0;
    auto r = baseline(b, {"abcde", 7, [&](Token) { ++count; }});
    EXPECT_EQ(count, 3);
    EXPECT_EQ(r.stop, "context");
    EXPECT_EQ(r.prefill_calls, 2);
    b.predict = [](View) { return 256; };
    r = baseline(b, {"a", 5});
    EXPECT_EQ(r.stop, "eos");
    EXPECT_TRUE(r.text.empty());
    EXPECT_EQ(r.tpot_ms(), 0.);
    EXPECT_THROW(baseline(b, {"a", 2, [](Token) { throw std::runtime_error("client gone"); }}),
                 std::runtime_error);
    EXPECT_EQ(b.past(), 0);
}
