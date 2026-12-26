#include "adaptivespec/learned.hpp"
#include "adaptivespec/engine.hpp"
#include <array>
#include <cstdlib>
#include <gtest/gtest.h>
using namespace aspec;
namespace {
Limits limits() {
    return {512, 32, 4, 6, std::getenv("ASPEC_TEST_GPU") ? 99 : 0};
}
constexpr auto target = "models/Qwen3-1.7B-Q8_0.gguf";
constexpr auto small = "models/Qwen3-0.6B-Q8_0.gguf";
constexpr auto selector = "models/qwen3-17b-dflash2-q4mix-d2t64k-hQ4_0.gguf";
} // namespace
TEST(Learned, RejectWrongPair) {
    auto b = load_model(small, limits());
    EXPECT_THROW(dflash2_model(*b, selector), std::invalid_argument);
}
TEST(Learned, FeatureInjectionAndRollback) {
    auto b = load_model(target, limits());
    auto df = dflash2_model(*b, selector);
    Request req{"abc def ghi abc def ghi abc def ghi abc def ghi abc def ghi abc def ghi abc def ghi "
                "abc def ghi abc def ghi abc def ghi abc def ghi abc def ghi",
                18};
    const auto ref = baseline(*b, req);
    EXPECT_GT(ref.prefill_calls, 1);
    Fixed p(7);
    for (int width : {1, 3, 1}) {
        auto actual = speculative(*b, req, *df, p, {}, width);
        ASSERT_EQ(ref.ids, actual.ids);
        EXPECT_EQ(ref.stop, actual.stop);
        EXPECT_EQ(b->past(), 0);
        EXPECT_EQ(actual.target.calls,
                  actual.prefill_calls + static_cast<int64_t>(actual.rounds.size()));
        if (width > 1) {
            EXPECT_GT(actual.rounds.at(0).rows, 8);
        }
    }
    std::stop_source src;
    req.emit = [&](Token) { src.request_stop(); };
    EXPECT_THROW(speculative(*b, req, *df, p, Control{src.get_token()}), Interrupted);
    EXPECT_EQ(b->past(), 0);
    req.emit = {};
    EXPECT_EQ(speculative(*b, req, *df, p).ids, ref.ids);
}
TEST(Learned, OnlyFreshFeatureRows) {
    auto b = load_model(target, limits());
    auto df = dflash2_model(*b, selector);
    const std::array<size_t, 2> valid{0, 1}, overflow{0, 2}, duplicate{0, 0};
    df->begin();
    EXPECT_THROW(df->consume(0, valid, {}), std::logic_error);
    Token first = b->ingest(Tokens{1, 2}, 0);
    EXPECT_THROW(df->consume(1, valid, {}), std::logic_error);
    EXPECT_THROW(df->consume(0, overflow, {}), std::out_of_range);
    EXPECT_THROW(df->consume(0, duplicate, {}), std::out_of_range);
    ASSERT_NO_THROW(df->consume(0, valid, {}));
    EXPECT_THROW(df->consume(2, valid, {}), std::logic_error);
    EXPECT_THROW(df->propose(Tokens{1, 2, first}, -1, 1), std::invalid_argument);
    EXPECT_FALSE(df->propose(Tokens{1, 2, first}, 3, 1).empty());
    df->reset();
    b->clear();
    df->begin();
    b->ingest(Tokens{3}, 0);
    b->ingest(Tokens{4}, 1);
    EXPECT_THROW(df->consume(0, valid, {}), std::logic_error);
}
TEST(Learned, Auxiliary) {
    auto b = load_model(target, limits());
    auto aux = auxiliary_model(*b, small);
    Request req{"The compiler generates code for", 18};
    Fixed p(3);
    EXPECT_EQ(speculative(*b, req, *aux, p).ids, baseline(*b, req).ids);
    EXPECT_THROW(speculative(*b, req, *aux, p, {}, 2), std::invalid_argument);
}
