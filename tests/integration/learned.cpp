#include "adaptivespec/learned.hpp"
#include "adaptivespec/engine.hpp"
#include <gtest/gtest.h>
using namespace aspec;
namespace {
constexpr auto target = "models/Qwen3-1.7B-Q8_0.gguf";
constexpr auto small = "models/Qwen3-0.6B-Q8_0.gguf";
constexpr auto selector = "models/qwen3-17b-dflash2-q4mix-d2t64k-hQ4_0.gguf";
} // namespace
TEST(Learned, RejectWrongPair) {
    auto b = load_model(small, {512, 32, 4, 6});
    EXPECT_THROW(dflash2_model(*b, selector), std::invalid_argument);
}
TEST(Learned, FeatureInjectionAndRollback) {
    auto b = load_model(target, {512, 32, 4, 6});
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
        if (width > 1)
            EXPECT_GT(actual.rounds.at(0).rows, 8);
    }
    std::stop_source src;
    req.emit = [&](Token) { src.request_stop(); };
    EXPECT_THROW(speculative(*b, req, *df, p, Control{src.get_token()}), Interrupted);
    EXPECT_EQ(b->past(), 0);
    req.emit = {};
    EXPECT_EQ(speculative(*b, req, *df, p).ids, ref.ids);
}
TEST(Learned, Auxiliary) {
    auto b = load_model(target, {512, 32, 4, 6});
    auto aux = auxiliary_model(*b, small);
    Request req{"The compiler generates code for", 18};
    Fixed p(3);
    EXPECT_EQ(speculative(*b, req, *aux, p).ids, baseline(*b, req).ids);
    EXPECT_THROW(speculative(*b, req, *aux, p, {}, 2), std::invalid_argument);
}
