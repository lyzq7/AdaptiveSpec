#include "../fake.hpp"
#include "adaptivespec/engine.hpp"
#include "adaptivespec/verify.hpp"
#include <gtest/gtest.h>
#include <random>
using namespace aspec;
TEST(Verify, ShiftAndBudget) {
    Fake b;
    Tokens d{7, 8, 9};
    auto v = verify(b, d, Tokens{7, 3, 9, 5}, 4);
    EXPECT_EQ(v.accepted, 1u);
    EXPECT_TRUE(v.rejected);
    EXPECT_EQ(v.next, 3);
    EXPECT_EQ(verify(b, d, Tokens{4, 8, 9, 3}, 2).accepted, 0u);
    EXPECT_EQ(verify(b, d, Tokens{7, 8, 9, 3}, 4).emitted(), 4u);
    EXPECT_FALSE(verify(b, d, Tokens{7, 8, 9, 3}, 3).next);
    EXPECT_FALSE(verify(b, Tokens{7, 256, 9}, Tokens{7, 256, 9, 3}, 4).next);
    EXPECT_EQ(verify(b, {}, Tokens{3}, 1).next, 3);
    EXPECT_THROW(verify(b, d, d, 5), std::invalid_argument);
    EXPECT_THROW(verify(b, {}, Tokens{1}, 0), std::invalid_argument);
    EXPECT_THROW(Fixed(-1), std::invalid_argument);
}
namespace {
class Always : public DraftGenerator {
  public:
    Tokens d;
    explicit Always(Tokens ids) : d(std::move(ids)) {}
    void reset() noexcept override {}
    Choices propose(View, int, int, const Control&) override { return {{d, 0}}; }
};
} // namespace
TEST(Spec, BatchCallAndEos) {
    Fake b;
    Fixed f(4);
    Always a({2, 3, 256, 4});
    b.predict = [](View h) -> Token { return h.size() == 4 ? 256 : static_cast<Token>(h.size()); };
    auto out = speculative(b, {"z", 8}, a, f);
    EXPECT_EQ(out.ids, (Tokens{1, 2, 3, 256}));
    EXPECT_EQ(out.stop, "eos");
    EXPECT_EQ(out.rounds.at(0).accepted, 3);
    EXPECT_EQ(b.widths, (std::vector<size_t>{1, 5}));
    EXPECT_EQ(out.target.calls, 2);
    EXPECT_EQ(b.past(), 0);
    EXPECT_THROW(speculative(b, {"z", 4}, a, f), std::logic_error);
    b.predict = [](View) { return 256; };
    EXPECT_TRUE(speculative(b, {"z", 9}, a, f).rounds.empty());
    b.predict = [](View h) { return h.size() == 2 ? 256 : 1; };
    EXPECT_TRUE(speculative(b, {"z", 9}, a, f).rounds[0].rejected);
}
TEST(Spec, RandomRequestsAgainstBaseline) {
    Fake b({40, 9, 2, 1});
    std::mt19937 rng(1969);
    NGram n;
    for (int i = 0; i < 200; i++) {
        Request q{std::string(rng() % 38 + 1, 'a'), 1 + int(rng() % 64)};
        Fixed f(i % 9);
        const auto ref = baseline(b, q);
        const auto r = speculative(b, q, n, f);
        ASSERT_EQ(r.ids, ref.ids);
        ASSERT_EQ(r.stop, ref.stop);
        ASSERT_EQ(r.target.calls, r.prefill_calls + static_cast<int64_t>(r.rounds.size()));
        EXPECT_EQ(b.past(), 0);
    }
    EXPECT_GT(memory_fraction(), 0);
}
