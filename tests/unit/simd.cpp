#include "adaptivespec/backend.hpp"
#include <gtest/gtest.h>
#include <random>
using namespace aspec;
TEST(Greedy, RandomTailAndTies) {
    std::mt19937 rng(599);
    std::vector<float> data(151938);
    for (int rep = 0; rep < 2500; rep++) {
        const size_t n = (rep < 128 ? rep + 1 : rep % 100 == 0 ? 151936 : 1 + rng() % 5000);
        std::span<float> scores(data.data() + rep % 2, n);
        for (auto& v : scores)
            v = static_cast<int>(rng() % 64) - 40;
        if (rep % 3 == 0)
            scores.back() = 100;
        ASSERT_EQ(greedy(scores), greedy_scalar(scores)) << rep;
    }
    for (int i = 1; i < 95; ++i) {
        std::vector<float> s(96, -INFINITY);
        s[i - 1] = 0.f;
        s[i] = -0.f;
        EXPECT_EQ(greedy(s), i - 1);
        for (float v : {NAN, INFINITY}) {
            s[i] = v;
            EXPECT_THROW(greedy(s), std::runtime_error);
            EXPECT_THROW(greedy_scalar(s), std::runtime_error);
        }
    }
    EXPECT_THROW(greedy(std::vector<float>(151936, -INFINITY)), std::runtime_error);
}
