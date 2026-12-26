#include "adaptivespec/learned.hpp"
#include <gtest/gtest.h>
using namespace aspec;
TEST(Lattice, ConditionalAndAlternatives) {
    // 第一步 10 略胜 11，第二步取决于第一步的候选下标。全局平铺 argmax 会选错。
    std::vector<float> x{0, 0, 0, 0, 0, 0, 10, 11, 2, 1.9F, 2, 0, 20, 21, 3, 0, 0, 8};
    auto out = walk_lattice(x, 6, 2, 2, 3, 99);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].ids, (Tokens{10, 20}));
    EXPECT_EQ(out[1].ids, (Tokens{11, 21}));
    EXPECT_EQ(out[2].ids, (Tokens{10, 21}));
    EXPECT_EQ(walk_lattice(x, 6, 2, 2, 1, 99).size(), 1u);
    EXPECT_THROW(walk_lattice(x, 5, 2, 2, 1, 99), std::invalid_argument);
    EXPECT_THROW(walk_lattice(x, 6, 2, 3, 1, 99), std::invalid_argument);
    x[6] = 0.5;
    EXPECT_THROW(walk_lattice(x, 6, 2, 2, 1, 99), std::runtime_error);
}
