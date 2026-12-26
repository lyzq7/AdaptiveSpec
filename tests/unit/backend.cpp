#include "adaptivespec/backend.hpp"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
using namespace aspec;
TEST(Greedy, StableAndFinite) {
    EXPECT_EQ(greedy(std::array{-1.f, 3.f, 3.f, -INFINITY}), 1);
    EXPECT_THROW(greedy({}), std::invalid_argument);
    EXPECT_THROW(greedy(std::array{1.f, NAN}), std::runtime_error);
    EXPECT_THROW(greedy(std::array{-INFINITY}), std::runtime_error);
    EXPECT_THROW(greedy(std::array{INFINITY}), std::runtime_error);
}
TEST(Limits, Validate) {
    Limits l;
    EXPECT_NO_THROW(l.validate());
    l.threads = 0;
    EXPECT_THROW(l.validate(), std::invalid_argument);
    l.threads = 1;
    l.batch = 4000;
    EXPECT_THROW(l.validate(), std::invalid_argument);
    l.batch = 128;
    l.sequences = 17;
    EXPECT_THROW(l.validate(), std::invalid_argument);
}
