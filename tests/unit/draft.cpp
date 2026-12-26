#include "adaptivespec/draft.hpp"
#include <gtest/gtest.h>
#include <random>
using namespace aspec;

TEST(Draft, MultiCandidate) {
    for (bool indexed : {false, true}) {
        NGram n(indexed);
        EXPECT_TRUE(n.propose(Tokens{1, 2, 3}, 4, 3).empty());
        n.reset();
        const Tokens h{7, 1, 2, 3, 4, 8, 1, 2, 5, 6, 9, 1, 2, 5, 6, 7, 1, 2};
        auto choices = n.propose(h, 2, 4);
        ASSERT_EQ(choices.size(), 2u);
        EXPECT_EQ(choices[0], (Candidate{{3, 4}, 3}));
        EXPECT_EQ(choices[1], (Candidate{{5, 6}, 2}));
        EXPECT_EQ(n.propose(h, 2, 1).size(), 1u);
        EXPECT_TRUE(n.propose(h, 0, 1).empty());
        if (indexed) {
            EXPECT_THROW(n.propose(Tokens{1, 2, 3}, 2, 1), std::logic_error);
        }
        n.reset();
        EXPECT_EQ(n.indexed_pairs(), 0u);
        EXPECT_EQ(n.propose(Tokens{1, 1, 1}, 4, 1).front().ids.size(), 1u);
        EXPECT_THROW(n.propose({}, -1, 1), std::invalid_argument);
        EXPECT_THROW(n.propose({}, 2, 0), std::invalid_argument);
    }
    EXPECT_THROW(NGram(true, 1), std::invalid_argument);
}
TEST(Draft, RandomDifferential) {
    std::mt19937 rng(725);
    for (int alphabet : {1, 2, 7, 10000}) {
        for (int order : {2, 4, 8, 12}) {
            NGram ref(false, order), fast(true, order), map(NGramIndex::Map, order);
            Tokens h;
            for (int i = 0; i < 500; i++) {
                h.push_back(static_cast<int>(rng() % alphabet));
                int k = 1 + static_cast<int>(rng() % 8), w = 1 + static_cast<int>(rng() % 4);
                auto scanned = ref.propose(h, k, w);
                EXPECT_EQ(scanned, map.propose(h, k, w));
                EXPECT_EQ(scanned, fast.propose(h, k, w)) << "i=" << i << " alphabet=" << alphabet;
            }
            EXPECT_EQ(fast.indexed_pairs(), h.size() - 2);
        }
    }
}
