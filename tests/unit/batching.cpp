#include "adaptivespec/batching.hpp"
#include "../fake.hpp"
#include <gtest/gtest.h>
#include <random>
using namespace aspec;
namespace {
void compare(Fake& b, const BatchResult& result, const std::vector<Arrival>& work) {
    ASSERT_EQ(result.sequences.size(), work.size());
    for (size_t i = 0; i < work.size(); ++i) {
        auto ref = baseline(b, work[i].request);
        auto& s = result.sequences[i];
        EXPECT_EQ(s.stop, ref.stop);
        EXPECT_EQ(s.ids, ref.ids);
        EXPECT_GE(s.first_step, work[i].arrival);
        EXPECT_GE(s.last_step, s.first_step);
    }
}
} // namespace
TEST(Batching, JoinLeaveAndSlotReuse) {
    Fake b;
    std::vector<Arrival> inputs{{{"abcdefgh", 9}, 1},
                                {{"x", 4}, 2},
                                {{"new user", 5}, 2},
                                {{"short", 2}, 4},
                                {{"final", 1}, 35}};
    auto r = continuous(b, inputs, {2, 2});
    EXPECT_EQ(r.max_live, 2);
    EXPECT_GE(r.joined, 2);
    EXPECT_GT(r.mixed_steps, 0);
    EXPECT_GT(r.shared_steps, 0);
    EXPECT_GT(r.sequences[2].first_step, r.sequences[1].last_step);
    EXPECT_LE(r.peak_computed, r.peak_reserved);
    compare(b, r, inputs);
    EXPECT_EQ(b.past(), 0);
    EXPECT_EQ(b.past(1), 0);
}
TEST(Batching, KvAdmission) {
    Fake b;
    std::vector<Arrival> inputs{{{"abcd", 5}}, {{"xyzw", 5}}};
    EXPECT_THROW(continuous(b, inputs, {2, 3, 10}), std::invalid_argument);
    b.kv_size = 1024;
    EXPECT_THROW(continuous(b, inputs, {2, 3, 8191}), std::length_error);
    auto single = continuous(b, inputs, {2, 3, 8192});
    EXPECT_EQ(single.max_live, 1);
    EXPECT_EQ(single.peak_reserved, 8);
    compare(b, single, inputs);
    auto both = continuous(b, inputs, {2, 3, 16384});
    EXPECT_EQ(both.max_live, 2);
    EXPECT_EQ(both.peak_reserved, 16);
    EXPECT_EQ(both.work.calls * 2, single.work.calls);
    EXPECT_EQ(both.work.rows, single.work.rows);
    compare(b, both, inputs);
}
TEST(Batching, IsolationFuzz) {
    Fake b({52, 10, 4, 1});
    b.predict = [](View ids) -> Token {
        unsigned s = 75;
        for (auto x : ids)
            s = (s * 31 + x) % 257;
        return static_cast<int>(s);
    };
    std::mt19937 rng(461);
    for (int trial = 0; trial < 150; trial++) {
        std::vector<Arrival> inputs;
        for (int i = 0; i < 9; i++)
            inputs.push_back(
                {{std::string(1 + rng() % 40, char(65 + rng() % 26)), int(1 + rng() % 24)}, i / 2});
        auto r = continuous(b, inputs, {int(1 + rng() % 4), int(1 + rng() % 10)});
        EXPECT_LE(r.peak_reserved, 52);
        compare(b, r, inputs);
    }
}
TEST(Batching, RejectAndCleanOnFault) {
    Fake b;
    std::vector<Arrival> inputs{{{"u", 5}, 2}, {{"v", 6}, 1}};
    EXPECT_THROW(continuous(b, inputs), std::invalid_argument);
    inputs[0].arrival = 0;
    EXPECT_THROW(continuous(b, inputs, {9, 1}), std::invalid_argument);
    EXPECT_THROW(continuous(b, inputs, {1, 0}), std::invalid_argument);
    b.allow_rm = false;
    EXPECT_THROW(continuous(b, inputs), std::runtime_error);
    EXPECT_EQ(b.past(1), 0);
    b.allow_rm = true;
    std::stop_source stop;
    inputs[1].request.emit = [&](Token) { stop.request_stop(); };
    EXPECT_THROW(continuous(b, inputs, {2, 1}, Control{stop.get_token()}), Interrupted);
    EXPECT_EQ(b.past(), 0);
    EXPECT_EQ(b.past(1), 0);
    inputs[1].request.emit = {};
    inputs[1].request.prompt = "";
    EXPECT_THROW(continuous(b, inputs), std::invalid_argument);
    EXPECT_EQ(b.past(), 0);
    inputs[1].request.prompt = std::string(128, 'a');
    EXPECT_THROW(continuous(b, inputs), std::length_error);
    EXPECT_EQ(continuous(b, {}).work.calls, 0);
}
TEST(Batching, PrefixOverlapAndUnavailability) {
    Fake b;
    std::vector<Request> requests{{"abc", 5}, {"abc", 5},   {"abcz", 2},
                                  {"abc", 1}, {"other", 4}, {"other", 5}};
    auto r = prefix_series(b, requests);
    std::vector<int> kept;
    for (size_t i = 0; i < requests.size(); i++) {
        EXPECT_EQ(r.sequences[i].ids, baseline(b, requests[i]).ids);
        kept.push_back(r.sequences[i].reused);
    }
    EXPECT_EQ(kept, (std::vector<int>{0, 2, 3, 2, 0, 4}));
    b.allow_rm = false;
    auto full = prefix_series(b, requests);
    EXPECT_EQ(full.work.rows - r.work.rows, 11);
    for (size_t i = 0; i < requests.size(); i++) {
        EXPECT_EQ(full.sequences[i].ids, r.sequences[i].ids);
        EXPECT_EQ(full.sequences[i].reused, 0);
    }
    EXPECT_EQ(b.past(), 0);
}
