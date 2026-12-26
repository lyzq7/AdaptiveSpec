#include "../fake.hpp"
#include "adaptivespec/adaptive.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <set>
using namespace aspec;
namespace {
Profile test_profile() {
    return {16, 512, 6, 0, {10, 11, 13, 15}, {12, 28, 48, 80}};
}
Round sample(int k, int accepted, double wall) {
    Round r;
    r.context = 32;
    r.requested = r.proposed = k;
    r.accepted = accepted;
    r.emitted = 1 + accepted;
    r.wall_ms = wall;
    r.verify_ms = wall - .1;
    r.rollback_ms = .05;
    r.draft_ms = .05;
    return r;
}
} // namespace
TEST(Policy, PressureAndRecovery) {
    Adaptive policy(Strategy::Hardware, test_profile());
    EXPECT_NE(policy.decide({16, 100, .9}).k, 0);
    EXPECT_EQ(policy.decide({16, 100, .01}).reason, "pressure");
    for (int i = 0; i < 5; i++) {
        EXPECT_EQ(policy.decide({16, 100, .8}).k, 0);
        policy.observe(sample(0, 0, 10));
    }
    EXPECT_EQ(policy.decide({16, 100, .8}).reason, "recover");
    EXPECT_EQ(policy.decide({16, 1, .8}).reason, "budget");
}
TEST(Policy, MeasuredContextAndMemory) {
    auto profile = test_profile();
    Adaptive short_seq(Strategy::Hardware, profile), long_seq(Strategy::Hardware, profile);
    EXPECT_GT(short_seq.decide({16, 30, -1}).k, 0);
    EXPECT_EQ(long_seq.decide({5000, 30, -1}).k, 0);
    EXPECT_LE(Adaptive(Strategy::Hardware, profile).decide({16, 100, .09}).k, 2);
    EXPECT_THROW(Adaptive(Strategy::Hardware), std::invalid_argument);
    EXPECT_THROW(Adaptive(Strategy::Cost, {}, Tuning{0, 0, 0}), std::invalid_argument);
    profile.short_ms[2] = -1;
    EXPECT_THROW(profile.validate(), std::invalid_argument);
}
TEST(Policy, SlowsDownThenRecovers) {
    for (auto strategy : {Strategy::Acceptance, Strategy::Cost, Strategy::Hardware}) {
        Adaptive policy(strategy, test_profile());
        bool cooldown = false, recovered = false, explored = false;
        std::set<int> visited;
        for (int i = 0; i < 100; i++) {
            auto action = policy.decide({50, 100, .7});
            visited.insert(action.k);
            cooldown |= action.reason == "cooldown";
            recovered |= action.reason == "recover";
            explored |= action.reason == "explore";
            if (i < 16)
                policy.observe(sample(action.k, 0, action.k ? 24 : 10));
            else
                policy.observe(sample(action.k, action.k, action.k ? 15 : 10));
        }
        EXPECT_TRUE(cooldown);
        EXPECT_TRUE(recovered);
        EXPECT_TRUE(explored);
        EXPECT_EQ(visited.size(), 4u);
        EXPECT_THROW(policy.observe(sample(2, 3, 3)), std::invalid_argument);
        EXPECT_THROW(policy.observe(sample(3, 2, 3)), std::invalid_argument);
    }
}
TEST(Policy, TrueEndToEndCostWins) {
    Adaptive p(Strategy::Cost);
    int choices = 0;
    for (int i = 0; i < 90; i++) {
        const auto a = p.decide({100, 100, -1});
        auto r = sample(a.k, a.k, 10);
        if (a.k > 2) {
            r.draft_ms = 80;
            r.wall_ms = 90;
        }
        if (i >= 40 && a.k == 2)
            choices++;
        p.observe(r);
    }
    EXPECT_GT(choices, 30);
}
TEST(Policy, Calibration) {
    Fake b;
    auto profile = calibrate(b, 1);
    EXPECT_EQ(b.past(), 0);
    EXPECT_NO_THROW(profile.validate());
    EXPECT_THROW(calibrate(b, 0), std::invalid_argument);
    b.allow_rm = false;
    EXPECT_THROW(calibrate(b, 1), std::runtime_error);
    EXPECT_EQ(b.past(), 0);
}
TEST(Policy, CandidateValueUsesConditionalPrefix) {
    const Profile p{16, 512, 6, 0, {10, 14, 19, 27}, {13, 21, 38, 55}};
    Adaptive policy(Strategy::Hardware, p);
    Round r = sample(8, 0, 27);
    r.candidate = 8;
    r.context = 16;
    EXPECT_EQ(policy.limit(r), 8);
    r.match = 8;
    EXPECT_EQ(policy.limit(r), 8);
    r.match = 2;
    EXPECT_EQ(policy.limit(r), 2);
    r.rejected = true;
    for (int i = 0; i < 10; i++)
        policy.observe(r);
    EXPECT_EQ(policy.limit(r), 0);
    r.reason = "recover";
    EXPECT_EQ(policy.limit(r), 2);
    r.reason = "calibrated";
    r.match = 8;
    EXPECT_EQ(policy.limit(r), 8);
    Tuning no_gate;
    no_gate.gate = false;
    EXPECT_EQ(Adaptive(Strategy::Hardware, p, no_gate).limit(r), 8);
    r.wall_ms = INFINITY;
    EXPECT_THROW(policy.observe(r), std::invalid_argument);
}
TEST(Policy, MemoryLimitAlsoAppliesDuringExploration) {
    Adaptive p(Strategy::Hardware, test_profile());
    for (int i = 0; i < 80; i++) {
        auto d = p.decide({16, 100, .1});
        ASSERT_LE(d.k, 2);
        p.observe(sample(d.k, d.k, 10));
    }
}

TEST(Policy, OptionalMinimumSuffixIsStrict) {
    Tuning tuning;
    tuning.min_match = 3;
    const Profile profile{16, 512, 6, 0, {10, 14, 19, 27}, {13, 21, 38, 55}};
    Adaptive optional(Strategy::Hardware, profile, tuning), normal(Strategy::Hardware, profile);
    Round r = sample(4, 0, 18);
    r.reason = "explore";
    r.candidate = 4;
    r.match = 2;
    EXPECT_GT(normal.limit(r), 0);
    EXPECT_EQ(optional.limit(r), 0);
    r.match = 3;
    EXPECT_EQ(optional.limit(r), normal.limit(r));
    EXPECT_GT(optional.limit(r), 0);
    EXPECT_THROW(Adaptive(Strategy::Acceptance, {}, tuning), std::invalid_argument);
    tuning.min_match = 9;
    EXPECT_THROW(Adaptive(Strategy::Hardware, profile, tuning), std::invalid_argument);
}
