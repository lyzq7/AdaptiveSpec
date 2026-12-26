#include "adaptivespec/runtime.hpp"
#include "../fake.hpp"
#include <gtest/gtest.h>
using namespace aspec;
TEST(Runtime, InputValidation) {
    for (auto raw : {R"({"prompt":"","mode":"baseline"})", R"({"prompt":"x","max_tokens":2.3})",
                     R"({"prompt":"x","k":18446744073709551615})", R"({"prompt":"x","mode":"h"})",
                     R"({"prompt":"x","k":-1})", R"({"prompt":"x","wat":1})", "[]"})
        EXPECT_THROW(parse_task(Json::parse(raw)), std::invalid_argument) << raw;
    EXPECT_THROW(parse_task(Json::object()), Json::exception);
    EXPECT_THROW(parse_limits({{"threads", 0}}), std::invalid_argument);
    EXPECT_EQ(parse_limits({{"threads", 1}, {"context", 128}}).batch, 128);
    EXPECT_EQ(error_report(Interrupted(true))["error"], "timeout");
    EXPECT_EQ(error_report(Interrupted(false))["error"], "cancelled");
    EXPECT_EQ(error_report(std::bad_alloc())["error"], "resource");
    EXPECT_EQ(error_report(std::length_error("ctx"))["error"], "context");
    EXPECT_EQ(error_report(std::runtime_error("x"))["error"], "engine");
    EXPECT_EQ(error_report(std::invalid_argument("x"))["error"], "invalid");
}
TEST(Runtime, DeviceSamplerBounds) {
    Json limits = {{"sequences", 1}, {"gpu_layers", 99}, {"hip_argmax", true}};
    for (const auto& bad : {Json{{"hip_argmax", 1}}, Json{{"flash", true}}, Json{{"gpu_layers", 0}},
                            Json{{"sequences", 2}}}) {
        auto j = limits;
        j.update(bad);
        EXPECT_THROW(parse_limits(j), std::invalid_argument);
    }
    Fake target(parse_limits(limits));
    Runner runner(target);
    EXPECT_EQ(runner.metadata()["argmax"], "hip");
    EXPECT_THROW(runner.run(parse_task({{"prompt", "x"}, {"mode", "fixed"}, {"k", 9}})),
                 std::invalid_argument);
    EXPECT_THROW(runner.run(parse_task({{"prompt", "x"}, {"mode", "tree"}})), std::invalid_argument);
    EXPECT_EQ(target.stats().calls, 0);
}
TEST(Runtime, RoundTrip) {
    Fake b;
    Runner runner(b);
    for (auto name : {"baseline", "fixed", "hardware", "acceptance", "cost"}) {
        auto task = parse_task({{"mode", name}, {"prompt", "foo"}, {"trace", true}});
        auto j = Json::parse(serialize(runner.run(task)));
        EXPECT_EQ(j["generated"], task.request.max_tokens);
        EXPECT_EQ(j["ids"], baseline(b, task.request).ids);
        if (task.mode == "baseline" || task.mode == "fixed")
            continue;
        EXPECT_EQ(replay(j)["verified_rounds"], j["trace"].size());
        j["trace"][0]["reason"] = "changed";
        EXPECT_THROW(replay(j), std::invalid_argument);
    }
}
TEST(Runtime, RejectCorruptTrace) {
    Fake b;
    Runner r(b);
    EXPECT_THROW(parse_limits({{"flash", 0}}), std::invalid_argument);
    EXPECT_THROW(parse_task({{"prompt", "a"}, {"trace", 0}}), std::invalid_argument);
    auto j = r.run(parse_task({{"mode", "hardware"}, {"prompt", "abcd"}, {"trace", true}}));
    for (auto key :
         {"candidate", "remaining", "emitted", "accepted", "rows", "free_ratio", "draft_ms"}) {
        auto bad = j;
        bad["trace"][0][key] = -20;
        EXPECT_THROW(replay(bad), std::invalid_argument) << key;
    }
    ASSERT_GT(j["trace"].size(), 2u);
    for (auto key : {"context", "remaining", "emitted", "rows"}) {
        auto bad = j;
        auto& field = bad["trace"][1][key];
        field = field.get<int>() + 1;
        EXPECT_THROW(replay(bad), std::invalid_argument) << key;
        field = j["trace"][1][key].get<int>() + (1LL << 32);
        EXPECT_THROW(replay(bad), std::invalid_argument) << key;
    }
    auto bad = j;
    bad["trace"][1]["rejected"] = !j["trace"][1]["rejected"].get<bool>();
    EXPECT_THROW(replay(bad), std::invalid_argument);
    bad = j;
    bad["trace"].erase(1);
    EXPECT_THROW(replay(bad), std::invalid_argument);
    bad = j;
    bad["trace"].erase(bad["trace"].size() - 1);
    EXPECT_THROW(replay(bad), std::invalid_argument);
    bad = j;
    bad["runtime"]["profile"]["long_ms"].push_back(0.);
    EXPECT_THROW(replay(bad), std::invalid_argument);
    bad = j;
    for (auto key : {"kv_bytes", "weight_bytes"})
        for (const auto& val : {Json(-1), Json(1e100), Json(UINT64_MAX)}) {
            bad = j;
            bad["runtime"]["profile"][key] = val;
            EXPECT_THROW(replay(bad), std::invalid_argument);
        }
    for (const auto& val : {Json(-1), Json(b.vocab_size()), Json(0.5), Json(UINT64_MAX)}) {
        bad = j;
        bad["ids"][0] = val;
        EXPECT_THROW(replay(bad), std::invalid_argument);
    }
    bad = j;
    bad["schema"] = 3;
    EXPECT_THROW(replay(bad), std::invalid_argument);
    bad = j;
    bad["generated"] = 1;
    EXPECT_THROW(replay(bad), std::invalid_argument);
}
TEST(Runtime, ReplayStopsAndLegacySchema) {
    Fake b;
    Runner r(b);
    auto task = parse_task({{"mode", "cost"}, {"prompt", "abc"}, {"trace", true}});
    auto j = r.run(task);
    j.erase("schema");
    j.erase("gate");
    j.erase("min_match");
    for (auto& row : j["trace"])
        row.erase("candidate");
    EXPECT_EQ(replay(j)["verified_rounds"], j["trace"].size());
    b.predict = [](View) { return 256; };
    EXPECT_EQ(replay(r.run(task))["verified_rounds"], 0);
    b.predict = [](View h) { return h.size() == 4 ? 256 : 1; };
    EXPECT_EQ(replay(r.run(task))["verified_rounds"], 1);
}

TEST(Runtime, MinimumSuffixReplay) {
    Fake b;
    Runner runner(b);
    const Json seed = {{"mode", "hardware"}, {"prompt", "abcd"}, {"min_match", 3}, {"trace", true}};
    for (auto bad : {Json{{"min_match", 1}}, Json{{"min_match", 9}}, Json{{"min_match", 2.5}},
                     Json{{"mode", "fixed"}}, Json{{"gate", false}}}) {
        auto j = seed;
        j.update(bad);
        EXPECT_THROW(parse_task(j), std::invalid_argument);
    }
    const auto task = parse_task(seed);
    auto actual = runner.run(task);
    EXPECT_EQ(actual["min_match"], 3);
    EXPECT_EQ(actual["ids"], baseline(b, task.request).ids);
    EXPECT_EQ(replay(actual)["verified_rounds"], actual["trace"].size());
    for (const auto& row : actual["trace"])
        if (row["match"] == 2) {
            EXPECT_EQ(row["proposed"], 0);
        }
    auto invalid = actual;
    invalid["draft"] = "dflash2";
    EXPECT_THROW(replay(invalid), std::invalid_argument);
    invalid = actual;
    invalid["min_match"] = 0;
    EXPECT_THROW(replay(invalid), std::invalid_argument);
    NGram ext;
    Runner other(b, &ext);
    EXPECT_THROW(other.run(task), std::invalid_argument);
}
