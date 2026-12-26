#include "adaptivespec/engine.hpp"
#include <algorithm>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iostream>
using namespace aspec;
class Real : public ::testing::Test {
  protected:
    static inline std::unique_ptr<Backend> model;
    static void SetUpTestSuite() {
        const auto* env = std::getenv("ASPEC_MODEL");
        model = load_model(env ? env : "models/Qwen3-0.6B-Q8_0.gguf",
                           {2048, 128, 4, 6, std::getenv("ASPEC_TEST_GPU") ? 99 : 0,
                            bool(std::getenv("ASPEC_TEST_FLASH"))});
    }
    static void TearDownTestSuite() { model.reset(); }
    void SetUp() override { model->clear(); }
};
TEST_F(Real, Tokenizer) {
    for (auto text :
         {"Hello world!", "前缀：你好，世界🌍", "void f(){\n    return;\n}", "<|im_end|>"}) {
        std::string out;
        for (auto id : model->tokenize(text))
            out += model->piece(id);
        EXPECT_EQ(out, text);
    }
    EXPECT_GT(model->weights_bytes(), 500000000u);
    EXPECT_EQ(model->kv_bytes_per_token(), 114688u);
    EXPECT_THROW(model->tokenize(""), std::invalid_argument);
    EXPECT_THROW(model->piece(-1), std::out_of_range);
}
TEST_F(Real, IndependentGreedy) {
    const auto a = baseline(*model, {"The capital of France is", 12});
    std::cout << a.text << " | TTFT " << a.ttft_ms << " ms, TPOT " << a.tpot_ms() << " ms\n";
    EXPECT_FALSE(a.ids.empty());
    EXPECT_EQ(model->past(), 0);
    EXPECT_EQ(a.target.calls, a.prefill_calls + static_cast<int64_t>(a.ids.size()) - 1);
    EXPECT_GT(a.tps(), 0);
    const auto b = baseline(*model, {"请介绍中国长城。", 6});
    EXPECT_NE(a.ids, b.ids);
    EXPECT_EQ(baseline(*model, {"The capital of France is", 12}).ids, a.ids);
}
TEST_F(Real, RecomputeVsIncremental) {
    for (auto text : {"The following integers: 1, 2, 3,", "今天我们要用 C++ 实现一个"}) {
        const auto cached = baseline(*model, {text, 10});
        auto prefix = model->tokenize(text);
        for (auto token : cached.ids) {
            model->clear();
            ASSERT_EQ(model->ingest(prefix, 0), token) << "prefix length " << prefix.size();
            prefix.push_back(token);
        }
        model->clear();
    }
}

#include "adaptivespec/cache.hpp"
TEST_F(Real, ManyRollbacksAndRebuild) {
    const auto ref = baseline(*model, {"A sequence of prime numbers: 2, 3, 5,", 22});
    ASSERT_GE(ref.ids.size(), 9u);
    auto p = model->tokenize("A sequence of prime numbers: 2, 3, 5,");
    KVCache cache(*model);
    cache.adopt_prefill(p, model->ingest(p, 0));
    size_t i = 1;
    for (int cycle = 0; i < ref.ids.size(); ++cycle) {
        const size_t n = std::min<size_t>(cycle % 4, ref.ids.size() - i - 1);
        Tokens draft(ref.ids.begin() + i, ref.ids.begin() + i + n);
        draft.push_back((ref.ids[i + n] + 1) % model->vocab_size());
        draft.push_back(1);
        auto rows = cache.stage(draft);
        for (size_t j = 0; j <= n; j++)
            ASSERT_EQ(rows[j], ref.ids[i + j]) << cycle << " / " << j;
        cache.settle(n, rows[n]);
        i += n + 1;
        ASSERT_EQ(cache.committed(), p.size() + i);
        ASSERT_EQ(cache.computed() + 1, static_cast<int>(cache.committed()));
        if (cycle % 3 == 1)
            cache.rebuild();
    }
    EXPECT_EQ(cache.committed(), p.size() + ref.ids.size());
    cache.truncate(p.size());
    cache.reset();
    EXPECT_EQ(model->past(), 0);
}
TEST_F(Real, FixedMatchesAndBatches) {
    NGram draft;
    bool multi = false, accepted = false, rejected = false;
    for (auto input : {"int value = 1;\nint value = 2;\nint value = 3;\nint value =",
                       "一二三四五，一二三四五，一二三四五，一二",
                       "The capital of France is Paris. The capital of France is",
                       "a b c d e f g h i j k l m n o p q r s t\na b c d e f g h i j k l m"}) {
        const auto ref = baseline(*model, {input, 28});
        for (int k : {2, 4, 8}) {
            Fixed f(k);
            auto r = speculative(*model, {input, 28}, draft, f);
            EXPECT_EQ(r.ids, ref.ids) << input << " k=" << k;
            EXPECT_EQ(r.stop, ref.stop);
            EXPECT_EQ(r.target.calls, r.prefill_calls + static_cast<int64_t>(r.rounds.size()));
            int sum = 0;
            for (auto& step : r.rounds) {
                multi |= step.rows >= 3;
                accepted |= step.accepted > 0;
                rejected |= step.rejected;
                sum += step.rows;
            }
            EXPECT_EQ(r.target.rows, r.prompt_tokens + sum);
        }
    }
    EXPECT_TRUE(multi);
    EXPECT_TRUE(accepted);
    EXPECT_TRUE(rejected);
}
#include "adaptivespec/adaptive.hpp"
TEST_F(Real, AdaptivePolicy) {
    auto p = calibrate(*model, 3);
    for (auto v : {p.short_ms, p.long_ms}) {
        std::cout << "ms: ";
        for (auto ms : v)
            std::cout << ms << ' ';
        std::cout << std::endl;
    }
    NGram d;
    Request req{"foo bar baz foo bar baz foo bar baz foo bar baz", 48};
    auto ref = baseline(*model, req);
    for (auto s : {Strategy::Acceptance, Strategy::Cost, Strategy::Hardware}) {
        Adaptive policy(s, p);
        auto actual = speculative(*model, req, d, policy);
        EXPECT_EQ(actual.ids, ref.ids);
        EXPECT_EQ(actual.stop, ref.stop);
        Adaptive replay(s, p);
        bool switched = false;
        int first = actual.rounds.at(0).requested;
        for (auto& r : actual.rounds) {
            auto action = replay.decide({r.context, r.remaining, r.free_ratio});
            EXPECT_EQ(action.k, r.requested);
            EXPECT_EQ(action.reason, r.reason);
            switched |= r.requested != first;
            replay.observe(r);
        }
        EXPECT_TRUE(switched);
    }
}
#include "adaptivespec/tree.hpp"
TEST_F(Real, BranchMask) {
    const auto prompt = model->tokenize("The world is full of surprises and");
    Choices paths{{{1, 200, 4}}, {{1, 100, 5}}, {{33, 200, 4}}};
    std::vector<Tokens> original;
    for (int trial = 0; trial < 2; trial++) {
        if (trial)
            paths[1].ids[1] = 400;
        model->clear();
        Token first = model->ingest(prompt, 0);
        TokenTree tree(first, model->past(), paths);
        auto before = model->stats();
        auto p = evaluate_tree(*model, tree);
        EXPECT_EQ(model->stats().calls - before.calls, 1);
        keep_branch(*model, 1);
        ASSERT_EQ(model->past(), static_cast<int>(prompt.size() + 4));
        auto after = model->linear(Tokens{11}, model->past(), true);
        for (size_t s = 0; s < paths.size(); s++) {
            Tokens parallel;
            for (auto i : tree.paths[s])
                parallel.push_back(p[i]);
            model->clear();
            model->ingest(prompt, 0);
            Tokens input{first};
            input.insert(input.end(), paths[s].ids.begin(), paths[s].ids.end());
            auto seq = model->linear(input, model->past(), true);
            EXPECT_EQ(parallel, seq) << "path=" << s;
            if (s == 1) {
                EXPECT_EQ(after, model->linear(Tokens{11}, model->past(), true));
            }
            if (!trial)
                original.push_back(parallel);
            else if (s != 1) {
                EXPECT_EQ(original[s], parallel);
            } else {
                EXPECT_NE(original[s], parallel);
            }
        }
    }
}
TEST_F(Real, TreeDecode) {
    NGram draft;
    Fixed f(4);
    Request req{"The color is red. The color is blue. The color is green. The color", 32};
    auto r = speculative(*model, req, draft, f, {}, 4);
    EXPECT_EQ(r.ids, baseline(*model, req).ids);
    EXPECT_TRUE(std::ranges::any_of(r.rounds, [](const Round& s) { return s.rows > 1 + s.proposed; }));
}

#include "adaptivespec/batching.hpp"
TEST_F(Real, ContinuousAndPrefix) {
    std::vector<Request> jobs{{"This is the start of a message about cache coherence:", 9},
                              {"This is the start of a message about memory:", 7},
                              {"This is the start of a message about memory:", 7},
                              {"请用中文回答这个问题：太阳", 11},
                              {"Another independent request.", 5}};
    std::vector<Arrival> arrivals;
    std::vector<Tokens> refs;
    for (size_t i = 0; i < jobs.size(); ++i) {
        arrivals.push_back({jobs[i], static_cast<int>(i)});
        refs.push_back(baseline(*model, jobs[i]).ids);
    }
    auto batched = continuous(*model, arrivals, {3, 4, model->kv_bytes_per_token() * 128});
    auto cached = prefix_series(*model, jobs);
    EXPECT_GT(batched.mixed_steps, 0);
    EXPECT_GT(batched.shared_steps, 0);
    EXPECT_GT(batched.joined, 0);
    EXPECT_LE(batched.peak_computed, 128);
    EXPECT_EQ(cached.sequences[2].reused, cached.sequences[2].prompt_tokens - 1);
    EXPECT_GT(cached.sequences[1].reused, 5);
    EXPECT_EQ(cached.sequences[3].reused, 0);
    for (size_t i = 0; i < jobs.size(); ++i) {
        EXPECT_EQ(batched.sequences[i].ids, refs[i]) << i;
        EXPECT_EQ(cached.sequences[i].ids, refs[i]) << i;
    }
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(model->past(i), 0);
}
TEST_F(Real, ContextLimitAndRecovery) {
    std::string long_text;
    while (model->tokenize(long_text + " x").size() + 32 < 2048)
        long_text += std::string(" x x x x x x x x x x x x x x x x");
    auto n = model->tokenize(long_text).size();
    ASSERT_GT(n, 1950u);
    ASSERT_LT(n, 2048u);
    Request req{long_text, 128};
    auto ref = baseline(*model, req);
    NGram draft;
    Fixed k(8);
    auto actual = speculative(*model, req, draft, k);
    EXPECT_EQ(actual.stop, ref.stop);
    EXPECT_EQ(actual.ids, ref.ids);
    EXPECT_GT(actual.prefill_calls, 10);
    EXPECT_TRUE(actual.stop == "eos" || actual.stop == "context");
    if (actual.stop == "context") {
        EXPECT_EQ(n + actual.ids.size(), 2048u);
    }
    EXPECT_THROW(baseline(*model, {long_text + long_text, 1}), std::length_error);
    EXPECT_EQ(model->past(), 0);
    EXPECT_EQ(baseline(*model, {"Good morning", 1}).ids.size(), 1u);
}
