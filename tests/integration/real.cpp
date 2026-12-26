#include "adaptivespec/engine.hpp"
#include <cstdlib>
#include <gtest/gtest.h>
#include <iostream>
using namespace aspec;
class Real : public ::testing::Test {
  protected:
    static inline std::unique_ptr<Backend> model;
    static void SetUpTestSuite() {
        const auto* env = std::getenv("ASPEC_MODEL");
        model = load_model(env ? env : "models/Qwen3-0.6B-Q8_0.gguf", {2048, 128, 4, 6});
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
