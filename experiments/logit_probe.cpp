#include "../src/backend/native.hpp"
#include "adaptivespec/tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
using namespace aspec;
namespace {
// 数值诊断专用，拷出一行 [V] 比较所有元素，避免只看 top-1 把潜在误差遗漏。
// 首次前向完成后再拷，指针在下一次 process 之后失效。此程序不进入速度对照。
using Scores = std::vector<float>;
Scores copy_row(Backend& b, int index) {
    const float* p = llama_get_logits_ith(native(b), index);
    if (!p)
        throw std::runtime_error("logit row unavailable");
    return {p, p + b.vocab_size()};
}
void report(const char* mode, int prefix, int width, int row, const Scores& ref, const Scores& actual) {
    double max_err = 0, square = 0;
    int changed = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::abs(double(ref[i]) - actual[i]);
        if (!std::isfinite(d))
            throw std::runtime_error("non-finite logit");
        max_err = std::max(max_err, d);
        changed += d != 0;
        square += d * d;
    }
    Token a = greedy(ref), b = greedy(actual);
    std::cout << mode << ',' << prefix << ',' << width << ',' << row << ',' << changed << ',' << max_err
              << ',' << std::sqrt(square / ref.size()) << ',' << a << ',' << b << ',' << ref[a] - ref[b]
              << ',' << actual[b] - actual[a] << '\n';
}
} // namespace
int main() {
    std::cout << std::scientific << std::setprecision(9);
    auto engine = load_model("models/Qwen3-0.6B-Q8_0.gguf",
                             {2048, 256, 4, 6, std::getenv("ASPEC_TEST_GPU") ? 99 : 0,
                              bool(std::getenv("ASPEC_TEST_FLASH"))});
    auto& b = *engine;
    std::cout
        << "case,prefix,batch,row,changed_logits,max_abs,rmse,ref_top1,batch_top1,ref_gap,batch_gap\n";
    const auto text = b.tokenize("The world is full of surprises and");
    Choices branches{{{1, 200, 4}}, {{1, 100, 5}}, {{33, 200, 4}}};
    auto first = b.ingest(text, 0);
    Tokens line{first, 1, 200, 4};
    b.linear(line, b.past(), true);
    auto single = copy_row(b, 3);
    Scores tree_result;
    for (int i = 0; i < 2; i++) {
        b.clear();
        b.ingest(text, 0);
        if (i)
            branches[1].ids[1] = 400;
        TokenTree tree(first, b.past(), branches);
        evaluate_tree(b, tree);
        auto row = copy_row(b, static_cast<int>(tree.paths[0].back()));
        if (i)
            report("sibling", text.size(), tree.rows.size(), 3, tree_result, row);
        else {
            tree_result = row;
            report("path", text.size(), tree.rows.size(), 3, single, row);
        }
    }
    // 在同一 KV 空间先写另一条路径，平移本序列的物理槽号而不改变逻辑位置。
    // 浮点归约若按物理下标分组，屏蔽项虽然为 0，也可能改变求和舍入。
    for (int n : {23, 121, 249}) {
        Tokens sample(n);
        for (int j = 0; j < n; j++)
            sample[j] = j * 3 + 1;
        b.clear();
        b.ingest(sample, 0);
        auto original = copy_row(b, n - 1);
        for (int offset : {1, 5, 16, 32, 67}) {
            b.clear();
            std::vector<Row> extra;
            for (int j = 0; j < offset; j++)
                extra.push_back({100 + j, j, 2, j == offset - 1});
            b.run(extra);
            b.ingest(sample, 0);
            report("shift", n, offset, n - 1, original, copy_row(b, n - 1));
        }
    }
    if (std::getenv("ASPEC_SHIFT_ONLY"))
        return 0;
    std::mt19937 rng(321);
    Tokens prefix(1500), tail(24);
    for (auto& t : prefix)
        t = rng() % 95000;
    for (auto& t : tail)
        t = rng() % 95000;
    for (int n : {8, 63, 250, 255, 511, 1023, 1420}) {
        b.clear();
        b.ingest(View(prefix).first(n), 0);
        std::vector<Scores> ref;
        for (auto t : tail) {
            b.linear({&t, 1}, b.past(), true);
            ref.push_back(copy_row(b, 0));
        }
        for (int width : {2, 3, 5, 8, 9, 16, 24}) {
            if (!b.truncate(n))
                throw std::runtime_error("truncate failed");
            b.linear(View(tail).first(width), n, true);
            for (int i = 0; i < width; i++)
                report("decode", n, width, i, ref[i], copy_row(b, i));
        }
    }
}
