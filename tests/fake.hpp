#pragma once
#include "adaptivespec/backend.hpp"
#include <array>
#include <functional>
#include <thread>

namespace aspec {
// 测试替身只模拟因果、路径、截断及故障语义，不能用它报告真实模型速度。
class Fake final : public Backend {
  public:
    explicit Fake(Limits l = {128, 32, 4, 1}) : Backend(l) {}
    std::array<Tokens, 16> kv;
    std::vector<size_t> widths;
    bool allow_rm = true, wrong_count = false, miss_write = false;
    int fail_call = -1;
    uint64_t kv_size = 0;
    uint64_t kv_bytes_per_token() const override { return kv_size; }
    std::function<Token(View)> predict = [](View t) { return (t.back() % 4) + 1; };
    std::function<void()> hook{};
    Tokens tokenize(std::string_view text) const override {
        Tokens t;
        for (unsigned char c : text)
            t.push_back(c);
        return t;
    }
    std::string piece(Token t) const override { return std::string(1, static_cast<char>(t)); }
    int vocab_size() const override { return 257; }
    bool eog(Token t) const override { return t == 256; }
    int past(int seq = 0) const override { return static_cast<int>(kv.at(seq).size()); }
    void clear() noexcept override {
        for (auto& seq : kv)
            seq.clear();
    }
    bool truncate(int p, int s = 0) override {
        if (!allow_rm)
            return false;
        kv.at(s).resize(p);
        return true;
    }
    void copy(int src, int dst) override { kv.at(dst) = kv.at(src); }
    void keep(int s) override {
        for (int i = 0; i < 16; ++i)
            if (i != s)
                kv[i].clear();
    }
    Tokens execute(std::span<const Row> rows, const Control& ctl) override {
        widths.push_back(rows.size());
        Tokens out;
        for (auto r : rows) {
            int first = -1;
            for (int i = 0; i < limits().sequences; i++)
                if (r.mask & (1u << i)) {
                    if (first == -1)
                        first = i;
                    if (!miss_write)
                        kv[i].push_back(r.token);
                }
            if (stats_.calls == fail_call)
                throw std::runtime_error("injected failure");
            if (hook)
                hook();
            ctl.check();
            if (r.output && !wrong_count && !miss_write)
                out.push_back(predict(kv[first]));
            if (miss_write)
                out.push_back(1);
        }
        return out;
    }
};
} // namespace aspec
