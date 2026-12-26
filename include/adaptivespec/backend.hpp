#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace aspec {
using Token = int32_t;
using Tokens = std::vector<Token>;
using View = std::span<const Token>;
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
struct Interrupted : std::runtime_error {
    bool expired;
    explicit Interrupted(bool timed_out)
        : std::runtime_error(timed_out ? "timeout" : "cancelled"), expired(timed_out) {}
};
struct Control {
    std::stop_token stop{};
    Clock::time_point deadline = Clock::time_point::max();
    void check() const;
};
struct Limits {
    int context = 2048;
    int batch = 256;
    int sequences = 4;
    int threads = 6;
    int gpu_layers = 0;
    bool flash = false;
    bool hip_argmax = false; // 实验性设备端贪心，单序列、非 Flash，每步至多 9 个输出。
    void validate() const;
};
struct Counters {
    int64_t calls{}, rows{}, returned{};
    double forward_ms{}, sample_ms{};
    Counters operator-(const Counters& before) const;
};

// Handbook 27、68、69、97、124–126。一次物理 batch 为 M 行，只有 output=true 的行
// 取回 [V] logits。bit i 置位表示这个节点属于第 i 条路径；前缀可以被多条路径共享。
// 每条路径的 position 必须从其现有 KV 末端连续递增。顺序并非全树的深度编号。
struct Row {
    Token token;
    int pos;
    uint32_t mask = 1;
    bool output = true;
};
Token greedy_scalar(std::span<const float> logits);
bool use_simd();
Token greedy(std::span<const float> logits);

// 一份 Backend 独占上下文、批缓冲和统计，禁止多线程同时使用。传入的 span 只借用
// 到调用结束；返回值拷出的是最优 token 而非 [M,V] 大矩阵。实际 KV 由实现类持有。
// 第 123、125 讲：上层只依赖“算、查、删、共享”，不会直接修改 ggml 的内存。
class Backend {
  public:
    explicit Backend(Limits config);
    virtual ~Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    virtual Tokens tokenize(std::string_view text) const = 0;
    virtual std::string piece(Token id) const = 0;
    virtual bool eog(Token id) const = 0;
    virtual int vocab_size() const = 0;
    virtual int past(int seq = 0) const = 0;
    virtual void clear() noexcept = 0;
    virtual bool truncate(int pos, int seq = 0) = 0;
    virtual void copy(int src, int dst) = 0;
    virtual void keep(int seq) = 0;
    virtual double device_free_ratio() const { return -1.; }
    virtual uint64_t weights_bytes() const { return 0; }
    virtual uint64_t kv_bytes_per_token() const { return 0; }
    const Limits& limits() const { return limits_; }
    Counters stats() const { return stats_; }
    Tokens run(std::span<const Row> rows, const Control& ctl = {});
    Tokens linear(View ids, int position, bool all, const Control& ctl = {});
    Token ingest(View ids, int position, const Control& ctl = {});

  protected:
    virtual Tokens execute(std::span<const Row> rows, const Control& ctl) = 0;
    Counters stats_;

  private:
    Limits limits_;
    std::vector<Row> scratch_;
};

std::unique_ptr<Backend> load_model(const std::string& path, Limits limits);
} // namespace aspec
