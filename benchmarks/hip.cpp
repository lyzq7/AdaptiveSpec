// 真实 GPU 的独立正确性与分项计时。直接加载本仓库接入 ggml 的 Q8、注意力和掩码内核。
// 第 60、61、62、85、86、89 讲。不要用空核的对照推断整个解码图会得到同样收益。
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
#define ASPEC_STANDALONE
#include "../src/gpu/masked_softmax.cuh"
#include "../src/gpu/stable_q8.cuh"
#include "../src/gpu/top1.cuh"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
struct Stream {
    hipStream_t s{};
    Stream() { check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { (void)hipStreamDestroy(s); }
};
struct Event {
    hipEvent_t e{};
    Event() { check(hipEventCreate(&e)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { (void)hipEventDestroy(e); }
};
template <typename T, bool host = false> struct Buffer {
    T* p = nullptr;
    const size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) {
        if constexpr (host)
            check(hipHostMalloc(reinterpret_cast<void**>(&p), bytes, hipHostMallocDefault));
        else
            check(hipMalloc(reinterpret_cast<void**>(&p), bytes));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if constexpr (host)
            (void)hipHostFree(p);
        else
            (void)hipFree(p);
    }
    void load(const T* src) { check(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice)); }
    void read(T* dst) { check(hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost)); }
};
struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec)
            (void)hipGraphExecDestroy(exec);
        if (graph)
            (void)hipGraphDestroy(graph);
    }
};

template <class Op>
void measure(const char* what, hipStream_t s, int n, int m, int d, int repeats, int launches,
             size_t bytes, double err, Op op) {
    Event start, end;
    op();
    check(hipGetLastError());
    check(hipStreamSynchronize(s));
    for (int trial = 0; trial < 7; trial++) {
        auto begin = std::chrono::steady_clock::now();
        check(hipEventRecord(start.e, s));
        for (int i = 0; i < repeats; ++i)
            op();
        check(hipEventRecord(end.e, s));
        check(hipEventSynchronize(end.e));
        check(hipGetLastError());
        const auto wall =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
        float ms = 0;
        check(hipEventElapsedTime(&ms, start.e, end.e));
        double usec = 1000. * ms / (repeats * launches);
        if (!(usec > 0))
            throw std::runtime_error("invalid GPU timing");
        std::cout << what << ',' << trial << ',' << n << ',' << m << ',' << d << ',' << repeats << ','
                  << launches << ',' << bytes << ',' << usec << ',' << wall / (repeats * launches)
                  << ',' << err << '\n';
    }
}
__global__ void bump(int* counter) {
    if (threadIdx.x == 0)
        *counter += 1;
}
void commands(hipStream_t s) {
    Buffer<int> count(1);
    check(hipMemsetAsync(count.p, 0, count.bytes, s));
    auto observed = [&] {
        int value = 0;
        check(hipMemcpyAsync(&value, count.p, sizeof(value), hipMemcpyDeviceToHost, s));
        check(hipStreamSynchronize(s));
        return value;
    };
    auto group = [&] {
        for (int j = 0; j < 32; ++j)
            bump<<<1, 32, 0, s>>>(count.p);
    };
    measure("direct", s, 1, 1, 1, 80, 32, 0, 0., group);
    const int direct = observed();
    Graph graph;
    check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    group();
    check(hipStreamEndCapture(s, &graph.graph));
    check(hipGraphInstantiateWithFlags(&graph.exec, graph.graph, 0));
    measure("graph", s, 1, 1, 1, 80, 32, 0, 0., [&] { check(hipGraphLaunch(graph.exec, s)); });
    const int got = observed();
    size_t nodes = 0;
    check(hipGraphGetNodes(graph.graph, nullptr, &nodes));
    std::cerr << "direct=" << direct << " graph=" << (got - direct) << " nodes=" << nodes << '\n';
    if (nodes != 32 || direct != 32 * (1 + 7 * 80) || got != 2 * 32 * (1 + 7 * 80))
        throw std::runtime_error("lost graph work");
}
void copies(hipStream_t s) {
    for (size_t n : {size_t(151936), size_t(151936 * 9), size_t(8 << 20)}) {
        Buffer<float, true> h(n);
        Buffer<float> d(n);
        for (size_t i = 0; i < n; ++i)
            h.p[i] = float(i);
        measure("H2D", s, n, 1, 1, 25, 1, h.bytes, 0.,
                [&] { check(hipMemcpyAsync(d.p, h.p, h.bytes, hipMemcpyHostToDevice, s)); });
        std::fill_n(h.p, n, -1.f);
        measure("D2H", s, n, 1, 1, 25, 1, h.bytes, 0.,
                [&] { check(hipMemcpyAsync(h.p, d.p, h.bytes, hipMemcpyDeviceToHost, s)); });
        for (size_t i = 0; i < n; ++i)
            if (h.p[i] != float(i))
                throw std::runtime_error("copy mismatch");
    }
}
void top1(hipStream_t s, std::mt19937& rng) {
    // 第一行是随机数，第二至五行验证并列与尾部，第六到八行覆盖 NaN、+Inf、全 -Inf。
    // 取另一行保留正常分数和若干 -Inf，屏蔽项不应当中选。
    constexpr int m = 9;
    size_t tested = 0;
    for (int n : {1, 7, 31, 32, 33, 1023, 1024, 1025, 4093, 151936}) {
        std::vector<float> x(n * m);
        std::vector<int32_t> ref(m), actual(m);
        Buffer<float> logits(x.size());
        Buffer<int32_t> ids(m);
        auto loop = [&] { aspec_top1<<<m, 1024, 0, s>>>(logits.p, ids.p, n); };
        for (int trial = 0; trial < 8; ++trial) {
            for (auto& v : x)
                v = float(int(rng() % 8192) - 4096);
            for (int i = 0; i < m; ++i) {
                auto* row = x.data() + n * i;
                if (i == 1 || i == 2 || i == 3) {
                    int first = i == 1 ? 31 : i == 2 ? 1023 : 0;
                    row[std::min(first, n - 1)] = row[std::min(first + 1, n - 1)] = 1e5f;
                } else if (i == 4)
                    row[n - 1] = 1e6f;
                else if (i == 5)
                    row[rng() % n] = NAN;
                else if (i == 6)
                    row[n / 2] = INFINITY;
                else if (i == 7)
                    std::fill_n(row, n, -INFINITY);
                else if (i == 8)
                    std::fill_n(row, n / 2, -INFINITY);
                const auto* best = std::max_element(row, row + n);
                ref[i] = i >= 5 && i <= 7 ? -1 : int(best - row);
            }
            logits.load(x.data());
            loop();
            check(hipStreamSynchronize(s));
            ids.read(actual.data());
            if (actual != ref)
                throw std::runtime_error("HIP top1 tie or exceptional value");
            tested += m;
        }
        if (n == 151936)
            measure("top1", s, n, m, 1, 100, 1, logits.bytes, 0., loop);
    }
    std::cerr << "top1 reference rows=" << tested << '\n';
}
void projections(hipStream_t s, std::mt19937& rng) {
    constexpr int n = 2051, d = 1024;
    std::vector<block_q8_0> weights(n * d / 32);
    std::vector<float> x(12 * d);
    for (auto& block : weights) {
        block.d = __float2half(std::uniform_real_distribution<float>(0, .003f)(rng));
        for (auto& v : block.qs)
            v = static_cast<int>(rng() % 255) - 127;
    }
    for (auto& v : x)
        v = std::uniform_real_distribution<float>(-1, 1)(rng);
    Buffer<block_q8_0> dw(weights.size());
    Buffer<float> dx(x.size());
    dw.load(weights.data());
    dx.load(x.data());
    auto test = [&]<int T>(int m) {
        Buffer<float> dy(n * m);
        auto loop = [&] {
            aspec_q8_matmul<T><<<dim3((n + 3) / 4, (m + T - 1) / T), dim3(32, 4), 0, s>>>(
                dw.p, dx.p, dy.p, n, d, m, d, n);
        };
        loop();
        check(hipStreamSynchronize(s));
        std::vector<float> y(n * m);
        dy.read(y.data());
        double worst = 0;
        for (int token = 0; token < m; ++token)
            for (int row = 0; row < n; ++row) {
                double ref = 0;
                for (int k = 0; k < d; ++k) {
                    auto& w = weights[(row * d + k) / 32];
                    ref += double(__half2float(w.d)) * w.qs[k % 32] * x[token * d + k];
                }
                if (!std::isfinite(y[token * n + row]))
                    throw std::runtime_error("Q8 NaN");
                worst = std::max(worst, std::abs(y[token * n + row] - ref));
            }
        if (worst > 5e-5)
            throw std::runtime_error("Q8 dot error");
        measure("q8", s, n, m, d, 160, 1, dw.bytes, worst, loop);
    };
    test.template operator()<1>(1);
    test.template operator()<3>(2);
    test.template operator()<3>(3);
    test.template operator()<5>(5);
    test.template operator()<9>(9);
    test.template operator()<9>(12);
}
template <class Mask> void softmax(hipStream_t s, std::mt19937& rng) {
    constexpr int n = 773, m = 9, heads = 8;
    std::vector<float> input(n * m * heads), out(input.size());
    std::vector<Mask> mask(m * n);
    std::uniform_real_distribution<float> random(-50.f, 50.f);
    for (auto& v : input)
        v = random(rng);
    for (int r = 0; r < m; ++r)
        for (int j = 0; j < n; ++j)
            mask[r * n + j] = Mask(j < 25 + r && j != 3 ? 0.f : -INFINITY);
    Buffer<float> x(input.size()), y(out.size());
    Buffer<Mask> bias(mask.size());
    x.load(input.data());
    bias.load(mask.data());
    auto loop = [&] { aspec_masked<<<m * heads, 32, 0, s>>>(x.p, bias.p, y.p, n, m, n, .125f); };
    loop();
    check(hipStreamSynchronize(s));
    y.read(out.data());
    double worst = 0;
    for (int r = 0; r < m * heads; ++r) {
        std::vector<double> ref(n);
        double total = 0, actual = 0;
        for (int j = 0; j < n; ++j) {
            ref[j] = std::exp(.125 * input[r * n + j] + float(mask[(r % m) * n + j]));
            total += ref[j];
        }
        for (int j = 0; j < n; ++j) {
            auto v = out[r * n + j];
            if (!std::isfinite(v) || (ref[j] == 0 && v != 0))
                throw std::runtime_error("visible masked logit");
            actual += v;
            worst = std::max(worst, std::abs(v - ref[j] / total));
        }
        if (std::abs(actual - 1) > 1e-6 || worst > 1e-6)
            throw std::runtime_error("softmax error");
    }
    measure(sizeof(Mask) == 4 ? "masked32" : "masked16", s, n, m, heads, 80, 1,
            bias.bytes + x.bytes + y.bytes, worst, loop);
}
void attention(hipStream_t s, std::mt19937& rng) {
    constexpr int kv = 4, h = 8;
    for (int len : {128, 1024, 2048})
        for (int m : {1, 9})
            for (bool pv : {false, true}) {
                int n = pv ? 128 : len, d = pv ? len : 128;
                std::vector<__half> w(kv * n * d);
                std::vector<float> x(m * h * d), y(m * h * n);
                for (auto& v : w)
                    v = __float2half(std::uniform_real_distribution<float>(-.2f, .2f)(rng));
                for (auto& v : x)
                    v = std::uniform_real_distribution<float>(-.2f, .2f)(rng);
                Buffer<__half> dw(w.size());
                Buffer<float> dx(x.size()), dy(y.size());
                dw.load(w.data());
                dx.load(x.data());
                auto desc = [](auto* t, int inner, int rows) {
                    const size_t b = sizeof(*t);
                    return AspecTensor{reinterpret_cast<char*>(t), b, b * inner, b * inner * rows};
                };
                auto a = desc(dw.p, d, n), b = desc(dx.p, d, m), c = desc(dy.p, n, m);
                auto loop = [&] {
                    if (pv)
                        aspec_attention_dot<double>
                            <<<dim3((n + 3) / 4, m, h), dim3(32, 4), 0, s>>>(a, b, c, d, n, h / kv);
                    else
                        aspec_attention_dot<float>
                            <<<dim3((n + 3) / 4, m, h), dim3(32, 4), 0, s>>>(a, b, c, d, n, h / kv);
                };
                loop();
                check(hipStreamSynchronize(s));
                dy.read(y.data());
                double worst = 0;
                for (int head = 0; head < h; ++head)
                    for (int token = 0; token < m; ++token)
                        for (int row = 0; row < n; ++row) {
                            double ref = 0;
                            for (int k = 0; k < d; k++)
                                ref += double(__half2float(w[((head / (h / kv)) * n + row) * d + k])) *
                                       x[(head * m + token) * d + k];
                            auto actual = y[(head * m + token) * n + row];
                            if (!std::isfinite(actual))
                                throw std::runtime_error("attention NaN");
                            worst = std::max(worst, std::abs(ref - actual));
                        }
                if (worst > 5e-5)
                    throw std::runtime_error("attention dot error");
                measure(pv ? "pv" : "qk", s, n, m, d, 100, 1, dw.bytes, worst, loop);
            }
}
} // namespace
int main() {
    try {
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, 0));
        if (prop.warpSize != 32)
            throw std::runtime_error("wave32 required");
        size_t available, total;
        check(hipMemGetInfo(&available, &total));
        std::cerr << prop.name << " total=" << total << " free=" << available << '\n';
        Stream stream;
        std::mt19937 rng(339);
        std::cout << std::scientific << std::setprecision(9)
                  << "op,trial,n,m,d,repeats,nodes,bytes,device_us,wall_us,max_abs\n";
        projections(stream.s, rng);
        attention(stream.s, rng);
        softmax<float>(stream.s, rng);
        softmax<__half>(stream.s, rng);
        copies(stream.s);
        commands(stream.s);
        top1(stream.s, rng);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
