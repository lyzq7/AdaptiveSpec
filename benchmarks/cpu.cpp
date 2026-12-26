#include "adaptivespec/backend.hpp"
#include "adaptivespec/draft.hpp"
#include <barrier>
#include <cstdlib>
#include <iostream>
#include <new>
#include <numeric>
#include <random>
#include <thread>
using namespace aspec;

namespace {
// 仅在本微基准可执行文件中计数，覆盖当前线程的普通 C++ new 和 new[]。
// 峰值 RSS 另测。这里不把累计申请量当作峰值，也不声称覆盖 ggml 的 malloc 或显存。
thread_local size_t bytes = 0, allocations = 0;
thread_local bool track = false;
void* counted(size_t n) {
    if (track) {
        ++allocations;
        bytes += n;
    }
    if (auto p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
} // namespace
void* operator new(size_t n) {
    return counted(n);
}
void* operator new[](size_t n) {
    return counted(n);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, size_t) noexcept {
    std::free(p);
}

int main() {
    std::mt19937 rng(2917);
    std::cout << "experiment,mode,trial,threads,size,repeats,ms,GB_s,checksum,allocations,bytes\n";
    for (int rows : {1, 9}) {
        const int n = 151936;
        std::vector<float> data(n * rows);
        for (auto& x : data)
            x = std::uniform_real_distribution<float>(-4, 4)(rng);
        const int iterations = 480 / rows;
        for (int trial = 0; trial < 11; ++trial) {
            uint64_t reference = 0;
            for (int pass = 0; pass < 2; ++pass) {
                bool fast = (trial + pass) % 2;
                auto fn = fast ? greedy : greedy_scalar;
                uint64_t sum = 0;
                auto t = Clock::now();
                for (int i = 0; i < iterations; i++)
                    for (int r = 0; r < rows; r++)
                        sum += fn(std::span(data).subspan(n * r, n));
                double ms = elapsed_ms(t);
                if (pass && sum != reference)
                    return 1;
                reference = sum;
                std::cout << "argmax," << (fast && use_simd() ? "avx2" : "scalar") << ',' << trial
                          << ",1," << data.size() << ',' << iterations << ',' << ms << ','
                          << data.size() * sizeof(float) * iterations / (ms * 1e6) << ',' << sum
                          << ",0,0\n";
            }
        }
    }
    for (int n : {128, 4096, 32768}) {
        Tokens history(n + 256);
        for (auto& id : history)
            id = rng() % 128;
        for (NGramIndex indexed : {NGramIndex::Scan, NGramIndex::Map, NGramIndex::Flat}) {
            allocations = bytes = 0;
            size_t copied = 0;
            track = true;
            const auto t = Clock::now();
            {
                NGram draft(indexed);
                for (int q = 0; q < 256; ++q) {
                    auto paths = draft.propose(View(history).first(n + q), 8, 1);
                    for (auto& path : paths)
                        copied += path.ids.size();
                }
            }
            track = false;
            std::cout << "ngram,"
                      << (indexed == NGramIndex::Scan  ? "scan"
                          : indexed == NGramIndex::Map ? "map"
                                                       : "flat")
                      << ",0,1," << n << ",256," << elapsed_ms(t) << ",," << copied << ','
                      << allocations << ',' << bytes << '\n';
        }
    }
    // 单向读带宽。工作集 384 MiB，远大于本机 LLC，保留校验和防止编译器消去。
    std::vector<uint64_t> data(48u << 20);
    for (auto& v : data)
        v = rng();
    uint64_t reference = std::accumulate(data.begin(), data.end(), uint64_t{});
    for (int threads : {1, 2, 4, 6, 8, 12, 16}) {
        std::vector<uint64_t> sums(threads);
        std::vector<std::jthread> workers;
        std::barrier start(threads + 1), finish(threads + 1);
        for (int j = 0; j < threads; ++j)
            workers.emplace_back([&, j] {
                const auto b = data.begin() + data.size() * j / threads;
                const auto e = data.begin() + data.size() * (j + 1) / threads;
                for (int trial = 0; trial < 9; trial++) {
                    start.arrive_and_wait();
                    sums[j] = std::accumulate(b, e, uint64_t{});
                    finish.arrive_and_wait();
                }
            });
        for (int trial = 0; trial < 9; trial++) {
            const auto t = Clock::now();
            start.arrive_and_wait();
            finish.arrive_and_wait();
            double ms = elapsed_ms(t);
            uint64_t sum = std::accumulate(sums.begin(), sums.end(), uint64_t{});
            if (sum != reference)
                std::terminate();
            if (trial)
                std::cout << "read,stream," << trial << ',' << threads << ',' << data.size() << ",1,"
                          << ms << ',' << data.size() * sizeof(uint64_t) / (ms * 1e6) << ',' << sum
                          << ",0,0\n";
        }
        workers.clear();
    }
}
