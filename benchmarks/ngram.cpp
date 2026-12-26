#include "adaptivespec/draft.hpp"
#include <array>
#include <iostream>
#include <random>
using namespace aspec;
// 索引构建也算入耗时。不同 prompt 长度和查询次数揭示何时能摊平构建费。
int main() {
    std::cout << "trial,alphabet,history,queries,implementation,ms,checksum\n";
    std::mt19937 rng(520);
    for (int a : {1, 32, 4096})
        for (int n : {128, 4096, 32768}) {
            Tokens h(n + 1024);
            for (Token& t : h)
                t = static_cast<int>(rng() % a);
            for (int q : {16, 256, 1024})
                for (int trial = 0; trial < 5; trial++) {
                    uint64_t ref = 0;
                    for (int m : {0, 1, 2}) {
                        const int idx = (m + trial) % 3;
                        uint64_t sum = 0;
                        const auto begin = Clock::now();
                        {
                            NGram draft(static_cast<NGramIndex>(idx));
                            for (int i = 0; i < q; i++) {
                                auto choices = draft.propose(View(h).first(n + i), 8, 1);
                                for (auto& c : choices)
                                    for (auto t : c.ids)
                                        sum = sum * 131u + static_cast<uint32_t>(t) + 1;
                            }
                        }
                        const double ms = elapsed_ms(begin);
                        if (m == 0)
                            ref = sum;
                        else if (ref != sum)
                            return 1;
                        std::cout << trial << ',' << a << ',' << n << ',' << q << ','
                                  << std::array{"scan", "map", "flat"}[idx] << ',' << ms << ',' << sum
                                  << '\n';
                    }
                }
        }
}
