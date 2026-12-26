#pragma once
#include "adaptivespec/backend.hpp"
#include <optional>

namespace aspec {
struct Verdict {
    size_t accepted{};
    std::optional<Token> next; // correction 或 bonus，尚无物理 KV
    bool rejected{};
    size_t emitted() const { return accepted + next.has_value(); }
};
Verdict verify(const Backend& b, View draft, View predictions, size_t room);
} // namespace aspec
