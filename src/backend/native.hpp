#pragma once
#include "adaptivespec/backend.hpp"
#include <llama.h>
namespace aspec {
// 仅特征草稿与词表核对需要访问原生句柄。由目标后端持有，不向服务层暴露。
llama_context* native(Backend& b);
} // namespace aspec
