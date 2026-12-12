/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>

#include "core/framework/chat_template/rust/renderer.h"

namespace xllm {

// Shared by the engine and the standalone routing service.
class MiniJinjaRenderer final {
 public:
  MiniJinjaRenderer(const std::string& source,
                    std::string bos_token,
                    std::string eos_token,
                    std::string pad_token);

  std::optional<std::string> render(nlohmann::ordered_json messages,
                                    nlohmann::ordered_json tools,
                                    const nlohmann::ordered_json& kwargs) const;

 private:
  std::unique_ptr<RustChatRenderer, decltype(&rust_chat_renderer_free)>
      renderer_{nullptr, rust_chat_renderer_free};
  std::string bos_token_;
  std::string eos_token_;
  std::string pad_token_;
};

}  // namespace xllm
