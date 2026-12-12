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

#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace xllm {

// Accepts OpenAI-style ordered JSON. The V4 prompt already includes BOS.
class DeepseekV4Renderer final {
 public:
  explicit DeepseekV4Renderer(std::string bos_token);

  std::optional<std::string> render(
      nlohmann::ordered_json messages,
      nlohmann::ordered_json tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

 private:
  std::string bos_token_;
};

}  // namespace xllm
