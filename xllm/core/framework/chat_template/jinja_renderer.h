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

#include <chrono>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace minja {
class chat_template;
class Context;
class TemplateNode;
}  // namespace minja

namespace xllm {

// The engine treats a null argument as missing. The gateway distinguishes
// explicit nulls from absent keys, including nested paths and local aliases.
enum class JinjaUndefinedPolicy : uint8_t { kNullIsMissing, kTrackPresence };

struct JinjaMessageFeatures {
  bool has_tool_calls = false;
  bool has_tool_responses = false;
  bool has_string_content = false;
};

struct JinjaRenderOptions {
  bool add_generation_prompt = true;
  std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
  // Typed adapters can collect these while converting messages to JSON.
  std::optional<JinjaMessageFeatures> features;
};

class JinjaRenderer final {
 public:
  JinjaRenderer(std::string source,
                const std::string& bos_token,
                const std::string& eos_token,
                JinjaUndefinedPolicy undefined_policy);
  ~JinjaRenderer();

  std::optional<std::string> render(
      nlohmann::ordered_json messages,
      nlohmann::ordered_json tools,
      const nlohmann::ordered_json& kwargs,
      const JinjaRenderOptions& options = {}) const;

  bool needs_polyfills(const nlohmann::ordered_json& messages,
                       const nlohmann::ordered_json& tools) const;

 private:
  std::string render_native(const nlohmann::ordered_json& messages,
                            const nlohmann::ordered_json& tools,
                            const nlohmann::ordered_json& kwargs,
                            const JinjaRenderOptions& options) const;

  JinjaUndefinedPolicy undefined_policy_;
  std::unique_ptr<minja::chat_template> template_;
  std::shared_ptr<minja::TemplateNode> template_root_;
  std::shared_ptr<minja::Context> builtins_;
};

}  // namespace xllm
