/* Copyright 2025-2026 The xLLM Authors.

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

#include "framework/chat_template/jinja_chat_template.h"

#include <utility>

#include "framework/chat_template/chat_template_inputs.h"

namespace xllm {

JinjaChatTemplate::JinjaChatTemplate(const TokenizerArgs& args)
    : renderer_(args.chat_template(),
                args.bos_token(),
                args.eos_token(),
                JinjaUndefinedPolicy::kNullIsMissing) {}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages) const {
  const std::vector<xllm::JsonTool> empty_tools;
  const nlohmann::ordered_json chat_template_kwargs;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  const std::vector<xllm::JsonTool> empty_tools;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json messages) const {
  // Call the overloaded method with empty tools
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(std::move(messages),
               nlohmann::ordered_json::array(),
               chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto inputs = make_chat_template_inputs(messages, json_tools);
  JinjaRenderOptions options;
  options.features = inputs.features;
  return renderer_.render(std::move(inputs.messages),
                          std::move(inputs.tools),
                          chat_template_kwargs,
                          options);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json messages,
    nlohmann::ordered_json tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  return renderer_.render(
      std::move(messages), std::move(tools), chat_template_kwargs);
}

bool JinjaChatTemplate::needs_polyfills(
    const nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools) const {
  return renderer_.needs_polyfills(messages, tools);
}

}  // namespace xllm
