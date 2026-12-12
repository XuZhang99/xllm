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

#include "jinja_chat_template.h"

#include <glog/logging.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chat_template/template_input.h"

namespace xllm_service {
namespace {

bool get_str_field(const nlohmann::ordered_json& json,
                   const char* key,
                   std::string* value) {
  if (!json.contains(key) || !json[key].is_string()) {
    return false;
  }
  *value = json[key].get<std::string>();
  return true;
}

std::vector<std::string> thinking_texts(
    const nlohmann::ordered_json& messages) {
  std::vector<std::string> texts;
  for (const auto& message : messages) {
    if (!message.contains("content") || !message["content"].is_array()) {
      continue;
    }
    for (const auto& item : message["content"]) {
      std::string type;
      std::string thinking;
      if (get_str_field(item, "type", &type) && type == "thinking" &&
          get_str_field(item, "thinking", &thinking) && !thinking.empty()) {
        texts.emplace_back(std::move(thinking));
      }
    }
  }
  return texts;
}

bool has_all_thinking(const std::string& prompt,
                      const nlohmann::ordered_json& messages) {
  for (const auto& thinking : thinking_texts(messages)) {
    if (prompt.find(thinking) == std::string::npos) {
      return false;
    }
  }
  return true;
}

std::string join_parts(const std::vector<std::string>& parts) {
  std::string text;
  for (const auto& part : parts) {
    if (part.empty()) {
      continue;
    }
    if (!text.empty()) {
      text += '\n';
    }
    text += part;
  }
  return text;
}

std::string prompt_content(const nlohmann::ordered_json& content) {
  std::vector<std::string> parts;
  for (const auto& item : content) {
    std::string type;
    if (!get_str_field(item, "type", &type)) {
      continue;
    }
    if (type == "thinking") {
      std::string thinking;
      if (get_str_field(item, "thinking", &thinking) && !thinking.empty()) {
        parts.emplace_back("<think>" + thinking + "</think>");
      }
    } else if (type == "text") {
      std::string text;
      if (get_str_field(item, "text", &text) && !text.empty()) {
        parts.emplace_back(std::move(text));
      }
    }
  }
  return join_parts(parts);
}

bool has_thinking_block(const nlohmann::ordered_json& content) {
  for (const auto& item : content) {
    std::string type;
    if (get_str_field(item, "type", &type) && type == "thinking") {
      return true;
    }
  }
  return false;
}

nlohmann::ordered_json with_thinking_fallback(
    const nlohmann::ordered_json& messages) {
  auto fallback = messages;
  for (auto& message : fallback) {
    if (!message.contains("content") || !message["content"].is_array()) {
      continue;
    }
    if (!has_thinking_block(message["content"])) {
      continue;
    }
    auto text = prompt_content(message["content"]);
    if (!text.empty()) {
      message["content"] = std::move(text);
    }
  }
  return fallback;
}

}  // namespace

JinjaChatTemplate::JinjaChatTemplate(const TokenizerArgs& args)
    : renderer_(args.chat_template(),
                args.bos_token(),
                args.eos_token(),
                xllm::JinjaUndefinedPolicy::kTrackPresence) {}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages) const {
  const std::vector<xllm_service::JsonTool> empty_tools;
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages) const {
  // Call the overloaded method with empty tools
  nlohmann::ordered_json empty_tools = nlohmann::json::array();
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm_service::JsonTool>& json_tools) const {
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, json_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm_service::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto messages_json = template_messages(messages, ChatTemplateKind::kJinja);
  const auto tools_json = template_tools(json_tools);
  // apply the template
  auto prompt = apply(messages_json, tools_json, chat_template_kwargs);
  if (!prompt.has_value() || has_all_thinking(prompt.value(), messages_json)) {
    return prompt;
  }

  auto fallback_messages = with_thinking_fallback(messages_json);
  auto fallback_prompt =
      apply(fallback_messages, tools_json, chat_template_kwargs);
  if (fallback_prompt.has_value()) {
    return fallback_prompt;
  }
  return prompt;
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools) const {
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  return renderer_.render(messages, tools, chat_template_kwargs);
}

}  // namespace xllm_service
