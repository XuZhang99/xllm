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

#include "chat_template/template_input.h"

#include <glog/logging.h>

#include <string>
#include <utility>
#include <variant>

#include "chat_template/mm_content_text.h"

namespace xllm_service {
namespace {

nlohmann::ordered_json get_mm_content(const Message::MMContentVec& vec) {
  nlohmann::ordered_json content_json = nlohmann::json::array();

  for (const auto& item : vec) {
    nlohmann::ordered_json item_json;
    item_json["type"] = item.type;

    if (item.type == "text") {
      item_json["text"] = item.text;
    } else if (item.type == "thinking") {
      item_json["thinking"] = item.thinking;
      if (!item.signature.empty()) {
        item_json["signature"] = item.signature;
      }
    } else if (item.type == "redacted_thinking") {
      item_json["data"] = item.data;
    } else if (item.type == "tool_use") {
      item_json["id"] = item.id;
      item_json["name"] = item.name;
      item_json["input"] = item.input;
    } else {
      item_json[item.type] = "mm place holder";
    }

    content_json.emplace_back(std::move(item_json));
  }

  return content_json;
}

nlohmann::ordered_json jinja_arguments(const std::string& arguments) {
  if (arguments.empty()) {
    return nlohmann::ordered_json::object();
  }
  auto parsed =
      nlohmann::json::parse(arguments, nullptr, /*allow_exceptions=*/false);
  if (!parsed.is_object()) {
    LOG(WARNING) << "Expected a JSON object for tool arguments";
    return nlohmann::ordered_json::object();
  }
  return parsed;
}

}  // namespace

nlohmann::ordered_json template_messages(const ChatMessages& messages,
                                         ChatTemplateKind kind) {
  nlohmann::ordered_json messages_json = nlohmann::json::array();
  messages_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
      messages.size());
  for (const auto& message : messages) {
    nlohmann::ordered_json message_json;
    message_json["role"] = message.role;

    if (std::holds_alternative<std::string>(message.content)) {
      message_json["content"] = std::get<std::string>(message.content);
    } else if (std::holds_alternative<Message::MMContentVec>(message.content)) {
      const auto& blocks = std::get<Message::MMContentVec>(message.content);
      if (kind == ChatTemplateKind::kDeepseekV4Cpp) {
        message_json["content"] = flat_text(blocks);
      } else {
        message_json["content"] = get_mm_content(blocks);
      }
    }
    if (message.tool_calls.has_value()) {
      nlohmann::ordered_json tool_calls_json = nlohmann::json::array();
      for (const auto& tool_call : *message.tool_calls) {
        // V4 applies its own DSML fallback for malformed arguments. Jinja
        // templates such as GLM iterate an object through .items().
        nlohmann::ordered_json arguments_json =
            kind == ChatTemplateKind::kDeepseekV4Cpp
                ? nlohmann::ordered_json(tool_call.function.arguments)
                : jinja_arguments(tool_call.function.arguments);
        tool_calls_json.emplace_back(nlohmann::ordered_json{
            {"id", tool_call.id},
            {"type", tool_call.type},
            {"function",
             {{"name", tool_call.function.name},
              {"arguments", std::move(arguments_json)}}}});
      }
      message_json["tool_calls"] = std::move(tool_calls_json);
    }
    if (message.reasoning_content.has_value()) {
      message_json["reasoning_content"] = message.reasoning_content.value();
    }
    if (!message.tool_call_id.empty()) {
      message_json["tool_call_id"] = message.tool_call_id;
    }

    messages_json.emplace_back(std::move(message_json));
  }

  return messages_json;
}

nlohmann::ordered_json template_tools(const std::vector<JsonTool>& json_tools) {
  nlohmann::ordered_json tools_json = nlohmann::ordered_json::array();
  tools_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
      json_tools.size());
  for (const auto& json_tool : json_tools) {
    nlohmann::ordered_json tool_json;
    tool_json["type"] = json_tool.type;

    nlohmann::ordered_json function_json;
    function_json["name"] = json_tool.function.name;
    function_json["description"] = json_tool.function.description;
    function_json["parameters"] = json_tool.function.parameters;

    tool_json["function"] = std::move(function_json);
    tools_json.emplace_back(std::move(tool_json));
  }
  return tools_json;
}

}  // namespace xllm_service
