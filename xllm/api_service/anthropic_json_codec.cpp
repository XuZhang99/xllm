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

#include "api_service/anthropic_json_codec.h"

#include <nlohmann/json.hpp>

namespace xllm::api_service {
namespace {

bool has_only_key(const nlohmann::json& value, const char* key) {
  return value.is_object() && value.size() == 1 && value.contains(key);
}

nlohmann::json normalize_json(const nlohmann::json& value);

nlohmann::json normalize_struct(const nlohmann::json& value) {
  nlohmann::json result = nlohmann::json::object();
  if (!value.is_object() || !value.contains("fields") ||
      !value["fields"].is_object()) {
    return result;
  }

  for (auto it = value["fields"].begin(); it != value["fields"].end(); ++it) {
    result[it.key()] = normalize_json(it.value());
  }
  return result;
}

nlohmann::json normalize_list(const nlohmann::json& value) {
  nlohmann::json result = nlohmann::json::array();
  if (!value.is_object() || !value.contains("values") ||
      !value["values"].is_array()) {
    return result;
  }

  for (const nlohmann::json& item : value["values"]) {
    result.push_back(normalize_json(item));
  }
  return result;
}

bool is_value_wrapper(const nlohmann::json& value) {
  return has_only_key(value, "null_value") ||
         has_only_key(value, "number_value") ||
         has_only_key(value, "string_value") ||
         has_only_key(value, "bool_value") ||
         has_only_key(value, "struct_value") ||
         has_only_key(value, "list_value");
}

nlohmann::json normalize_value(const nlohmann::json& value) {
  if (has_only_key(value, "null_value")) {
    return nullptr;
  }
  if (has_only_key(value, "number_value")) {
    return value["number_value"];
  }
  if (has_only_key(value, "string_value")) {
    return value["string_value"];
  }
  if (has_only_key(value, "bool_value")) {
    return value["bool_value"];
  }
  if (has_only_key(value, "struct_value")) {
    return normalize_struct(value["struct_value"]);
  }
  if (has_only_key(value, "list_value")) {
    return normalize_list(value["list_value"]);
  }
  return value;
}

nlohmann::json normalize_json(const nlohmann::json& value) {
  if (has_only_key(value, "fields")) {
    return normalize_struct(value);
  }
  if (is_value_wrapper(value)) {
    return normalize_value(value);
  }
  if (value.is_array()) {
    nlohmann::json result = nlohmann::json::array();
    for (const nlohmann::json& item : value) {
      result.push_back(normalize_json(item));
    }
    return result;
  }
  if (value.is_object()) {
    nlohmann::json result = nlohmann::json::object();
    for (auto it = value.begin(); it != value.end(); ++it) {
      result[it.key()] = normalize_json(it.value());
    }
    return result;
  }
  return value;
}

void add_usage_defaults(nlohmann::json& message) {
  if (!message.contains("usage")) {
    return;
  }
  auto& usage = message["usage"];
  if (!usage.contains("input_tokens")) {
    usage["input_tokens"] = 0;
  }
  if (!usage.contains("output_tokens")) {
    usage["output_tokens"] = 0;
  }
}

}  // namespace

bool normalize_anthropic_json(std::string_view message_type,
                              std::string_view raw_json,
                              std::string* json,
                              std::string* err_msg) {
  try {
    nlohmann::json parsed = nlohmann::json::parse(raw_json);
    parsed = normalize_json(parsed);
    add_usage_defaults(parsed);
    if (message_type == "xllm.proto.AnthropicStreamEvent") {
      const std::string type = parsed.value("type", "");
      if (type == "message_start") {
        parsed["message"].erase("type");
        parsed["message"].erase("role");
        parsed["message"]["stop_reason"] = nullptr;
        parsed["message"]["stop_sequence"] = nullptr;
        add_usage_defaults(parsed["message"]);
      }
    } else if (message_type == "xllm.proto.AnthropicCountTokensResponse") {
      if (!parsed.contains("input_tokens")) {
        parsed["input_tokens"] = 0;
      }
      if (parsed.contains("context_management") &&
          !parsed["context_management"].contains("original_input_tokens")) {
        parsed["context_management"]["original_input_tokens"] = 0;
      }
    }
    *json = parsed.dump();
  } catch (const nlohmann::json::exception& error) {
    *err_msg = error.what();
    return false;
  }
  return true;
}

}  // namespace xllm::api_service
