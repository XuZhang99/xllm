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

#pragma once

#include <google/protobuf/message.h>
#include <json2pb/pb_to_json.h>

#include <string>

#include "api_service/anthropic_json_codec.h"

namespace xllm::api_service {

inline bool proto_to_anthropic_json(const google::protobuf::Message& message,
                                    const json2pb::Pb2JsonOptions& options,
                                    std::string* json,
                                    std::string* err_msg) {
  std::string raw;
  if (!json2pb::ProtoMessageToJson(message, &raw, options, err_msg)) {
    return false;
  }
  return normalize_anthropic_json(
      message.GetDescriptor()->full_name(), raw, json, err_msg);
}

}  // namespace xllm::api_service
