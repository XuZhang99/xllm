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
#include <vector>

#include "chat_template/chat_template.h"
#include "chat_template/message.h"
#include "chat_template/model_type.h"

namespace xllm_service {

nlohmann::ordered_json template_messages(const ChatMessages& messages,
                                         ChatTemplateKind kind);
nlohmann::ordered_json template_tools(const std::vector<JsonTool>& tools);

}  // namespace xllm_service
