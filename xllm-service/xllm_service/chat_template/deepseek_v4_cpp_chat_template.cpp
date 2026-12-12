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

#include "chat_template/deepseek_v4_cpp_chat_template.h"

#include "chat_template/template_input.h"

namespace xllm_service {

DeepseekV4CppChatTemplate::DeepseekV4CppChatTemplate(
    const xllm::TokenizerArgs& args)
    : renderer_(args.bos_token()) {}

std::optional<std::string> DeepseekV4CppChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  return renderer_.render(
      template_messages(messages, ChatTemplateKind::kDeepseekV4Cpp),
      template_tools(json_tools),
      chat_template_kwargs);
}

}  // namespace xllm_service
