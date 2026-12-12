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

#include "core/framework/chat_template/minijinja_renderer.h"

#include <glog/logging.h>

#include <nlohmann/json.hpp>
#include <utility>

#include "core/util/scope_guard.h"

namespace xllm {
namespace {

std::string take_buffer(RustChatBuffer buffer) {
  const ScopeGuard release([buffer] { rust_chat_buffer_free(buffer); });
  return std::string(buffer.data, buffer.len);
}

}  // namespace

MiniJinjaRenderer::MiniJinjaRenderer(const std::string& source,
                                     std::string bos_token,
                                     std::string eos_token,
                                     std::string pad_token)
    : bos_token_(std::move(bos_token)),
      eos_token_(std::move(eos_token)),
      pad_token_(std::move(pad_token)) {
  CHECK(!source.empty()) << "MiniJinja requires a model chat template";
  RustChatBuffer error{};
  renderer_.reset(rust_chat_compile(source.data(), source.size(), &error));
  CHECK(renderer_) << "Failed to compile MiniJinja chat template: "
                   << take_buffer(error);
}

std::optional<std::string> MiniJinjaRenderer::render(
    nlohmann::ordered_json messages,
    nlohmann::ordered_json tools,
    const nlohmann::ordered_json& kwargs) const {
  if (!kwargs.is_null() && !kwargs.is_object()) {
    LOG(ERROR) << "chat_template_kwargs must be a JSON object";
    return std::nullopt;
  }

  nlohmann::ordered_json context = nlohmann::ordered_json::object();
  if (!kwargs.is_null()) {
    context = kwargs;
  }
  context["messages"] = std::move(messages);
  context["tools"] = std::move(tools);
  context.emplace("add_generation_prompt", true);
  context["bos_token"] = bos_token_;
  context["eos_token"] = eos_token_;
  context["pad_token"] = pad_token_;

  std::string input;
  try {
    input = context.dump();
  } catch (const nlohmann::json::type_error& e) {
    LOG(ERROR) << "Invalid UTF-8 in chat template input: " << e.what();
    return std::nullopt;
  }
  RustChatBuffer output{};
  if (!rust_chat_render(renderer_.get(), input.data(), input.size(), &output)) {
    LOG(ERROR) << "Failed to render MiniJinja chat template: "
               << take_buffer(output);
    return std::nullopt;
  }
  return take_buffer(output);
}

}  // namespace xllm
