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

#include "jinja_renderer.h"

#include <glog/logging.h>

#include <ctime>
#include <iomanip>
#include <minja/chat-template.hpp>
#include <sstream>
#include <utility>

#include "jinja_compatibility.h"

namespace xllm {
namespace {

bool requires_polyfills(const minja::chat_template_caps& caps,
                        const JinjaMessageFeatures& features,
                        bool has_tools) {
  // Mirrors minja::chat_template::apply with its default options.
  return !caps.supports_system_role || (has_tools && !caps.supports_tools) ||
         (features.has_tool_calls && !caps.supports_tool_calls) ||
         (features.has_tool_responses && !caps.supports_tool_responses) ||
         (features.has_tool_calls && caps.requires_object_arguments) ||
         (features.has_string_content && caps.requires_typed_content);
}

// The `strftime_now(format)` global minja::chat_template::apply defines for
// every render, bound to the render's wall-clock time.
minja::Value make_strftime_now(std::chrono::system_clock::time_point now) {
  return minja::Value::callable(
      [now](const std::shared_ptr<minja::Context>& /*context*/,
            minja::ArgumentsValue& args) -> minja::Value {
        args.expectArgs("strftime_now", {1, 1}, {0, 0});
        const std::string format = args.args[0].get<std::string>();
        const std::time_t time = std::chrono::system_clock::to_time_t(now);
        std::tm local_time{};
        CHECK(localtime_r(&time, &local_time) != nullptr);
        std::ostringstream out;
        out << std::put_time(&local_time, format.c_str());
        return minja::Value(out.str());
      });
}

}  // namespace

JinjaRenderer::JinjaRenderer(std::string source,
                             const std::string& bos_token,
                             const std::string& eos_token,
                             JinjaUndefinedPolicy undefined_policy)
    : undefined_policy_(undefined_policy) {
  try {
    template_ = std::make_unique<minja::chat_template>(
        jinja::normalize_tests(std::move(source), undefined_policy),
        bos_token,
        eos_token);
    // Same parse options minja::chat_template uses for its own root.
    template_root_ = minja::Parser::parse(template_->source(),
                                          {/*trim_blocks=*/true,
                                           /*lstrip_blocks=*/true,
                                           /*keep_trailing_newline=*/false});
    // minja rebuilds its ~30 builtin callables for every render; they are
    // immutable, so build them once and share them across renders.
    builtins_ = minja::Context::builtins();
  } catch (const std::exception& error) {
    LOG(FATAL) << "Failed to parse Jinja chat template: " << error.what();
  }
}

JinjaRenderer::~JinjaRenderer() = default;

std::optional<std::string> JinjaRenderer::render(
    nlohmann::ordered_json messages,
    nlohmann::ordered_json tools,
    const nlohmann::ordered_json& kwargs,
    const JinjaRenderOptions& options) const {
  try {
    std::optional<nlohmann::ordered_json> context;
    if (undefined_policy_ == JinjaUndefinedPolicy::kTrackPresence) {
      context = jinja::with_presence(kwargs);
      if (!context) {
        return std::nullopt;
      }
    }
    const bool use_polyfills =
        options.features
            ? requires_polyfills(template_->original_caps(),
                                 *options.features,
                                 tools.is_array() && !tools.empty())
            : needs_polyfills(messages, tools);
    if (!use_polyfills) {
      return render_native(
          messages, tools, context ? *context : kwargs, options);
    }

    minja::chat_template_inputs input;
    input.messages = std::move(messages);
    input.tools = std::move(tools);
    input.add_generation_prompt = options.add_generation_prompt;
    input.now = options.now;
    input.extra_context = context ? std::move(*context) : kwargs;
    return template_->apply(input, minja::chat_template_options());
  } catch (const std::exception& error) {
    // Minja can throw on request data, for example .items() on a string.
    LOG(ERROR) << "Failed to apply chat template: " << error.what();
    return std::nullopt;
  }
}

bool JinjaRenderer::needs_polyfills(const nlohmann::ordered_json& messages,
                                    const nlohmann::ordered_json& tools) const {
  const bool has_tools = tools.is_array() && !tools.empty();
  JinjaMessageFeatures features;
  for (const auto& message : messages) {
    if (const auto it = message.find("tool_calls");
        it != message.end() && !it->is_null()) {
      features.has_tool_calls = true;
    }
    if (const auto it = message.find("role");
        it != message.end() && *it == "tool") {
      features.has_tool_responses = true;
    }
    if (const auto it = message.find("content");
        it != message.end() && it->is_string()) {
      features.has_string_content = true;
    }
  }
  return requires_polyfills(template_->original_caps(), features, has_tools);
}

std::string JinjaRenderer::render_native(
    const nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools,
    const nlohmann::ordered_json& chat_template_kwargs,
    const JinjaRenderOptions& options) const {
  // The context minja::chat_template::apply assembles on its no-polyfill path,
  // minus its copies of the message list, on the shared builtin globals.
  minja::Value root = minja::Value::object();
  root.set("messages", minja::Value(messages));
  root.set("add_generation_prompt",
           minja::Value(options.add_generation_prompt));
  auto context = minja::Context::make(std::move(root), builtins_);
  context->set("bos_token", minja::Value(template_->bos_token()));
  context->set("eos_token", minja::Value(template_->eos_token()));
  context->set("strftime_now", make_strftime_now(options.now));
  if (!tools.is_null()) {
    context->set("tools", minja::Value(tools));
  }
  if (!chat_template_kwargs.is_null()) {
    for (const auto& [key, value] : chat_template_kwargs.items()) {
      context->set(key, minja::Value(value));
    }
  }
  return template_root_->render(context);
}

}  // namespace xllm
