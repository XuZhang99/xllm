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

#include "core/framework/tokenizer/tokenizer_config.h"

#include <glog/logging.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>

#include "core/framework/tokenizer/tokenizer_args.h"
#include "core/util/json_reader.h"

namespace xllm {
namespace {

std::optional<std::string> load_chat_template(const std::string& model_dir,
                                              const JsonReader& config) {
  JsonReader file;
  if (file.parse(model_dir + "/chat_template.json")) {
    if (auto value = file.scalar<std::string>("chat_template")) {
      return value;
    }
  }
  std::ifstream jinja(model_dir + "/chat_template.jinja");
  if (jinja.is_open()) {
    return std::string(std::istreambuf_iterator<char>(jinja), {});
  }
  return config.scalar<std::string>("chat_template");
}

std::string special_token(const JsonReader& config, const std::string& name) {
  if (auto content = config.scalar<std::string>(name + ".content")) {
    return std::move(*content);
  }
  return config.scalar<std::string>(name).value_or("");
}

}  // namespace

bool load_tokenizer_config(const std::string& model_dir,
                           TokenizerArgs* args,
                           JsonReader* config) {
  JsonReader reader;
  try {
    reader.parse(model_dir + "/tokenizer_config.json");
    if (auto chat_template = load_chat_template(model_dir, reader)) {
      args->chat_template() = std::move(*chat_template);
    }
    args->add_bos_token() =
        reader.scalar<bool>("add_bos_token").value_or(false);
    args->add_eos_token() =
        reader.scalar<bool>("add_eos_token").value_or(false);
    args->tokenizer_class() =
        reader.scalar<std::string>("tokenizer_class").value_or("");
    args->bos_token() = special_token(reader, "bos_token");
    args->eos_token() = special_token(reader, "eos_token");
    args->pad_token() = special_token(reader, "pad_token");

    const std::string tokenizer_json = model_dir + "/tokenizer.json";
    if (std::filesystem::exists(tokenizer_json)) {
      args->tokenizer_type() = "fast";
      args->vocab_file() = tokenizer_json;
    } else if (args->tokenizer_class() == "TikTokenTokenizer" ||
               reader.scalar<std::string>("tokenizer_type") == "tiktoken") {
      args->tokenizer_type() = "tiktoken";
    }
  } catch (const nlohmann::json::exception& error) {
    LOG(ERROR) << "Invalid tokenizer configuration in " << model_dir << ": "
               << error.what();
    return false;
  }
  if (config != nullptr) {
    *config = std::move(reader);
  }
  return true;
}

}  // namespace xllm
