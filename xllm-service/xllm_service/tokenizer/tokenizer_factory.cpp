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

#include "tokenizer/tokenizer_factory.h"

#include <utility>

#include "core/framework/tokenizer/tokenizer_config.h"
#include "core/framework/tokenizer/tokenizer_factory.h"

namespace xllm_service {

std::unique_ptr<xllm::Tokenizer> TokenizerFactory::create_tokenizer(
    const std::string& model_weights_path,
    TokenizerArgs* tokenizer_args) {
  if (!xllm::load_tokenizer_config(model_weights_path, tokenizer_args)) {
    return nullptr;
  }

  // The gateway relies on the tokenizer.json post-processor for special
  // tokens. Keep the original BOS/EOS settings for template rendering.
  TokenizerArgs encoding_args = *tokenizer_args;
  if (encoding_args.tokenizer_type() == "fast") {
    encoding_args.keep_json_settings(true).add_bos_token(false).add_eos_token(
        false);
  }
  return xllm::TokenizerFactory::create_tokenizer(
      model_weights_path, std::move(encoding_args), /*proxy=*/false);
}

}  // namespace xllm_service
