/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <cstdint>
#include <string>
#include <utility>

namespace xllm {

enum class StatusCode : uint8_t {
  OK = 0,
  // request was cancelled.
  CANCELLED = 1,
  // Unknown error.
  UNKNOWN = 2,
  // invalid argument.
  INVALID_ARGUMENT = 3,
  // timeout.
  DEADLINE_EXCEEDED = 4,
  // resource exhausted.
  RESOURCE_EXHAUSTED = 5,
  // service unavailable (e.g., model is sleeping).
  UNAVAILABLE = 6,
  // requested model or resource does not exist.
  NOT_FOUND = 7,
  // concurrent-request admission limit reached.
  RATE_LIMITED = 8,
};

class Status final {
 public:
  Status() = default;

  Status(StatusCode code) : code_(code) {}

  Status(StatusCode code, std::string msg)
      : code_(code), msg_(std::move(msg)) {}

  StatusCode code() const { return code_; }

  const std::string& message() const { return msg_; }

  bool ok() const { return code_ == StatusCode::OK; }

 private:
  StatusCode code_ = StatusCode::OK;
  std::string msg_;
};

}  // namespace xllm
