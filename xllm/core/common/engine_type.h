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

namespace xllm {

class EngineType {
 public:
  enum Value : int8_t {
    LLM = 0,
    SSM = 1,
    VLM = 2,
    DIT = 3,
    VLMSSM = 5,
    INVALID = -1,
  };

  constexpr EngineType(Value v) : value_(v) {}
  EngineType(const std::string& str) {
    if (str == "LLM" || str == "llm") {
      value_ = LLM;
    } else if (str == "SSM" || str == "ssm") {
      value_ = SSM;
    } else if (str == "VLM" || str == "vlm") {
      value_ = VLM;
    } else if (str == "VLMSSM" || str == "vlmssm") {
      value_ = VLMSSM;
    } else if (str == "DIT" || str == "dit") {
      value_ = DIT;
    } else {
      value_ = INVALID;
    }
  }

  EngineType() = delete;

  constexpr operator Value() const { return value_; }
  explicit operator bool() = delete;

  bool operator==(EngineType rhs) const { return value_ == rhs.value_; }
  bool operator!=(EngineType rhs) const { return value_ != rhs.value_; }
  bool operator==(Value rhs) const { return value_ == rhs; }
  bool operator!=(Value rhs) const { return value_ != rhs; }

  constexpr const char* to_string() const {
    if (this->value_ == LLM) {
      return "LLM";
    } else if (this->value_ == SSM) {
      return "SSM";
    } else if (this->value_ == VLM) {
      return "VLM";
    } else if (this->value_ == VLMSSM) {
      return "VLMSSM";
    } else if (this->value_ == DIT) {
      return "DIT";
    }
    return "INVALID";
  }

 private:
  Value value_;
};

}  // namespace xllm
