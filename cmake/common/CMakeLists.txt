#
# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# =======================================================================

cmake_minimum_required(VERSION 3.27)

get_filename_component(xllm_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(xllm_src "${xllm_root}/xllm")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(XLLMCommon LANGUAGES CXX)
  list(APPEND CMAKE_MODULE_PATH "${xllm_root}/cmake")
  find_package(Rust REQUIRED)
  option(USE_CXX11_ABI "Use the C++11 libstdc++ ABI" ON)
  find_package(absl CONFIG REQUIRED)
  find_package(glog CONFIG REQUIRED)
  find_package(nlohmann_json CONFIG REQUIRED)
  find_package(SentencePiece REQUIRED)
  if(NOT NATIVE_LIBRARY_BUILD_REVISION)
    execute_process(COMMAND git rev-parse HEAD
      WORKING_DIRECTORY "${xllm_root}"
      OUTPUT_VARIABLE NATIVE_LIBRARY_BUILD_REVISION
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
else()
  # Keep engine-wide libraries and device flags out of the SDK.
  set_property(DIRECTORY PROPERTY LINK_LIBRARIES "")
  set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")
  set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "")
endif()

find_package(Threads REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(re2 CONFIG REQUIRED)
include(CMakePackageConfigHelpers)
set(common_package_dir lib/cmake/XLLMCommon)
if(USE_CXX11_ABI)
  set(common_abi 1)
else()
  set(common_abi 0)
endif()

add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${common_abi})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

function(xllm_common_component target name component)
  add_library(XLLM::${name} ALIAS ${target})
  set_target_properties(${target} PROPERTIES
    EXPORT_NAME ${name} POSITION_INDEPENDENT_CODE ON)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_definitions(${target} PUBLIC _GLIBCXX_USE_CXX11_ABI=${common_abi})
  install(TARGETS ${target} EXPORT XLLMCommon${component}Targets
    ARCHIVE DESTINATION lib/xllm-common COMPONENT native_sdk
    FILE_SET HEADERS DESTINATION include/xllm COMPONENT native_sdk)
  install(EXPORT XLLMCommon${component}Targets NAMESPACE XLLM::
    DESTINATION "${common_package_dir}" COMPONENT native_sdk)
endfunction()

add_library(xllm_base STATIC
  ${xllm_src}/core/util/env_var.cpp
  ${xllm_src}/core/util/json_reader.cpp
  ${xllm_src}/core/util/timer.cpp
  ${xllm_src}/core/util/uuid.cpp)
target_sources(xllm_base PUBLIC FILE_SET HEADERS BASE_DIRS "${xllm_src}" FILES
  ${xllm_src}/core/common/etcd_utils.h
  ${xllm_src}/core/common/macros.h
  ${xllm_src}/core/common/property_reflect.h
  ${xllm_src}/core/common/prompt_text.h
  ${xllm_src}/core/util/concurrent_queue.h
  ${xllm_src}/core/util/env_var.h
  ${xllm_src}/core/util/json_reader.h
  ${xllm_src}/core/util/slice.h
  ${xllm_src}/core/util/timer.h
  ${xllm_src}/core/util/uuid.h)
target_link_libraries(xllm_base PUBLIC
  absl::random_random absl::strings absl::synchronization absl::time
  glog::glog nlohmann_json::nlohmann_json)
xllm_common_component(xllm_base base Base)

install(DIRECTORY "${xllm_root}/cmake/vcpkg"
  DESTINATION "${common_package_dir}" COMPONENT native_sdk)
install(FILES "${xllm_root}/cmake/FindSentencePiece.cmake"
  DESTINATION "${common_package_dir}" COMPONENT native_sdk)
add_subdirectory("${xllm_src}/core/framework/tokenizer"
  "${CMAKE_BINARY_DIR}/xllm/core/framework/tokenizer")

add_subdirectory("${xllm_src}/proto" "${CMAKE_BINARY_DIR}/xllm/proto")

add_library(xllm_api_codec STATIC
  ${xllm_src}/api_service/anthropic_json_codec.cpp
  ${xllm_src}/api_service/openai_generation_json.cpp
  ${xllm_src}/api_service/chat_json_parser.cpp
  ${xllm_src}/api_service/json_fast_path.cpp
  ${xllm_src}/api_service/json_scan.cpp
  ${xllm_src}/api_service/anthropic_stream_utils.cpp)
target_sources(xllm_api_codec PUBLIC FILE_SET HEADERS BASE_DIRS "${xllm_src}" FILES
  ${xllm_src}/core/common/engine_type.h
  ${xllm_src}/api_service/openai_generation_json.h
  ${xllm_src}/api_service/chat_json_parser.h
  ${xllm_src}/api_service/json_fast_path.h
  ${xllm_src}/api_service/json_scan.h
  ${xllm_src}/api_service/anthropic_stream_utils.h
  ${xllm_src}/api_service/serving_mode.h
  ${xllm_src}/api_service/anthropic_json_codec.h)
target_link_libraries(xllm_api_codec PUBLIC
  XLLM::protocol glog::glog nlohmann_json::nlohmann_json)
xllm_common_component(xllm_api_codec api_codec ApiCodec)

set(chat_src "${xllm_src}/core/framework/chat_template")
add_subdirectory("${chat_src}/rust" rust_chat_renderer)
install(FILES "$<TARGET_FILE:rust_chat_renderer>"
  DESTINATION lib/xllm-common COMPONENT native_sdk)

add_library(xllm_chat_template STATIC
  ${chat_src}/chat_template.cpp
  ${chat_src}/chat_template_factory.cpp
  ${chat_src}/deepseek_v32_chat_template.cpp
  ${chat_src}/deepseek_v4_chat_template.cpp
  ${chat_src}/deepseek_v41_chat_template.cpp
  ${chat_src}/glm53_chat_template.cpp
  ${chat_src}/minijinja_renderer.cpp
  ${chat_src}/native_chat_template.cpp
  ${chat_src}/rust_chat_template.cpp)
target_sources(xllm_chat_template PUBLIC FILE_SET HEADERS BASE_DIRS "${xllm_src}" FILES
  ${xllm_src}/core/common/json_tool.h
  ${xllm_src}/core/common/message.h
  ${chat_src}/chat_template.h
  ${chat_src}/chat_template_factory.h
  ${chat_src}/deepseek_v32_chat_template.h
  ${chat_src}/deepseek_v4_chat_template.h
  ${chat_src}/deepseek_v41_chat_template.h
  ${chat_src}/glm53_chat_template.h
  ${chat_src}/minijinja_renderer.h
  ${chat_src}/rust/renderer.h
  ${chat_src}/rust_chat_template.h)
target_link_libraries(xllm_chat_template
  PUBLIC XLLM::base XLLM::protocol
  PRIVATE
    "$<BUILD_INTERFACE:rust_chat_renderer>"
    "$<INSTALL_INTERFACE:XLLM::rust_chat_renderer>"
    Threads::Threads ${CMAKE_DL_LIBS})
xllm_common_component(xllm_chat_template chat_template ChatTemplate)

configure_package_config_file(XLLMCommonConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/XLLMCommonConfig.cmake"
  INSTALL_DESTINATION "${common_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/XLLMCommonConfig.cmake"
  DESTINATION "${common_package_dir}" COMPONENT native_sdk)
