# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
cmake_minimum_required(VERSION 3.27)

option(BUILD_TESTING "Build the service tests" OFF)
if(BUILD_TESTING)
  list(APPEND VCPKG_MANIFEST_FEATURES tests)
endif()
# vcpkg selects its triplets during project(), before find_package can load
# the SDK and its dependencies. Use the same logging ABI as the producer.
find_path(XLLMCommon_DIR XLLMCommonConfig.cmake
  HINTS ENV XLLMCommon_DIR PATH_SUFFIXES lib/cmake/XLLMCommon REQUIRED)
list(PREPEND VCPKG_OVERLAY_TRIPLETS "${XLLMCommon_DIR}/vcpkg/triplets")
if(DEFINED USE_CXX11_ABI AND NOT USE_CXX11_ABI)
  set(ENV{XLLM_VCPKG_CXX11_ABI} 0)
endif()
if(DEFINED ENV{VCPKG_ROOT} AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake"
      CACHE FILEPATH "vcpkg toolchain")
endif()

project(xllm_service LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(static_analyzers)

find_package(XLLMCommon CONFIG REQUIRED COMPONENTS Base Protocol ApiCodec Tokenizer ChatTemplate)
set(XLLM_SERVICE_EXPECTED_REVISION "" CACHE STRING "Required SDK source commit")
if(XLLM_SERVICE_EXPECTED_REVISION AND
   NOT XLLM_SERVICE_EXPECTED_REVISION STREQUAL XLLMCommon_REVISION)
  message(FATAL_ERROR "Expected XLLMCommon ${XLLM_SERVICE_EXPECTED_REVISION}, found ${XLLMCommon_REVISION}")
endif()
message(STATUS "XLLMCommon ${XLLMCommon_REVISION}, ${XLLMCommon_ARCH}, ABI ${XLLMCommon_CXX11_ABI}")
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${XLLMCommon_CXX11_ABI})

find_package(Boost REQUIRED COMPONENTS serialization)
find_package(Eigen3 CONFIG REQUIRED)
find_package(gflags CONFIG REQUIRED)
find_package(unofficial-brpc CONFIG REQUIRED)
find_package(xxHash 0.8.3 EXACT CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(etcd-cpp-api CONFIG REQUIRED HINTS "/opt/xllm/etcd")
find_package(ZeroMQ CONFIG REQUIRED)
if(XLLMCommon_CXX11_ABI)
  find_package(Jemalloc QUIET)
  if(Jemalloc_FOUND)
    link_libraries(Jemalloc::jemalloc)
  endif()
endif()

set(COMMON_INCLUDE_DIRS "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/xllm_service")
add_subdirectory(xllm_service)

if(BUILD_TESTING)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  add_custom_target(service_tests)
  # The RPC test consumes the same descriptors under its original target name.
  add_library(proto_xllm ALIAS XLLM::protocol)
  add_subdirectory(tests)
endif()

set(service_binaries xllm_master_serving xllm_http_serving xllm_rpc_serving)

set(XLLM_SERVICE_WHEEL "" CACHE FILEPATH "Matching engine wheel for the service_release target")
if(XLLM_SERVICE_WHEEL)
  if(NOT XLLM_SERVICE_EXPECTED_REVISION OR NOT XLLMCommon_REVISION MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "A paired release requires the source commit in XLLM_SERVICE_EXPECTED_REVISION")
  endif()
  if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR
     NOT XLLMCommon_BUILD_TYPE STREQUAL "Release" OR XLLMCommon_DEV_MODE)
    message(FATAL_ERROR "Both the service and SDK must be Release builds without --dev")
  endif()
  configure_file(cmake/package_release.cmake.in package_release.cmake @ONLY)
  add_custom_target(service_release
    COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_BINARY_DIR}/package_release.cmake"
    DEPENDS ${service_binaries} VERBATIM)
endif()
