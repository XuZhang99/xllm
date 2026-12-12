include(FetchContent)

# The source overrides supported by FetchContent also allow offline builds.
FetchContent_Declare(cpprestsdk
  GIT_REPOSITORY https://gitcode.com/xLLM-AI/cpprestsdk.git
  GIT_TAG 1aac2ea50ca18811b6ee28df39b4ecfff4401dff
  GIT_SUBMODULES "")
FetchContent_Declare(etcd_cpp_apiv3
  GIT_REPOSITORY https://gitcode.com/xLLM-AI/etcd-cpp-apiv3.git
  GIT_TAG 7c6e714f188f9576e25e0350cac4181139eec23e
  GIT_SUBMODULES "")
FetchContent_Declare(brpc
  GIT_REPOSITORY https://gitcode.com/xLLM-AI/brpc.git
  GIT_TAG 67d6372a340cb0663efcd3fda6f4c5e188bf5c24
  GIT_SUBMODULES "")
FetchContent_Declare(xxhash
  GIT_REPOSITORY https://gitcode.com/xLLM-AI/xxHash.git
  GIT_TAG ce037363cd0fbf4cde9f5a4f4d8600167f7829f0
  GIT_SUBMODULES "")

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Link service dependencies statically")
set(BUILD_SAMPLES OFF CACHE BOOL "Build cpprestsdk samples")
set(BUILD_TESTS OFF CACHE BOOL "Build cpprestsdk tests")
set(CPPREST_EXCLUDE_WEBSOCKETS ON CACHE BOOL "Exclude websockets")
FetchContent_MakeAvailable(cpprestsdk)
target_compile_features(cpprest PUBLIC cxx_std_20)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
  target_compile_options(cpprest PRIVATE -Wno-restrict -Wno-attributes -Wno-error=format-truncation)
endif()

set(CPPREST_LIB cpprest)
set(CPPREST_INCLUDE_DIR "${cpprestsdk_SOURCE_DIR}/Release/include")
FetchContent_MakeAvailable(etcd_cpp_apiv3 brpc xxhash)
target_include_directories(etcd-cpp-api SYSTEM INTERFACE
  "$<BUILD_INTERFACE:${etcd_cpp_apiv3_SOURCE_DIR}>")
target_include_directories(brpc-static SYSTEM INTERFACE
  "$<BUILD_INTERFACE:${brpc_BINARY_DIR}/output/include>")
