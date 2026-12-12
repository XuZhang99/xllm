include(cc_test)

cc_test(
  NAME
    qwen3_5_shared_state_test
  SRCS
    qwen3_5_shared_state_test.cpp
  DEPS
    :npu_torch_layers
    :kv_cache
    :static_kv_tensor_allocator
    :state_dict
    GTest::gtest_main
)
target_link_libraries(qwen3_5_shared_state_test PRIVATE
                      ascendcl hccl c_sec nnopbase atb)
target_link_options(qwen3_5_shared_state_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

cc_test(
  NAME
    npu_linear_w8a8_dynamic_test
  SRCS
    linear_w8a8_dynamic_tests.cpp
    tests_utils.cpp
  DEPS
    :npu_torch_layers
    :common_layers
    :parallel_state
    :model
    :state_dict
    :xllm_ops
    glog::glog
    torch
    GTest::gtest_main
)

target_link_libraries(npu_linear_w8a8_dynamic_test
                      PRIVATE
                      ascendcl
                      hccl
                      c_sec
                      nnopbase
                      atb)

target_link_options(npu_linear_w8a8_dynamic_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")
