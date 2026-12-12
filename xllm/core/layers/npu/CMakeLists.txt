include(cc_library)

cc_library(
  NAME
    npu_layers
  HDRS
    loader/rolling_weight_buffer.h
  SRCS
    loader/rolling_weight_buffer.cpp
  DEPS
    :worker_memory_resources
    :model
    :state_dict
    glog::glog
    torch
    torch_npu
    ${NPU_RUNTIME_SO}
)
