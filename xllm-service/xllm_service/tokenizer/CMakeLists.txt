include(cc_library)

cc_library(
  NAME
    tokenizer
  HDRS
    tokenizer_args.h
    tokenizer.h
    tokenizer_pool.h
    tokenizer_factory.h
  SRCS
    tokenizer_factory.cpp
    tokenizer_pool.cpp
  DEPS
    XLLM::tokenizer
    glog::glog
)
