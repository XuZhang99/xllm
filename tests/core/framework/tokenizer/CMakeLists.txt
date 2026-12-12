include(cc_test)

cc_test(
  CPU_ONLY
  DISCOVER_TESTS
  NAME
    fast_tokenizer_test
  SRCS
    fast_tokenizer_test.cpp
  COPTS
    $<$<BOOL:${USE_FASTOKENS}>:-DUSE_FASTOKENS>
  DEPS
    :tokenizer
    glog::glog
    GTest::gtest_main
)

cc_test(
  CPU_ONLY
  NAME
    rwkv_tokenizer_test
  SRCS
    rwkv_tokenizer_test.cpp
  DEPS
    :tokenizer
    glog::glog
    GTest::gtest_main
)
