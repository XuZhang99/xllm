add_subdirectory(tokenizers)

install(FILES "$<TARGET_FILE:rust_tokenizers>"
  DESTINATION lib/xllm-common COMPONENT native_sdk)

add_library(tokenizer STATIC
  tokenizer_config.cpp
  tokenizer_factory.cpp
  tiktoken_tokenizer.cpp
  sentencepiece_tokenizer.cpp
  fast_tokenizer.cpp
  tokenizer_proxy.cpp)
add_library(:tokenizer ALIAS tokenizer)
target_sources(tokenizer PUBLIC FILE_SET HEADERS BASE_DIRS "${xllm_src}" FILES
  tokenizer_args.h
  tokenizer_config.h
  tokenizer.h
  tokenizer_factory.h
  tiktoken_tokenizer.h
  sentencepiece_tokenizer.h
  fast_tokenizer.h
  fast_tokenizer_impl.h
  tokenizer_proxy.h
  tokenizers/tokenizers.h)
target_link_libraries(tokenizer
  PUBLIC
    XLLM::base SentencePiece::sentencepiece re2::re2
    absl::flat_hash_map absl::flat_hash_set
  PRIVATE
    "$<BUILD_INTERFACE:rust_tokenizers>"
    "$<INSTALL_INTERFACE:XLLM::rust_tokenizers>"
    Threads::Threads ${CMAKE_DL_LIBS})
xllm_common_component(tokenizer tokenizer Tokenizer)
