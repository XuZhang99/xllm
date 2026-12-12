add_subdirectory(tokenizers)

# The bundled SentencePiece uses the same protobuf runtime as the wire schemas.
# The bundled darts.h performs arithmetic on distinct enum types. Keep
# engine warning checks enabled for the SDK without applying this one to Darts.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(sentencepiece PRIVATE -Wno-deprecated-enum-enum-conversion)
endif()
set(sp_src "${xllm_root}/third_party/sentencepiece")
set(sp_binary "${CMAKE_BINARY_DIR}/third_party/sentencepiece")
target_include_directories(sentencepiece SYSTEM PUBLIC
  "$<BUILD_INTERFACE:${xllm_root}/third_party>"
  "$<INSTALL_INTERFACE:include/xllm/third_party>")
foreach(target IN ITEMS proto_sentencepiece proto_sentencepiece_model)
  target_include_directories(${target} PUBLIC
    "$<INSTALL_INTERFACE:include/xllm/third_party/sentencepiece/proto>")
endforeach()
install(TARGETS sentencepiece proto_sentencepiece proto_sentencepiece_model
  EXPORT XLLMCommonTokenizerTargets
  ARCHIVE DESTINATION lib/xllm-common COMPONENT native_sdk)
install(FILES "${sp_src}/sentencepiece_processor.h"
  DESTINATION include/xllm/third_party/sentencepiece COMPONENT native_sdk)
install(FILES "${sp_binary}/sentencepiece.pb.h" "${sp_binary}/sentencepiece_model.pb.h"
  DESTINATION include/xllm/third_party/sentencepiece/proto COMPONENT native_sdk)
install(FILES "$<TARGET_FILE:rust_tokenizers>"
  DESTINATION lib/xllm-common COMPONENT native_sdk)

add_library(tokenizer STATIC
  tokenizer_config.cpp
  tokenizer_factory.cpp
  tiktoken_tokenizer.cpp
  sentencepiece_tokenizer.cpp
  fast_tokenizer.cpp
  rwkv_tokenizer.cpp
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
  rwkv_tokenizer.h
  tokenizer_proxy.h
  tokenizers/tokenizers.h)
target_link_libraries(tokenizer
  PUBLIC
    XLLM::base sentencepiece re2::re2 absl::flat_hash_map absl::flat_hash_set
  PRIVATE
    "$<BUILD_INTERFACE:rust_tokenizers>"
    "$<INSTALL_INTERFACE:XLLM::rust_tokenizers>"
    Threads::Threads ${CMAKE_DL_LIBS})
xllm_common_component(tokenizer tokenizer Tokenizer)
