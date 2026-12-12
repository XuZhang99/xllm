include(cc_library)

cc_library (
  NAME
    chat_template
  HDRS
    chat_template.h
    jinja_chat_template.h
    message.h
    mm_content_text.h
    template_input.h
  SRCS
    jinja_chat_template.cpp
    mm_content_text.cpp
    template_input.cpp
  DEPS
    XLLM::chat_template
    :tokenizer
    nlohmann_json::nlohmann_json
    glog::glog
)

cc_library (
  NAME
    model_type
  HDRS
    model_type.h
  SRCS
    model_type.cpp
  DEPS
    :common
    glog::glog
    nlohmann_json::nlohmann_json
)

cc_library (
  NAME
    message_projection
  HDRS
    message_projection.h
  SRCS
    message_projection.cpp
  DEPS
    :chat_template
    glog::glog
    nlohmann_json::nlohmann_json
    XLLM::protocol
)
target_link_libraries(message_projection PUBLIC brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

cc_library(
  NAME
    deepseek_v4_cpp_chat_template
  HDRS
    deepseek_v4_cpp_chat_template.h
  SRCS
    deepseek_v4_cpp_chat_template.cpp
  DEPS
    :chat_template
    XLLM::chat_template
)
