include(cc_library)

cc_library (
  NAME
    chat_template
  HDRS
    chat_template.h
    jinja_chat_template.h
  SRCS
    jinja_chat_template.cpp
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
    mm_content_text.h
  SRCS
    message_projection.cpp
    mm_content_text.cpp
  DEPS
    :chat_template
    glog::glog
    nlohmann_json::nlohmann_json
    XLLM::protocol
)

cc_library (
  NAME
    chat_template_factory
  HDRS
    chat_template_factory.h
  SRCS
    chat_template_factory.cpp
  DEPS
    :chat_template
    :message_projection
    XLLM::chat_template
)
