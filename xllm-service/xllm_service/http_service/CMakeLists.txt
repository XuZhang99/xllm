include(cc_binary)
include(cc_library)

cc_library(
  NAME
    chat_json_parser
  HDRS
    chat_json_parser.h
  SRCS
    chat_json_parser.cpp
  DEPS
    glog::glog
    nlohmann_json::nlohmann_json
)

cc_library(
  NAME
    usage_proto_adapter
  HDRS
    usage_proto_adapter.h
  SRCS
    usage_proto_adapter.cpp
  DEPS
    :common
    XLLM::protocol
)

cc_library(
  NAME
    anthropic_adapter
  HDRS
    anthropic_adapter.h
  SRCS
    anthropic_adapter.cpp
  DEPS
    XLLM::api_codec
    :chat_template
    :message_projection
    :usage_proto_adapter
    :common
    glog::glog
    nlohmann_json::nlohmann_json
    XLLM::protocol
)
target_link_libraries(anthropic_adapter PUBLIC brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

cc_library(
  NAME
    anthropic_stream_encoder
  HDRS
    anthropic_stream_encoder.h
  SRCS
    anthropic_stream_encoder.cpp
  DEPS
    XLLM::api_codec
    :anthropic_adapter
    :common
    :usage_proto_adapter
    glog::glog
    nlohmann_json::nlohmann_json
    XLLM::protocol
)
target_link_libraries(anthropic_stream_encoder PUBLIC brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

cc_library(
  NAME
  xllm_http_service
  HDRS
    service.h
    request_tracer.h
  SRCS
    service.cpp 
    request_tracer.cpp
  DEPS
    :anthropic_adapter
    :chat_json_parser
    :common
    :request
    :scheduler
    absl::random_random
    absl::synchronization
    glog::glog
    nlohmann_json::nlohmann_json
    proto::proto_http_service
    XLLM::protocol
)
target_link_libraries(xllm_http_service PRIVATE brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

cc_binary(
  NAME 
    xllm_http_serving
  SRCS 
    main.cpp
  DEPS
    :xllm_http_service
    gflags::gflags
)
