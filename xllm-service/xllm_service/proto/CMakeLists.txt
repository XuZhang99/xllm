include(proto_library)

set(Protobuf_IMPORT_DIRS "${XLLMCommon_PROTO_DIR}")
proto_library(NAME proto_rpc_service SRCS rpc_service.proto)
proto_library(NAME proto_http_service SRCS http_service.proto)
target_link_libraries(proto_rpc_service PUBLIC XLLM::protocol)
