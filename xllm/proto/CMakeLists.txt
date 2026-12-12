set(xllm_schemas
  cache_dit.proto
  tensor.proto
  common.proto
  completion.proto
  sample.proto
  chat.proto
  multimodal.proto
  embedding.proto
  rerank.proto
  models.proto
  worker.proto
  kv_cache.proto
  model_execution.proto
  dit.proto
  disagg_pd.proto
  xllm_service.proto
  xservice.proto
  image_generation.proto
  audio_generation.proto
  audio_transcription.proto
  video_generation.proto
  mooncake_transfer_engine.proto
  anthropic.proto
  model_memory_dist.proto
)
protobuf_generate_cpp(proto_sources proto_headers ${xllm_schemas})
add_library(xllm_proto STATIC ${proto_sources})
add_library(proto::xllm_proto ALIAS xllm_proto)
target_link_libraries(xllm_proto PUBLIC protobuf::libprotobuf)
target_compile_options(xllm_proto PRIVATE -Wno-unused-parameter)
target_include_directories(xllm_proto PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>"
  "$<INSTALL_INTERFACE:include/xllm/proto>")
target_sources(xllm_proto PUBLIC FILE_SET HEADERS
  BASE_DIRS "${CMAKE_CURRENT_BINARY_DIR}/.." "${xllm_src}"
  FILES ${proto_headers} "${xllm_src}/core/common/status.h")
xllm_common_component(xllm_proto protocol Protocol)
install(FILES ${xllm_schemas} DESTINATION share/xllm-common/proto COMPONENT native_sdk)
