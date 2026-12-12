include(cc_binary)
include(cc_library)

# Keep the existing engine and test targets on the same SDK implementation.
foreach(target IN ITEMS chat_template chat_template_factory rust_chat_template
    deepseek_v32_chat_template deepseek_v4_chat_template glm53_chat_template)
  add_library(:${target} ALIAS xllm_chat_template)
endforeach()

# Request-path hop 2: the chat-template render LLMRequestFactory performs on
# Qwen2.5 Jinja and DeepSeek V3.2/V4 native templates. Compare Release builds.
cc_binary(
  NAME
    chat_template_benchmark
  SRCS
    chat_template_benchmark.cpp
  DEPS
    XLLM::chat_template
    nlohmann_json::nlohmann_json
    benchmark::benchmark
    benchmark::benchmark_main
)
