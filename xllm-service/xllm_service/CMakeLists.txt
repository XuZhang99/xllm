include(cc_binary)
include(cc_library)
include(cc_test)

add_subdirectory(proto)
add_subdirectory(common)
add_subdirectory(request)
add_subdirectory(rpc_service)
add_subdirectory(tokenizer)
add_subdirectory(chat_template)
add_subdirectory(http_service)
add_subdirectory(kv_indexer)
add_subdirectory(scheduler)

cc_library(
  NAME
    service_server
  HDRS
    master.h
  SRCS
    master.cpp
  DEPS
    :xllm_http_service
    :xllm_rpc_service
)

cc_binary(
  NAME
    xllm_master_serving
  SRCS
    main.cpp
  DEPS
    :service_server
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # DT_RPATH also resolves indirect dependencies such as tcmalloc's libunwind.
  foreach(binary IN ITEMS xllm_master_serving xllm_http_serving xllm_rpc_serving)
    target_link_options(${binary} PRIVATE "LINKER:--disable-new-dtags")
    set_target_properties(${binary} PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  endforeach()
  install(TARGETS xllm_master_serving RUNTIME DESTINATION bin COMPONENT service)
  # The Python wheel only builds the combined server. The explicit service
  # component also ships the separate HTTP and RPC entry points.
  install(TARGETS xllm_http_serving xllm_rpc_serving
    RUNTIME DESTINATION bin COMPONENT service EXCLUDE_FROM_ALL)
  install(CODE [[
    file(GET_RUNTIME_DEPENDENCIES
      EXECUTABLES "$<TARGET_FILE:xllm_master_serving>"
      RESOLVED_DEPENDENCIES_VAR libraries
      PRE_EXCLUDE_REGEXES
        "^ld-linux-"
        "^lib(c|dl|m|pthread|resolv|rt|util|gcc_s|stdc[+][+])[.]so[.]"
    )
    # Wheels flatten symlinks. Copy each library once under its loader name.
    foreach(library IN LISTS libraries)
      get_filename_component(soname "${library}" NAME)
      file(REAL_PATH "${library}" source)
      file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" FILES "${source}" RENAME "${soname}")
    endforeach()
  ]] COMPONENT service)
endif()
