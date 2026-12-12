---
title: "Build and run"
---
<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

## Prepare dependencies

Use Linux, CMake 3.27 or newer, Ninja, Git and a C++20 compiler. Start from the service directory or a copy of it. Supply the matching *XLLMCommon* install prefix and a bootstrapped vcpkg checkout. The prefix contains `lib/cmake/XLLMCommon/XLLMCommonConfig.cmake`. Use the same architecture, libstdc++ ABI and dependency versions as the SDK.

The service manifest pins the package baseline. CMake fetches brpc, cpprestsdk, etcd-cpp-apiv3 and xxHash at the commits in `third_party/CMakeLists.txt`. The service consumes the installed tokenizer and template libraries. It needs no Rust compiler, PyTorch or accelerator runtime.

When using an installed xLLM wheel, obtain the prefix from its Python environment with the command below. A standalone SDK can also be installed with `cmake --install <sdk-build> --component native_sdk --prefix <prefix>` from a build of `cmake/common`. The engine has separate runtime requirements. Follow [Quick start](/en/getting_started/quick_start/) for Ascend engines and install the [etcd server](https://github.com/etcd-io/etcd/releases) separately.

## Build and test the service

```bash
export VCPKG_ROOT=/path/to/vcpkg
XLLM_PREFIX=$(python -I -c 'import importlib.util; print(next(iter(importlib.util.find_spec("xllm").submodule_search_locations)))')
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$XLLM_PREFIX" -DBUILD_TESTING=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
cmake --install build --component service --prefix "$PWD/dist"
```

The `service` component installs all three binaries under `dist/bin`. Tests are optional. Omit `-DBUILD_TESTING=ON` and the CTest step for a runtime build. CMake rejects a mismatched `-DUSE_CXX11_ABI` or `-DXLLM_SERVICE_EXPECTED_REVISION`.

To package a release, set `-DXLLM_SERVICE_EXPECTED_REVISION=<full-commit>` and `-DXLLM_SERVICE_WHEEL=/absolute/path/to/engine.whl` during configuration, then run `cmake --build build --target service_release`. The target checks the SDK against the wheel and packages the wheel, service binaries, build information and checksums in one tar archive.

For an offline build, preinstall the manifest dependencies and pass the following options to the same configure command. Each source directory must contain the corresponding pinned revision.

```bash
-DVCPKG_MANIFEST_INSTALL=OFF -DVCPKG_INSTALLED_DIR=/opt/vcpkg_installed \
-DFETCHCONTENT_FULLY_DISCONNECTED=ON \
-DFETCHCONTENT_SOURCE_DIR_BRPC=/opt/deps/brpc \
-DFETCHCONTENT_SOURCE_DIR_CPPRESTSDK=/opt/deps/cpprestsdk \
-DFETCHCONTENT_SOURCE_DIR_ETCD_CPP_APIV3=/opt/deps/etcd_cpp_apiv3 \
-DFETCHCONTENT_SOURCE_DIR_XXHASH=/opt/deps/xxHash
```

## Start etcd

Run the following in a separate terminal. The loopback addresses below describe a single-host example; for multiple hosts, use addresses reachable by every participant.

```bash
/path/to/etcd --name=default --data-dir=/path/to/etcd-data \
  --listen-client-urls=http://127.0.0.1:2379 \
  --advertise-client-urls=http://127.0.0.1:2379 \
  --listen-peer-urls=http://127.0.0.1:2380 \
  --initial-advertise-peer-urls=http://127.0.0.1:2380 \
  --initial-cluster=default=http://127.0.0.1:2380
```

## Start service

From the `xllm-service/` directory, start the combined HTTP/RPC entry point:

```bash
./build/xllm_service/xllm_master_serving \
  --etcd_addr=127.0.0.1:2379 \
  --etcd_namespace=demo \
  --http_server_port=8888 \
  --rpc_server_port=8889 \
  --load_balance_policy=RR --block_size=128 \
  --tokenizer_path=/path/to/Qwen3.8-27B
```

`tokenizer_path` must contain the tokenizer configuration for the engines' model. HTTP accepts client requests; RPC communicates with engines. The HTTP port may remain closed until a complete instance group registers. Engines must be able to reach the RPC port; in PD mode, Decode returns all generated tokens, including the first, through this port.

For local checks, `dist/bin/xllm_http_serving` accepts `--port` for immediate HTTP access and `--rpc_server_port` for engine callbacks. Use distinct ports. `dist/bin/xllm_rpc_serving` accepts `--port` or `--listen_addr` for RPC only. All entry points use the same tokenizer and etcd flags.

## Start engines

For a P/D deployment, follow [the Qwen3.8-27B image chat example](/en/features/disagg_pd/). It starts one four-device Prefill instance and one four-device Decode instance, then sends a generated image and a question through this gateway.

For an instance that performs both phases locally, start your model as described in [Launch xLLM](/en/getting_started/launch_xllm/) and add `--enable_service_routing=true --instance_role=DEFAULT --etcd_addr=127.0.0.1:2379 --etcd_namespace=demo`. Additional DEFAULT instances use separate devices and ports.

## Send a request

Once the group has registered, check the model ID with `curl -fsS http://127.0.0.1:8888/v1/models`. Run the [image and text request](/en/features/disagg_pd/#send-an-image-and-text-through-the-gateway) against this same gateway. It generates a red PNG locally and asks Qwen3.8-27B to identify its color.

The gateway returns parsed reasoning in `message.reasoning` or, when streaming, `delta.reasoning`, just like the direct xLLM endpoint. You can include the returned assistant message in the next request’s `messages`.

## Useful service flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `server_host` | empty | Bind address shared by HTTP and RPC listeners |
| `http_server_port` / `rpc_server_port` | 8888 / 8889 | Client and engine-facing ports |
| `http_server_num_threads` / `rpc_server_num_threads` | 32 / 32 | Listener thread counts |
| `http_server_max_concurrency` / `rpc_server_max_concurrency` | 128 / 128 | Request concurrency limits |
| `http_server_idle_timeout_s` / `rpc_server_idle_timeout_s` | -1 / -1 | Idle connection timeout; -1 disables it |
| `etcd_namespace` | empty | Isolates registration and coordination keys |
| `load_balance_policy` | RR | Scheduling policy |

Set `ENABLE_XLLM_DEBUG_LOG=1` when starting service to enable its debug logs.

For optional cache-aware routing, continue with [KV events and CAR](/en/xllm_service/kv_events/).
