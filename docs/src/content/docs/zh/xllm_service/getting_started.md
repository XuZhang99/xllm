---
title: "编译与运行"
---
<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

## 准备依赖

在 Linux 下准备 CMake 3.27 或更新版本、Ninja、Git、支持 C++20 的编译器和已初始化的 vcpkg。在 service 源码目录或其独立副本中执行命令。配套的 *XLLMCommon* 安装目录应包含 `lib/cmake/XLLMCommon/XLLMCommonConfig.cmake`，并与 service 使用相同的架构、libstdc++ ABI 和依赖版本。

service 自带的 vcpkg 清单固定了依赖基线。CMake 按 `third_party/CMakeLists.txt` 中的提交获取 brpc、cpprestsdk、etcd-cpp-apiv3 和 xxHash。service 直接链接 SDK 中的 tokenizer 和模板库，无需安装 Rust、PyTorch 或加速器运行时。

使用已安装的 xLLM wheel 时，在对应的 Python 环境执行下方命令获取安装目录。也可以单独构建 `cmake/common`，再执行 `cmake --install <sdk-build> --component native_sdk --prefix <prefix>` 安装 SDK。Ascend 引擎的运行环境见[快速开始](/zh/getting_started/quick_start/)，另需安装 [etcd 服务端](https://github.com/etcd-io/etcd/releases)。

## 编译与测试 service

```bash
export VCPKG_ROOT=/path/to/vcpkg
XLLM_PREFIX=$(python -I -c 'import importlib.util; print(next(iter(importlib.util.find_spec("xllm").submodule_search_locations)))')
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$XLLM_PREFIX" -DBUILD_TESTING=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
cmake --install build --component service --prefix "$PWD/dist"
```

`service` 安装组件将三个程序放入 `dist/bin`。仅构建服务时可省去 `-DBUILD_TESTING=ON` 和 CTest 命令。若指定的 `-DUSE_CXX11_ABI` 或 `-DXLLM_SERVICE_EXPECTED_REVISION` 与 SDK 不匹配，配置会失败。

配套发布时，在配置命令中加入 `-DXLLM_SERVICE_EXPECTED_REVISION=<完整提交号>` 和 `-DXLLM_SERVICE_WHEEL=/绝对路径/引擎.whl`，然后执行 `cmake --build build --target service_release`。此目标核对 SDK 和 wheel，将 wheel、三个服务程序、构建信息和校验文件打入同一个 tar 包。

离线构建时，先安装清单依赖，再将以下参数追加到上述配置命令。四个源码目录应分别对应固定的提交。

```bash
-DVCPKG_MANIFEST_INSTALL=OFF -DVCPKG_INSTALLED_DIR=/opt/vcpkg_installed \
-DFETCHCONTENT_FULLY_DISCONNECTED=ON \
-DFETCHCONTENT_SOURCE_DIR_BRPC=/opt/deps/brpc \
-DFETCHCONTENT_SOURCE_DIR_CPPRESTSDK=/opt/deps/cpprestsdk \
-DFETCHCONTENT_SOURCE_DIR_ETCD_CPP_APIV3=/opt/deps/etcd_cpp_apiv3 \
-DFETCHCONTENT_SOURCE_DIR_XXHASH=/opt/deps/xxHash
```

## 启动 etcd

在独立终端运行。下列回环地址仅用于单机示例；多机部署需改成所有参与进程均可访问的地址。

```bash
/path/to/etcd --name=default --data-dir=/path/to/etcd-data \
  --listen-client-urls=http://127.0.0.1:2379 \
  --advertise-client-urls=http://127.0.0.1:2379 \
  --listen-peer-urls=http://127.0.0.1:2380 \
  --initial-advertise-peer-urls=http://127.0.0.1:2380 \
  --initial-cluster=default=http://127.0.0.1:2380
```

## 启动 service

在 `xllm-service/` 目录运行 HTTP/RPC 合一入口：

```bash
./build/xllm_service/xllm_master_serving \
  --etcd_addr=127.0.0.1:2379 \
  --etcd_namespace=demo \
  --http_server_port=8888 \
  --rpc_server_port=8889 \
  --load_balance_policy=RR --block_size=128 \
  --tokenizer_path=/path/to/Qwen3.8-27B
```

`tokenizer_path` 应包含与引擎模型一致的 tokenizer 配置。HTTP 接收客户端请求，RPC 与引擎交互。完整实例组注册前，HTTP 端口可能尚未监听。引擎必须能够访问 RPC 端口；PD 模式下，Decode 通过该端口返回首 token 及后续生成结果。

本地检查时，`dist/bin/xllm_http_serving` 用 `--port` 立即监听 HTTP，用独立的 `--rpc_server_port` 接收引擎回调。`dist/bin/xllm_rpc_serving` 只提供 RPC，通过 `--port` 或 `--listen_addr` 设置监听地址。三个入口使用相同的 tokenizer 和 etcd 参数。

## 启动引擎

P/D 分离部署请按 [Qwen3.8-27B 图文对话示例](/zh/features/disagg_pd/)启动一组四卡 Prefill 和一组四卡 Decode，再通过此网关发送一张现场生成的图片和一个问题。

若使用同一实例完成 Prefill 和 Decode，按[启动 xLLM](/zh/getting_started/launch_xllm/)启动模型，并追加 `--enable_service_routing=true --instance_role=DEFAULT --etcd_addr=127.0.0.1:2379 --etcd_namespace=demo`。启动更多 DEFAULT 实例时，为每个实例分配独立的设备和端口。

## 发送请求

实例组注册后，用 `curl -fsS http://127.0.0.1:8888/v1/models` 确认模型 ID。按[图文请求示例](/zh/features/disagg_pd/#通过网关发送图文请求)向此网关发送一张现场生成的红色 PNG 图片，让 Qwen3.8-27B 回答图片的颜色。

网关和直连 xLLM 使用相同的推理文本字段。非流式响应使用 `message.reasoning`，流式响应使用 `delta.reasoning`。下一轮请求可以把返回的 assistant 消息直接加入 `messages`。

## 常用 service 参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `server_host` | 空 | HTTP 与 RPC 共用的监听地址 |
| `http_server_port` / `rpc_server_port` | 8888 / 8889 | 客户端入口与引擎交互端口 |
| `http_server_num_threads` / `rpc_server_num_threads` | 32 / 32 | 监听线程数 |
| `http_server_max_concurrency` / `rpc_server_max_concurrency` | 128 / 128 | 请求并发上限 |
| `http_server_idle_timeout_s` / `rpc_server_idle_timeout_s` | -1 / -1 | 空闲连接超时；-1 表示不启用 |
| `etcd_namespace` | 空 | 隔离注册与协调信息 |
| `load_balance_policy` | RR | 调度策略 |

缓存感知路由的配置参见 [KV events 与 CAR](/zh/xllm_service/kv_events/)。

启动 service 时设置 `ENABLE_XLLM_DEBUG_LOG=1` 可启用调试日志。
