<!--
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this project except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

[English](./README.md) | [中文](./README_zh.md)


<p align="center">
    <img src="assets/xllm_service_title.png" alt="xLLM" style="width:50%; height:auto;">
</p>

## 1. 简介
**xLLM-service** 是一个基于 xLLM 推理引擎开发的服务层框架，为集群化部署提供高效率、高容错、高灵活性的大模型推理服务。

xLLM-service 旨在解决企业级服务场景中的关键挑战：
- 如何于在离线混合部署环境中，保障在线服务的SLA，提升离线任务的资源利用率。
- 如何适应实际业务中动态变化的请求负载，如输入/输出长度出现剧烈波动。
- 解决多模态模型请求的性能瓶颈。
- 保障集群计算实例的高可靠性。

--- 

## 2. 核心特性

xLLM-service 通过对计算资源池的动态管理、请求的智能调度与抢占，以及计算实例的实时监控，实现了以下核心能力：
- 在线与离线任务的统一调度，在线请求的抢占式执行，离线请求best-effort执行；
- PD比例的自适应动态调配，支持实例PD角色的高效切换；
- 多模态请求的EPD三阶段分离，不同阶段的资源智能分配；
- 多节点容错架构，快速感知实例错误信息，自动决策最优的被中断请求再调度方案。

---

## 3. 代码结构

```
xllm-service/
└── xllm_service/
    ├── chat_template/
    ├── common/
    ├── http_service/
    ├── rpc_service/
    ├── tokenizer/
    └── master.cpp
```
---


## 4. 快速开始

在 Linux 下准备 CMake 3.27 或更新版本、Ninja、Git、支持 C++20 的编译器和已初始化的 vcpkg。在 service 源码目录或其独立副本中执行命令。配套的 *XLLMCommon* 安装目录应包含 `lib/cmake/XLLMCommon/XLLMCommonConfig.cmake`，并与 service 使用相同的架构、libstdc++ ABI 和依赖版本。

service 自带的 vcpkg 清单固定了依赖基线。CMake 按 `third_party/CMakeLists.txt` 中的提交获取 brpc、cpprestsdk、etcd-cpp-apiv3 和 xxHash。service 直接链接 SDK 中的 tokenizer 和模板库，无需安装 Rust、PyTorch 或加速器运行时。

```bash
export VCPKG_ROOT=/path/to/vcpkg
export XLLM_PREFIX=/path/to/installed/sdk
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$XLLM_PREFIX" -DBUILD_TESTING=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
cmake --install build --component service --prefix "$PWD/dist"
```

`service` 安装组件将三个程序放入 `dist/bin`。仅构建服务时可省去 `-DBUILD_TESTING=ON` 和 CTest 命令。若指定的 `-DUSE_CXX11_ABI` 或 `-DXLLM_SERVICE_EXPECTED_REVISION` 与 SDK 不匹配，配置会失败。

配套发布时，在配置命令中加入 `-DXLLM_SERVICE_EXPECTED_REVISION=<完整提交号>` 和 `-DXLLM_SERVICE_WHEEL=/绝对路径/引擎.whl`，然后执行 `cmake --build build --target service_release`。此目标核对 SDK 和 wheel，将 wheel、三个服务程序、构建信息和校验文件打入同一个 tar 包。详见[配套发布与回退](docs/paired_release.md)和 [Ascend 910B 验证报告](docs/migration_validation.md)。

离线构建时，先安装清单依赖，再将以下参数追加到上述配置命令。四个源码目录应分别对应固定的提交。

```bash
-DVCPKG_MANIFEST_INSTALL=OFF -DVCPKG_INSTALLED_DIR=/opt/vcpkg_installed \
-DFETCHCONTENT_FULLY_DISCONNECTED=ON \
-DFETCHCONTENT_SOURCE_DIR_BRPC=/opt/deps/brpc \
-DFETCHCONTENT_SOURCE_DIR_CPPRESTSDK=/opt/deps/cpprestsdk \
-DFETCHCONTENT_SOURCE_DIR_ETCD_CPP_APIV3=/opt/deps/etcd_cpp_apiv3 \
-DFETCHCONTENT_SOURCE_DIR_XXHASH=/opt/deps/xxHash
```

部署和配置请参阅 [xLLM Service 中文指南](https://docs.xllm-ai.com/zh/xllm_service/getting_started/)。

---

## 5. 社区支持

如果你在xLLM的开发或使用过程中遇到任何问题，欢迎在项目的Issue区域提交可复现的步骤或日志片段。
如果您有企业内部Slack，请直接联系xLLM Core团队。

---

## 6. 许可证
[Apache License](../LICENSE)
