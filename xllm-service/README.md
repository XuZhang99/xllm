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


## 1. Project Overview
**xLLM-service** is a service-layer framework developed based on the **xLLM** inference engine, providing efficient, fault-tolerant, and flexible LLM inference services for clustered deployment.

xLLM-service targets to address key challenges in enterprise-level service scenarios:

- How to ensure the SLA of online services and improve resource utilization of offline tasks in a hybrid online-offline deployment environment.

- How to react to changing request loads in actual businesses, such as fluctuations in input/output lengths.

- Resolving performance bottlenecks of multimodal model requests.

- Ensuring high reliability of computing instances.

---

## 2. Key Features
With management of computing resource pools, intelligent scheduling and preemption of hybrid requests, and real-time monitoring of computing instances, xLLM-service achieves the following key features:

- Unified scheduling of online and offline requests, with preemptive execution for online requests and best-effort execution for offline requests.

- Adaptive dynamic allocation of PD ratios, supporting efficient switching of instance PD roles.

- EPD three-stage disaggregation for multimodal requests, with intelligent resource allocation for different stages.

- Fault-tolerant architecture, fast detection of instance error and automatic rescheduling for interrupted requests. 

---

## 3. Core Architecture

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


## 4. Quick Start

Use Linux, CMake 3.27 or newer, Ninja, Git and a C++20 compiler. Start from the service directory or a copy of it. Supply the matching *XLLMCommon* install prefix and a bootstrapped vcpkg checkout. The prefix contains `lib/cmake/XLLMCommon/XLLMCommonConfig.cmake`. Use the same architecture, libstdc++ ABI and dependency versions as the SDK.

The service manifest pins the package baseline. CMake fetches brpc, cpprestsdk, etcd-cpp-apiv3 and xxHash at the commits in `third_party/CMakeLists.txt`. The service consumes the installed tokenizer and template libraries. It needs no Rust compiler, PyTorch or accelerator runtime.

```bash
export VCPKG_ROOT=/path/to/vcpkg
export XLLM_PREFIX=/path/to/installed/sdk
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$XLLM_PREFIX" -DBUILD_TESTING=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
cmake --install build --component service --prefix "$PWD/dist"
```

The `service` component installs all three binaries under `dist/bin`. Tests are optional. Omit `-DBUILD_TESTING=ON` and the CTest step for a runtime build. CMake rejects a mismatched `-DUSE_CXX11_ABI` or `-DXLLM_SERVICE_EXPECTED_REVISION`.

To package a release, set `-DXLLM_SERVICE_EXPECTED_REVISION=<full-commit>` and `-DXLLM_SERVICE_WHEEL=/absolute/path/to/engine.whl` during configuration, then run `cmake --build build --target service_release`. The target checks the SDK against the wheel and packages the wheel, service binaries, build information and checksums in one tar archive. See the [build and rollback instructions](docs/paired_release.md) and the [Ascend 910B validation results](docs/migration_validation.md).

For an offline build, preinstall the manifest dependencies and pass the following options to the same configure command. Each source directory must contain the corresponding pinned revision.

```bash
-DVCPKG_MANIFEST_INSTALL=OFF -DVCPKG_INSTALLED_DIR=/opt/vcpkg_installed \
-DFETCHCONTENT_FULLY_DISCONNECTED=ON \
-DFETCHCONTENT_SOURCE_DIR_BRPC=/opt/deps/brpc \
-DFETCHCONTENT_SOURCE_DIR_CPPRESTSDK=/opt/deps/cpprestsdk \
-DFETCHCONTENT_SOURCE_DIR_ETCD_CPP_APIV3=/opt/deps/etcd_cpp_apiv3 \
-DFETCHCONTENT_SOURCE_DIR_XXHASH=/opt/deps/xxHash
```

For deployment and configuration, see the [xLLM Service guide](https://docs.xllm-ai.com/en/xllm_service/getting_started/).

---

## 5. Community & Support

If you encounter any issues along the way, you are welcomed to submit reproducible steps and log snippets in the project's Issues area, or contact the xLLM Core team directly via your internal Slack.

---

## 6. License

[Apache License](../LICENSE)
