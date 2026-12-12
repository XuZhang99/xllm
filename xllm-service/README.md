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

Use Linux with CMake 3.27 or later, a C++20 compiler, vcpkg, the etcd C++ client and the matching XLLMCommon SDK. Run these commands in `xllm-service/`. To copy the sources to another machine, use `cp -RL` so the version and license symlinks become regular files.

```bash
export VCPKG_ROOT=/path/to/vcpkg
export CMAKE_PREFIX_PATH="/path/to/installed/sdk${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
python setup.py bdist_wheel
python -m pip install dist/xllm_service-*.whl
```

To build the combined, HTTP and RPC servers and run the tests, use CMake directly.

```bash
cmake -S . -B build/service -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/service --parallel 8
ctest --test-dir build/service --output-on-failure
cmake --install build/service --component service --prefix "$PWD/dist"
```

For a paired release, configure with `-DXLLM_SERVICE_EXPECTED_REVISION=<full-commit>` and `-DXLLM_SERVICE_WHEEL=/absolute/path/to/engine.whl`, then run `cmake --build build/service --target service_release`. This verifies the SDK against the engine wheel and packages the wheel, three servers, runtime libraries, build metadata and checksums. See the [build and rollback instructions](docs/paired_release.md) and the [Ascend 910B validation results from December 12](docs/migration_validation.md).

Run `xllm-service` to start the installed gateway. For deployment and configuration, see the [xLLM Service guide](https://docs.xllm-ai.com/en/xllm_service/getting_started/).

---

## 5. Community & Support

If you encounter any issues along the way, you are welcomed to submit reproducible steps and log snippets in the project's Issues area, or contact the xLLM Core team directly via your internal Slack.

---

## 6. License

[Apache License](./LICENSE)
