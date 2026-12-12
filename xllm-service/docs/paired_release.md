# Build and roll back a paired xLLM release

A release pairs the engine wheel, its C++ SDK and the three service executables. Use one clean source commit for all of them. Record the model, tokenizer, templates, routing mode, engine flags and etcd namespace alongside the deployment. Keep credentials outside the bundle.

The [migration validation report](migration_validation.md) lists tested artifact digests, behavior on each route, measurements and the results of the rollback exercise.

## Build the wheel and SDK

The example uses Linux, an Ascend engine build environment and an active Python virtual environment. Initialize the repository submodules and prepare the [engine dependencies](../../README.md) first. From the repository root, use a clean checkout with an empty `dist` directory.

```bash
set -euo pipefail
revision=$(git rev-parse HEAD)
test -z "$(git status --porcelain --untracked-files=no)"
python setup.py install --device npu --tilelang-jobs 8
wheels=("$PWD"/dist/*.whl)
test "${#wheels[@]}" -eq 1
test -f "${wheels[0]}"
wheel=${wheels[0]}
prefix=$(python -I -c 'import importlib.util; print(next(iter(importlib.util.find_spec("xllm").submodule_search_locations)))')
test -s "$prefix/lib/cmake/XLLMCommon/XLLMCommonConfig.cmake"
work=$(mktemp -d)
mkdir "$work/service"
git archive "$revision:xllm-service" | tar -xf - -C "$work/service"
```

Leave `--dev` off. The release target checks the SDK build type and development flag. The wheel includes both `XLLMNative` for engine extensions and `XLLMCommon` for service consumers. A CPU-only producer can build and install the `native_sdk` component of `cmake/common` for independent integration checks. Use the SDK from the actual wheel when making a paired release.

## Build the isolated service

Follow the [service dependency instructions](../README.md#4-quick-start). The service machine needs the matching `include`, `lib/cmake/XLLMCommon`, `lib/xllm-common` and `share/xllm-common` directories under the same prefix. Transfer the wheel as a file. The service build does not import the engine. The commands below use a bootstrapped vcpkg checkout in `VCPKG_ROOT`.

```bash
cmake -S "$work/service" -B "$work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH="$prefix" \
  -DXLLM_SERVICE_EXPECTED_REVISION="$revision" \
  -DXLLM_SERVICE_WHEEL="$wheel"
cmake --build "$work/build" --parallel 16
ctest --test-dir "$work/build" --output-on-failure
cmake --build "$work/build" --target service_release
archive="$work/build/xllm-service-$revision-$(uname -m).tar"
sha256sum "$archive"
mkdir "$work/release"
tar -xf "$archive" -C "$work/release"
(cd "$work/release" && sha256sum -c SHA256SUMS && cat build-info.txt)
```

The packager checks the engine build revision, compares the installed headers, schemas, CMake exports and static libraries with the wheel, and resolves the gateway executables' dynamic dependencies. Keep the published archive digest with the release record. Repackaging the same input bytes uses a fixed tar timestamp. Independent compiler and wheel builds can produce different bytes.

## Use the SDK from another C++ project

```cmake
find_package(XLLMCommon CONFIG REQUIRED COMPONENTS
  Base Protocol ApiCodec Tokenizer ChatTemplate)
target_link_libraries(service_frontend PRIVATE
  XLLM::base XLLM::protocol XLLM::api_codec
  XLLM::tokenizer XLLM::chat_template)
```

Request just the components used by the target. The imported targets supply C++20, the libstdc++ ABI definition, headers and link dependencies. Use `XLLMCommon_PROTO_DIR` for imports in local schemas. Do not generate a second copy of the common descriptors. The release uses the SDK's single Rust tokenizer archive. Check runtime dependencies on the destination host with `ldd` on each service binary. For example, a LevelDB package built with tcmalloc may also require libunwind.

## Deploy and roll back

1. Save the current wheel, executable hashes, dynamic libraries and configuration. Preserve the matching model files and their hashes. Verify the incoming archive digest and `SHA256SUMS` before switching traffic.
2. Install the paired wheel in a separate engine environment. Compare the installed `xllm/xllm` digest with `engine_sha256` in `build-info.txt`. Run `bin/xllm_master_serving` with the intended tokenizer path, ports and a separate test namespace. Register the matching engines and check `/v1/models` before sending traffic.
3. Send a small sample of fixed requests. Compare status, prompt bytes, token IDs, usage, tool calls, event order and stream termination. Check the service's bRPC counters, route registration, RSS and latency against a matched baseline. Evaluate repeated tail-latency changes against the service's own SLO.
4. To roll back, drain and stop the new instance group. Restore the saved service, engine, libraries and routing configuration together. Check registration and replay the same requests. Keep both sets of results for diagnosis. Use a new namespace for a side-by-side test to avoid mixing old and new engines.
