# Service migration validation

This record covers the paired release and rollback on a shared Ascend 910B host on 2026-12-12. Each isolated run checked for idle devices before launch. No production traffic was redirected.

The final pair matched the original text and image contracts, passed all 189 service tests and completed a rollback to M0. The prefill/decode load test recorded zero failures in 6,144 measured requests per version. The [existing DEFAULT route failures](#existing-limitation-on-the-default-route) remain open. [Startup failures](#startup-failures-before-traffic) and [tail latency variation](#trial-results) limit the conclusions about production readiness.

## Reproduce the release

Use the [paired release procedure](paired_release.md) with the implementation commit below. The report is committed separately so that the exact tested revision can be named. The producer used Linux aarch64, Python 3.12.13, GCC 12.3.1, CMake 3.31.12, C++20 and the new libstdc++ ABI. The Ascend environment provided Torch 2.10.0, torch-npu 2.10.0.post7 and CANN 9.3.0. The build used `python setup.py install --device npu --tilelang-jobs 8`, `MAX_JOBS=32`, `OPS_CPU_NUMBER=32` and `SKIP_EXPORT=1` on the engine host. This skips the optional Python export module. The native executable and both SDK packages are included.

| Bundle | Service source | Engine source | SDK |
| --- | --- | --- | --- |
| M0 rollback | `5a4c28f5c32492e3811be45f06b5297909c9c245` | `be818328d4dbd48d936607c5821a77ed1626ff1f` | Original native SDK and service Rust shared library |
| M6 release | `067857958725ce61c6b161e2db9e8679e20aac9b` | Same commit | XLLMCommon and XLLMNative from the wheel |

The rollback entries describe the original [M0](https://github.com/xLLM-AI/xllm/pull/3055) test artifacts. General cross-version compatibility was outside this exercise.

| Pair | File | MiB | SHA-256 |
| --- | --- | --- | --- |
| M0 | Release archive | 342.01 | `851a3fa53b2703ce058ba5e5d121fdc58ed1281a1b0847c82064fdda8585897d` |
| M0 | Wheel | 238.90 | `b927ff426f378cdba75bdc6d58516429529e33735d36c47fe96c2ac2eca9a0af` |
| M0 | Installed engine | 549.49 | `d3c1d72b1471297bf0b516f5a90bc7dc531d7a7601fad90dac22be5b2fe85e6c` |
| M0 | Master | 97.85 | `53b72214e60d4fc8d27f70bb96882ab15a02ec2b3ba39c4604f2f097800f126a` |
| M6 | Release archive | 565.18 | `92135113ab3b6733b58d01bb017fe01c2fc9f9410b9482e8656efdf859e5acd0` |
| M6 | Wheel | 248.57 | `c51db66751fab7f004c6d127b48c1518320a443947bc4de05bbb1066f559e8d8` |
| M6 | Installed engine | 549.54 | `fd0fab7e44697e1c5bbf7327c7344216cf95e6098988a58ea2117263d44f81eb` |
| M6 | HTTP | 105.53 | `73842cffff1333c5b4c62007459010772613d6ecbb11a9c81d392cf9f5eea4c6` |
| M6 | Master | 105.53 | `f7e570e16b86be19b514ea1616ea3264859a1b58eeac7467f137436c61848eac` |
| M6 | RPC | 105.53 | `afb7fcdb9fe9e4e74670e46d84f86c56455d7b16606b208687a7387073e89072` |

M0's rollback archive contains the master, its Rust shared library, the old wheel and the deployment configuration. M6 includes all three service binaries and links the Rust tokenizer statically. The common static archives total 36.86 MiB before wheel compression. Repackaging the same inputs twice produced the same archive digest.

| Measurement | Elapsed | Conditions |
| --- | --- | --- |
| M0 service | 225.20 s | Master, tests and baseline executable with prepared dependencies |
| Initial M6 engine install | 2,641 s | Trial release with kernel compilation and prepared dependencies |
| Final M6 engine install | 310 s | Incremental rebuild after the decoder change |
| Final isolated service | 4.19 s configure, 119.59 s build | Clean build directory, three binaries and tests, 16 jobs, cached dependencies |

The build used ccache. Different target sets and cache states limit build-time comparisons. The installed wheel's SDK and service used Protobuf 3.21.12.0 and Abseil 20230802. The service compiler used `-O3 -DNDEBUG` with `_GLIBCXX_USE_CXX11_ABI=1`. The measured deployment covers Linux aarch64 with this ABI.

## Installation and CPU checks

* All 189 registered service tests passed at each milestone from M1 through M6. Independent programs consumed the relocated SDK and exercised bounded blocking, move-only queue entries, slice, JSON, timer, UUID, environment and namespace behavior. The native extension consumer still worked alongside the common package. Each of 57 installed common headers compiled as the first include.
* Standalone suites passed 50 API codec, 27 tokenizer and 42 engine template checks. Additional checks covered 9 RPC, 10 HTTP, 5 tokenizer and 11 Anthropic JSON cases. Wire codes 6, 7 and 8 map to HTTP 503, 404 and 429. Unknown values produce HTTP 500 without narrowing the original wire value.
* The isolated build used an archive of `xllm-service`, the relocated common SDK and declared dependencies. The run used a prepared vcpkg tree and local mirrors of pinned upstream dependencies. The compiler input audit covered 3,803 unique files. It found no producer source or build inputs. Only `http_service.proto` and `rpc_service.proto` generated local implementations. The common package supplied 24 schemas. Each executable defined the sampled chat, common and Anthropic descriptors and the Rust encode, decode, decoder-query and free symbols once.
* All three binaries started, answered probes and shut down cleanly. The service loaded no Torch, Ascend, ATB or Rust shared library. The host's LevelDB configuration required `libtcmalloc.so.4` and `libunwind.so.8`. Real etcd 3.6.1 checks exercised authentication, separate namespaces, keepalive, watch notifications, registration recovery, lease expiry and shutdown.
* Negative checks rejected mismatched ABI or revision, a missing revision, Debug or development settings and an old wheel. Replacing just the API codec archive in a disposable SDK while keeping its revision caused packaging to fail. The same check rejected the older `librust_tokenizers.a` after the decoder change.

## Behavior under test

| Area | Contract |
| --- | --- |
| Protocol | Use the installed schemas and a single descriptor library. Keep the two service-owned schemas local. Preserve M0's wire status handling for 6, 7, 8 and unknown values. |
| Tokenizer selection | Prefer an existing `tokenizer.json` and use its full path. Otherwise honor the configured model family. Template resolution checks `chat_template.json`, then `chat_template.jinja`, then the tokenizer configuration. |
| Encoding | The service uses local tokenizer instances with `proxy=false`. Fast encoding uses the JSON post-processor for special tokens. Template rendering retains the original token settings. The pool warms each member before lending it and bounds concurrency by its capacity. |
| Jinja | Preserve message blocks, tool calls, tool results, Anthropic thinking, signatures and redactions in the gateway adapter. Track explicit nulls separately from absent fields. The engine retains its null-as-missing policy. Test fixed rendering time and concurrent reuse. |
| DeepSeek V4 | Keep the C++ renderer, model-specific text projection and raw tool arguments. Encode the resulting prompt with `add_special_tokens=false` so that the prompt contains one BOS. |

The Qwen3-8B replay fixes the model, tokenizer, template, request corpus, arguments, ports and namespace. The original engines chose random seeds at startup. `openai_system_fingerprint` hashes the engine options and model arguments, including the seed and etcd namespace. A first restart of the unchanged M0 pair exposed this difference. The repeatable configuration uses seeds `553350171` for the direct engine, `164037881` for prefill and `662569212` for decode in namespace `service-migration-m0-complete-20261212`. Each run has its own etcd data directory. Keep the fingerprint in comparisons.

The request corpus covers chat, streaming chat, reasoning, tools, text completions, Anthropic messages with and without streaming, invalid temperature and malformed content. Normalize generated IDs, signature identifiers and creation times per response. Compare the rest of the parsed responses, including field presence, order of SSE events, status, content type, text, usage and termination. Compare rendered bytes, encoded IDs, decoded text and model file hashes independently.

## Host-side model results

### Cold start investigation

The first two full M6 measurements at `d53f4802447237f7ff3520f72f13ffa68594ea53` took 3.07 s each to reach RPC readiness, against 1.83 s on the first restored M0. Logs placed the extra time between tokenizer construction and template selection. The C++ tokenizer parsed the full vocabulary JSON for each pool member to decide whether the decoder used ByteLevel. Its Rust backend parsed the file again. The final version queries the decoder that the backend loaded and visits children of Sequence decoders.

Two consumers of the installed SDK compared the length and bytes of `decode_token` for all 151,669 vocabulary entries in each of five configurations. The original Qwen decoder, a sequence, a nested sequence, a sequence without ByteLevel and an absent decoder matched the earlier implementation. The median cost to initialize and warm four tokenizer instances changed from 2.665 s to 1.609 s in four processes per revision pinned to the same core.

### Prompt, token and latency checks

* Fast (Qwen3-8B), SentencePiece (Wan) and TikToken (GPT-2) matched the original service in 42 encode/decode cases. Each model used seven inputs with special-token insertion on and off, including empty input, Unicode and literal special tokens. An independent clone produced the same IDs. Six callers exercised a pool with capacity two.
* The four Qwen prompts and eight tokenizer examples matched the baseline. Eight DeepSeek V4 examples matched on prompt bytes and token IDs using the model tokenizer. The concurrent Jinja check reused one renderer from eight threads with a fixed clock, alternating explicit null and absent values.
* Request fixture SHA-256 is `718ec1997dc7c3c8c3433e2c1f57847cebfe85a5d06ff185ca97baf24e9dcdce`. The Qwen3-8B comparisons checked all 12 model and configuration files. SHA-256 of `tokenizer.json` is `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. The Qwen template comes from `tokenizer_config.json` with SHA-256 `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`.

The CPU benchmark pinned eight successive processes to CPU 191 in M0, M6, M6, M0, M6, M0, M0, M6 order. Each process ran 1,024 iterations of each of four prompts with parallel tokenization disabled. Times below are p50 / p95 / p99 in microseconds. Each pair contributed 16,384 observations per operation.

| Prompt | Pair | Render (µs) | Encode (µs) |
| --- | --- | --- | --- |
| All prompts | M0 | 137.70 / 255.57 / 270.02 | 55.40 / 318.98 / 330.83 |
| All prompts | M6 | 102.57 / 214.74 / 227.70 | 53.96 / 309.16 / 323.78 |
| Text | M0 | 137.96 / 142.06 / 155.54 | 57.30 / 60.19 / 68.59 |
| Text | M6 | 103.08 / 106.44 / 123.32 | 55.13 / 57.56 / 69.14 |
| Unicode | M0 | 100.27 / 103.26 / 116.93 | 42.30 / 44.50 / 49.52 |
| Unicode | M6 | 67.88 / 70.12 / 80.24 | 40.56 / 42.57 / 50.48 |
| Reasoning | M0 | 137.43 / 141.85 / 155.80 | 50.93 / 53.54 / 63.15 |
| Reasoning | M6 | 102.00 / 105.14 / 117.64 | 48.74 / 51.00 / 58.40 |
| Tool history | M0 | 252.25 / 266.90 / 282.00 | 311.74 / 329.34 / 344.52 |
| Tool history | M6 | 212.47 / 224.80 / 240.16 | 306.45 / 321.51 / 335.46 |

All four median rendering times decreased. Across processes the mixed-prompt median ranged from 136.96 to 138.32 µs on M0 and 102.55 to 102.59 µs on M6. Median encoding time for the same mix went from 55.40 to 53.96 µs. Tool history accounted for the longest encoding times on both builds.

## Ascend end-to-end results

| Path | Observed behavior of both pairs |
| --- | --- |
| Qwen3-8B direct and disaggregated prefill/decode | All 18 normalized responses matched M0. Each path returned 200 on seven valid requests and 400 for negative temperature. Malformed content produced 400 on the direct engine and 500 through the gateway. |
| Qwen3.8-27B multimodal | The Python VLM used two ranks each for prefill and decode. Red and blue 224 × 224 PNGs returned the requested color in ordinary and streaming mode. All four responses matched, with 89 prompt tokens, two output tokens and stream termination on both streaming requests. |
| Cancellation and timeouts | Closing a stream or imposing a 5 ms client deadline generated one cancellation each. The next request returned 200 with usage and `[DONE]`. Suspending the test prefill process for a 1 s RPC deadline produced the same 503 body in 1002.7 ms and 1002.0 ms. Resuming it restored normal responses. |
| Decode loss | The open stream returned error code 499 followed by `[DONE]`. The gateway withdrew readiness in 23.5 s and 22.6 s respectively. Its process stayed alive. |

### Existing limitation on the DEFAULT route

The single registered `DEFAULT` engine reproduced all nine previous results, including the two invalid request responses. Non-streaming chat, reasoning, tool and Anthropic requests failed with 500 for missing structured `chat_output`. The two streaming requests returned 200 with empty streams. The plain completion succeeded. These failures were present on M0 and remain unresolved. Use the verified prefill/decode path for the chat workload. The load measurements below exclude the DEFAULT path and deliberate error cases.

## Gateway load and resources

For Qwen3-8B, start one direct engine, one prefill engine and one decode engine on separate idle NPUs. Use a four-thread gateway with round-robin routing, four sequences per batch on each engine and 2 GiB per engine for cache. Disable graphs, scheduling overlap and prefix caching. Send the system message `You are a concise assistant.` and the user message `Reply with exactly: baseline ready` with temperature zero, thinking off, streaming usage on and a 32-token output limit. Every measured response had 29 prompt tokens and three generated tokens.

The four measured starts used M0, M6, M6 and M0, in that order. Each start included a correctness replay with 512 additional streams, then three measured trials at each concurrency. All 2,048 replay streams matched the normalized baseline. Each trial used 16 warmup requests followed by 512 measured requests through the gateway. The table excludes warmup and the separate correctness replay. A closed-loop client checked the normalized response and usage in every sample. Percentiles pool the requests for that row. Throughput divides requests by total trial time.

All percentiles use the nearest rank. Latency covers the full client request. TTFT ends at first content. Observed TPOT divides the remaining time through stream termination by two, including transport and final event overhead. The following table gives p50 / p95 / p99 in milliseconds.

| Concurrency | Pair | Failures / requests | Requests/s | Latency | TTFT | Observed TPOT |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | M0 | 0 / 3,072 | 20.88 | 92.32 / 107.86 / 117.49 | 37.87 / 40.87 / 46.45 | 27.27 / 34.50 / 38.84 |
| 2 | M6 | 0 / 3,072 | 21.94 | 90.30 / 93.41 / 107.19 | 37.88 / 40.46 / 46.22 | 26.25 / 27.73 / 30.91 |
| 4 | M0 | 0 / 3,072 | 29.62 | 132.94 / 171.28 / 188.92 | 65.58 / 105.45 / 127.44 | 32.57 / 42.22 / 44.58 |
| 4 | M6 | 0 / 3,072 | 30.42 | 129.89 / 169.43 / 178.34 | 68.08 / 93.15 / 110.69 | 30.05 / 39.54 / 40.29 |

Each range below spans six trials. RSS is the resident memory of the master after a trial.

| Concurrency | Pair | Requests/s | p95 (ms) | p99 (ms) | RSS (MiB) |
| --- | --- | --- | --- | --- | --- |
| 2 | M0 | 19.41–22.25 | 92.58–112.07 | 94.16–124.20 | 234.2–234.2 |
| 2 | M6 | 21.55–22.31 | 90.71–106.18 | 91.96–109.63 | 239.7–241.0 |
| 4 | M0 | 28.60–30.37 | 168.31–177.29 | 172.94–197.50 | 234.2–234.2 |
| 4 | M6 | 29.75–31.02 | 165.33–172.14 | 168.09–183.28 | 239.7–241.0 |

Elapsed times start at master launch. RPC readiness requires a successful `Hello` response. HTTP readiness includes model loading and discovery by the gateway. Each row covers one restart.

| Start | RPC (s) | HTTP (s) | Initial RSS (MiB) | Final RSS (MiB) |
| --- | --- | --- | --- | --- |
| rollback-b | 1.76 | 55.83 | 233.5 | 234.2 |
| paired-a | 1.99 | 53.07 | 240.2 | 240.8 |
| paired-b | 1.97 | 50.18 | 239.6 | 241.0 |
| rollback-c | 1.84 | 62.07 | 233.6 | 234.2 |

Each measured start registered prefill and decode before HTTP readiness. The gateway's bRPC counters recorded 3,690 inbound requests, 3,689 TTFT samples and 11,113 inter-token samples including the replay and warmup traffic.

### Startup failures before traffic

In addition to the ready runs, 3 M0 launches and 2 M6 launches stopped before serving test traffic. The Ascend driver logged an unavailable 8 TiB shared virtual memory mapping, a failed RDMA memory allocation and a RoCE endpoint creation error. The underlying cause of the mapping failure was not established. The successful image comparison used the same four devices for both versions. The text failures also occurred on the old engine, including one recovery attempt on three alternate devices. Both versions completed the measured text runs on the original three devices without any driver or model changes. The startup table lists successful starts. During a separate M0 launch, another workload started on previously idle devices while the model was loading. The memory budget left no space for the KV cache, so that launch also stopped before traffic. HTTP failure rates cover requests made to ready instances only.

### Where time was spent

The load generator recorded each trial boundary. Each trial contained exactly 528 matching requests on the prefill and decode ranks. After discarding the 16 warmups, all 512 request IDs paired across ranks and both ranks reported identical TTFT for every ID. The table pools 1,536 samples per row. Times are in milliseconds. Engine TTFT is recorded in whole milliseconds. The engine time after the first token is the decode rank's total latency minus TTFT. Gaps are the client mean minus the engine mean over the same sample set. They include the gateway, transport, client processing and timestamp granularity.

| Start | Concurrency | Mean prefill TTFT | Prefill p50 / p95 / p99 | Mean engine time after first token | Mean client TTFT | TTFT gap | End-to-end gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rollback-b | 2 | 35.62 | 35 / 36 / 38 | 52.86 | 37.48 | 1.86 | 1.77 |
| rollback-b | 4 | 67.62 | 68 / 91 / 112 | 61.89 | 69.69 | 2.07 | 2.04 |
| paired-a | 2 | 34.74 | 35 / 36 / 37 | 53.20 | 36.79 | 2.05 | 1.94 |
| paired-a | 4 | 64.24 | 62 / 86 / 106 | 62.42 | 66.43 | 2.19 | 2.18 |
| paired-b | 2 | 36.57 | 36 / 39 / 44 | 52.25 | 39.32 | 2.75 | 2.62 |
| paired-b | 4 | 67.36 | 66 / 92 / 108 | 62.28 | 70.35 | 2.99 | 3.07 |
| rollback-c | 2 | 36.53 | 36 / 42 / 44 | 61.22 | 39.23 | 2.70 | 2.64 |
| rollback-c | 4 | 64.60 | 59 / 108 / 127 | 69.59 | 67.29 | 2.69 | 2.71 |

### Trial results

Each cell lists trials 1, 2 and 3 in order. Concurrency followed the sequence 2, 4, 4, 2, 2, 4 on each start. Engine latency comes from the decode rank. The client and engine percentiles are calculated independently over the same requests.

| Start | Concurrency | Requests/s | Client p95 (ms) | Client p99 (ms) | Engine p99 (ms) |
| --- | --- | --- | --- | --- | --- |
| rollback-b | 2 | 21.95 / 22.25 / 21.99 | 93.70 / 92.58 / 94.64 | 95.38 / 94.16 / 95.56 | 93.20 / 92.40 / 93.90 |
| rollback-b | 4 | 30.37 / 30.11 / 30.21 | 169.00 / 168.57 / 169.58 | 172.94 / 194.22 / 180.16 | 170.30 / 192.10 / 177.70 |
| paired-a | 2 | 22.16 / 21.96 / 22.31 | 92.68 / 92.67 / 90.71 | 94.11 / 93.49 / 91.96 | 92.30 / 91.40 / 90.00 |
| paired-a | 4 | 31.02 / 30.77 / 30.87 | 165.33 / 165.54 / 165.62 | 169.38 / 168.09 / 168.47 | 167.10 / 165.30 / 165.70 |
| paired-b | 2 | 21.82 / 21.87 / 21.55 | 93.66 / 93.63 / 106.18 | 96.24 / 96.52 / 109.63 | 92.60 / 93.40 / 107.20 |
| paired-b | 4 | 29.95 / 29.75 / 30.22 | 171.26 / 172.14 / 169.79 | 179.92 / 183.28 / 175.12 | 176.30 / 180.40 / 172.50 |
| rollback-c | 2 | 19.45 / 19.41 / 20.67 | 110.61 / 112.07 / 108.21 | 124.20 / 119.33 / 119.35 | 121.20 / 116.50 / 116.20 |
| rollback-c | 4 | 28.60 / 28.64 / 29.92 | 177.29 / 176.55 / 168.31 | 196.15 / 197.50 / 181.28 | 190.90 / 193.40 / 179.40 |

The two M0 starts differed substantially. At concurrency two, mean client latency rose from 90.25 to 100.38 ms between the two runs. Engine time after the first token accounted for 8.35 ms of that 10.13 ms increase. The mean client-to-engine gap grew by 0.87 ms. At concurrency four, the corresponding engine time rose from 61.89 to 69.59 ms. The last M0 run therefore pulled down the pooled baseline. The pooled throughput differences of 5.1% and 2.7% in M6's favor cannot be attributed to the migration on this shared host.

In the last concurrency-two trial of `paired-b`, 37 of 512 client requests exceeded 100 ms and 28 engine responses exceeded 100 ms. That one trial accounted for 37 of the 48 client observations above 100 ms across both M6 starts. The client p99 reached 109.63 ms and the engine p99 reached 107.20 ms. The first M6 start did not show this spike. Throughput and tail latency ranges overlapped between versions at each concurrency. The data leave the source of the engine variation open.

The final M6 master averaged 6.7 MiB more resident memory after load than M0. Even with the decoder optimization, it needed about 0.18 s longer than M0 on average to answer the RPC probe. HTTP readiness includes engine startup and varied more than the RPC probe.

## Rollout and rollback record

1. Before final cleanup, the trial build `3648d78cf612c25d74d67bf84c66b262779ff1f2` served a small synthetic replay against its paired engine in an isolated namespace. The original master, Rust library and configuration were restored. The old engine was selected from its preserved environment and checked against the recorded binary digest. The first recovery completed the reference replay. A second switch to M0 after the startup investigation supplied the opening M0 run in the table.
2. After cleanup, the final Release pair passed startup checks, two independent text runs, the routing and failure checks and the image replay. Every launch used fresh etcd state, checked all selected devices for existing processes and verified the package digests before inference. The M6 master exited with code zero on SIGTERM. The original master returned one on the same shutdown signal.
3. The final recovery repeated the checksum checks and restored the old service, engine environment, shared library and configuration as a unit. It repeated discovery, the contract comparison and the last M0 load run. These rollbacks retain the error mapping introduced in M0. No in-process fallback was used.

These were isolated test instances with generated traffic. The workload used short deterministic answers on one host. It establishes behavior and resource measurements for the tested configuration. Longer sequences, other hardware and production capacity or latency objectives require their own workload and acceptance criteria.

## Removed and retained code

* Removed the duplicated slice, queue, timer, UUID and JSON utilities, Fast, SentencePiece and TikToken implementations, private Rust wrapper and matching Cargo, Rust and SentencePiece build helpers. Removed duplicate Jinja execution and direct compilation of the engine's DeepSeek renderer, codecs and common schemas.
* Removed parent source and build paths from the service build. The service owns its two schemas, routing and protocol adapters, stateful encoders, tokenizer pool, scheduler, etcd lifecycle and network dependencies. The engine still owns model registration and accelerator-specific code.
* Retained two compatibility headers, `tokenizer/tokenizer.h` and `tokenizer/tokenizer_args.h`, for the service adapters and unchanged tests, and the test-only `proto_xllm` target name. Remove those aliases when the remaining consumers switch to the installed public names. No test directory changed.
