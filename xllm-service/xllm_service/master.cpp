/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "master.h"

#include <brpc/server.h>

#include <chrono>
#include <thread>

#include "common/global_gflags.h"
#include "common/options.h"
#include "common/utils.h"
#include "http_service/service.h"
#include "rpc_service/service.h"
#include "scheduler/scheduler.h"

namespace xllm_service {
namespace {

Options service_options(ServingMode mode, int32_t http_port, int32_t rpc_port) {
  Options options;
  options.server_host(FLAGS_server_host)
      .http_port(http_port)
      .http_idle_timeout_s(mode == ServingMode::kHttp
                               ? FLAGS_idle_timeout_s
                               : FLAGS_http_server_idle_timeout_s)
      .http_num_threads(mode == ServingMode::kHttp
                            ? FLAGS_num_threads
                            : FLAGS_http_server_num_threads)
      .http_max_concurrency(mode == ServingMode::kHttp
                                ? FLAGS_max_concurrency
                                : FLAGS_http_server_max_concurrency)
      .rpc_port(rpc_port)
      .rpc_idle_timeout_s(mode == ServingMode::kRpc
                              ? FLAGS_idle_timeout_s
                              : FLAGS_rpc_server_idle_timeout_s)
      .rpc_num_threads(mode == ServingMode::kRpc ? FLAGS_num_threads
                                                 : FLAGS_rpc_server_num_threads)
      .rpc_max_concurrency(mode == ServingMode::kRpc
                               ? FLAGS_max_concurrency
                               : FLAGS_rpc_server_max_concurrency)
      .num_threads(FLAGS_num_threads)
      .max_concurrency(FLAGS_max_concurrency)
      .timeout_ms(FLAGS_timeout_ms)
      .connect_timeout_ms(FLAGS_connect_timeout_ms)
      .etcd_addr(FLAGS_etcd_addr)
      .etcd_namespace(FLAGS_etcd_namespace)
      .load_balance_policy(FLAGS_load_balance_policy)
      .car_host_hit_weight(FLAGS_car_host_hit_weight)
      .car_prefill_lambda(FLAGS_car_prefill_lambda)
      .service_name(utils::get_local_ip() + ":" + std::to_string(rpc_port))
      .detect_disconnected_instance_interval(
          FLAGS_detect_disconnected_instance_interval)
      .instance_delete_probe_timeout_ms(FLAGS_instance_delete_probe_timeout_ms)
      .instance_delete_probe_attempts(FLAGS_instance_delete_probe_attempts)
      .lease_lost_heartbeat_timeout_ms(FLAGS_lease_lost_heartbeat_timeout_ms)
      .enable_request_trace(FLAGS_enable_request_trace)
      .block_size(FLAGS_block_size)
      .kv_events_config_file(FLAGS_kv_events_config_file)
      .tokenizer_path(FLAGS_tokenizer_path)
      .internal_api_token(FLAGS_internal_api_token);

  return options;
}

bool server_endpoint(const std::string& host,
                     int32_t port,
                     butil::EndPoint* endpoint) {
  if (host.empty()) {
    *endpoint = butil::EndPoint(butil::IP_ANY, port);
    return true;
  }
  const std::string address = host + ":" + std::to_string(port);
  if (butil::str2endpoint(address.c_str(), endpoint) < 0) {
    LOG(ERROR) << "Invalid server address " << address;
    return false;
  }
  return true;
}

bool serve_http(const Options& options,
                Scheduler* scheduler,
                ServingMode mode) {
  XllmHttpServiceImpl service(options, scheduler);
  brpc::Server server;
  if (server.AddService(&service,
                        brpc::SERVER_DOESNT_OWN_SERVICE,
                        "/hello => Hello,"
                        "/v1/completions => Completions,"
                        "/v1/chat/completions => ChatCompletions,"
                        "/v1/messages => AnthropicMessages,"
                        "/v1/embeddings => Embeddings,"
                        "/v1/models => Models,"
                        "/metrics => Metrics,"
                        "/v1/internal/kv-cache/query => KVCacheQuery,") != 0) {
    LOG(ERROR) << "Failed to add HTTP service";
    return false;
  }

  brpc::ServerOptions http_options;
  http_options.idle_timeout_sec = options.http_idle_timeout_s();
  http_options.num_threads = options.http_num_threads();
  http_options.max_concurrency = options.http_max_concurrency();
  butil::EndPoint endpoint;
  if (!server_endpoint(options.server_host(), options.http_port(), &endpoint)) {
    return false;
  }

  // The master advertises HTTP readiness only while it can route requests.
  bool running = false;
  while (!brpc::IsAskedToQuit()) {
    const bool ready =
        mode == ServingMode::kHttp || scheduler->has_available_instances();
    if (ready && !running) {
      if (server.Start(endpoint, &http_options) == 0) {
        LOG(INFO) << "HTTP server started on " << endpoint;
        running = true;
      } else {
        LOG(ERROR) << "Failed to start HTTP server on " << endpoint;
        if (mode == ServingMode::kHttp) {
          return false;
        }
      }
    } else if (!ready && running) {
      LOG(WARNING) << "No available instances, stopping HTTP server.";
      server.Stop(0);
      server.Join();
      running = false;
    }

    const auto end_time =
        std::chrono::steady_clock::now() +
        std::chrono::seconds(FLAGS_readiness_check_interval_s);
    while (!brpc::IsAskedToQuit() &&
           std::chrono::steady_clock::now() < end_time) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  if (running) {
    server.Stop(0);
    server.Join();
  }
  return true;
}

}  // namespace

int run_service(int argc, char* argv[], ServingMode mode) {
  gflags::SetCommandLineOptionWithMode(
      "graceful_quit_on_sigterm", "true", gflags::SET_FLAGS_DEFAULT);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;

  const int32_t http_port =
      mode == ServingMode::kHttp ? FLAGS_port : FLAGS_http_server_port;
  const int32_t rpc_port =
      mode == ServingMode::kRpc ? FLAGS_port : FLAGS_rpc_server_port;
  butil::EndPoint rpc_endpoint;
  if (mode == ServingMode::kRpc && !FLAGS_listen_addr.empty()) {
    if (butil::str2endpoint(FLAGS_listen_addr.c_str(), &rpc_endpoint) < 0) {
      LOG(ERROR) << "Invalid listen address " << FLAGS_listen_addr;
      return 1;
    }
  } else if (!server_endpoint(FLAGS_server_host, rpc_port, &rpc_endpoint)) {
    return 1;
  }
  if (mode != ServingMode::kRpc && (http_port == rpc_endpoint.port ||
                                    !utils::is_port_available(http_port))) {
    LOG(ERROR) << "HTTP port " << http_port
               << " is unavailable or also used by RPC";
    return 1;
  }
  if (!utils::is_port_available(rpc_endpoint.port)) {
    LOG(ERROR) << "RPC port " << rpc_endpoint.port << " is unavailable";
    return 1;
  }

  // Even HTTP-only clients need the RPC callback registered with etcd.
  const Options options = service_options(mode, http_port, rpc_endpoint.port);
  Scheduler scheduler(options);
  XllmRpcService rpc_service(options, &scheduler);
  brpc::Server rpc_server;
  if (rpc_server.AddService(&rpc_service, brpc::SERVER_DOESNT_OWN_SERVICE) !=
      0) {
    LOG(ERROR) << "Failed to add RPC service";
    return 1;
  }

  brpc::ServerOptions rpc_options;
  rpc_options.idle_timeout_sec = options.rpc_idle_timeout_s();
  rpc_options.num_threads = options.rpc_num_threads();
  rpc_options.max_concurrency = options.rpc_max_concurrency();
  if (rpc_server.Start(rpc_endpoint, &rpc_options) != 0) {
    LOG(ERROR) << "Failed to start RPC server on " << rpc_endpoint;
    return 1;
  }
  LOG(INFO) << "Xllm rpc server started on: " << rpc_endpoint;
  if (mode == ServingMode::kRpc) {
    rpc_server.RunUntilAskedToQuit();
    return 0;
  }

  const bool ok = serve_http(options, &scheduler, mode);
  rpc_server.Stop(0);
  rpc_server.Join();
  return ok ? 0 : 1;
}

}  // namespace xllm_service
