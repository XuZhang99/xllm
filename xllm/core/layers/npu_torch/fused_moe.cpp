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

#include "fused_moe.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "framework/config/kernel_config.h"
#include "framework/config/scheduler_config.h"
#include "framework/parallel_state/mega_moe_comm_resource.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/ops_api.h"
#include "util/utils.h"

namespace xllm {
namespace layer {

namespace {

// Normalize dp_global_token_nums for MoE collectives. Under dp>1 an empty
// dp_rank is padded with a single fake token by worker_impl (see the empty
// shard padding path in WorkerImpl::execute_model) but dp_global_token_nums
// still reports 0 for that rank. Passing this list into
// parallel_state::gather (an allgather_base) would fail
// CHECK_EQ(local_rows, token_num_list[rank]) on the padded rank. All ranks
// apply the same 0->1 normalization so the token list stays consistent across
// the DP group; the fake row is later dropped by the per-rank slice back.
std::vector<int32_t> make_moe_dp_token_nums(
    const std::vector<int32_t>& dp_global_token_nums) {
  std::vector<int32_t> normalized = dp_global_token_nums;
  for (int32_t& token_num : normalized) {
    if (token_num == 0) {
      token_num = 1;
    }
  }
  return normalized;
}

constexpr int64_t kMegaMoeMaxTokens = 4096;

// Generic local tensor helpers.
torch::Tensor get_tensor_with_weight_suffix(const StateDict& state_dict,
                                            const std::string& tensor_name) {
  auto tensor = state_dict.get_tensor(tensor_name);
  if (!tensor.defined()) {
    tensor = state_dict.get_tensor(tensor_name + ".weight");
  }
  return tensor;
}

torch::Tensor slice_expert_weights(const torch::Tensor& weight,
                                   int64_t start_expert_id,
                                   int64_t num_experts_per_rank) {
  return weight
      .slice(0, start_expert_id, start_expert_id + num_experts_per_rank)
      .contiguous();
}

std::optional<std::string> resolve_moe_quant_method(
    const QuantArgs& quant_args,
    const StateDict& state_dict) {
  // resolve quant type by first expert.
  static const std::vector<std::vector<std::string>> kExpertPrefixGroups = {
      {"experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"},
      {"experts.0.w1", "experts.0.w3", "experts.0.w2"}};
  std::optional<std::string> first_quant;
  for (const auto& local_prefix_group : kExpertPrefixGroups) {
    if (auto quant = quant_args.get_quant_method_from_prefixes(
            state_dict.prefix(), local_prefix_group);
        quant.has_value()) {
      if (!first_quant.has_value()) {
        first_quant = quant;
      } else {
        CHECK_EQ(first_quant.value(), quant.value())
            << "Experts have different quant type in same layer: "
            << first_quant.value() << " vs " << quant.value();
      }
    }
  }
  if (!first_quant.has_value()) {
    const auto quantize_type = to_lower_copy(quant_args.quantize_type());
    if (quantize_type == "w4a8_dynamic") {
      first_quant = quantize_type;
    }
  }
  return first_quant;
}

bool is_w4a8_dynamic_quant_method(
    const std::optional<std::string>& quant_method) {
  return quant_method.has_value() && quant_method.value() == "w4a8_dynamic";
}

bool is_supported_dynamic_moe_quant_method(
    const std::optional<std::string>& quant_method) {
  return is_w8a8_dynamic_quant(quant_method) ||
         is_w4a8_dynamic_quant_method(quant_method);
}

bool has_effective_swiglu_limit(double swiglu_limit) {
  return std::isfinite(swiglu_limit) && swiglu_limit > 0.0 &&
         swiglu_limit < 1000000.0;
}

torch::ScalarType dynamic_quant_supported_dtype(
    torch::ScalarType preferred_dtype) {
  return (preferred_dtype == torch::kFloat16 ||
          preferred_dtype == torch::kBFloat16)
             ? preferred_dtype
             : torch::kBFloat16;
}

void apply_swiglu_limit(xllm::kernel::DequantSwigluQuantParams& params,
                        double swiglu_limit) {
  if (!has_effective_swiglu_limit(swiglu_limit)) {
    return;
  }
  params.swiglu_mode = 1;
  params.clamp_limit = swiglu_limit;
  params.glu_alpha = 1.0;
  params.glu_bias = 0.0;
}

bool has_w_style_shared_expert_weights(const StateDict& state_dict) {
  static const std::vector<std::string> kSharedExpertWeightPrefixes = {
      "w1.", "w2.", "w3."};
  for (const auto& item : state_dict) {
    const std::string& name = item.first;
    for (const std::string& prefix : kSharedExpertWeightPrefixes) {
      if (name.rfind(prefix, 0) == 0) {
        return true;
      }
    }
  }
  return false;
}

// Qwen3.5-MoE fused checkpoint fallback helpers.
bool load_fused_gate_up_fallback(const StateDict& state_dict,
                                 int64_t rank,
                                 int64_t world_size,
                                 int64_t start_expert_id,
                                 int64_t num_experts_per_rank,
                                 torch::Tensor& w13) {
  auto fused_gate_up =
      get_tensor_with_weight_suffix(state_dict, "gate_up_proj");
  if (!fused_gate_up.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_EQ(fused_gate_up.size(1) % 2, 0)
        << "gate_up_proj dim1 must be even, got " << fused_gate_up.size(1);
    const int64_t full_intermediate = fused_gate_up.size(1) / 2;
    CHECK_EQ(full_intermediate % world_size, 0)
        << "gate_up_proj intermediate dim is not divisible by world_size";
    const int64_t inter_shard = full_intermediate / world_size;

    auto gate_full = fused_gate_up.slice(1, 0, full_intermediate);
    auto up_full =
        fused_gate_up.slice(1, full_intermediate, full_intermediate * 2);
    auto gate_shard =
        gate_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    auto up_shard =
        up_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    fused_gate_up = torch::cat({gate_shard, up_shard}, 1);
  }

  auto gate_up_slice = slice_expert_weights(
      fused_gate_up, start_expert_id, num_experts_per_rank);
  CHECK_EQ(w13.sizes(), gate_up_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.gate_up_proj";
  w13.copy_(gate_up_slice);
  return true;
}

bool load_fused_down_fallback(const StateDict& state_dict,
                              int64_t rank,
                              int64_t world_size,
                              int64_t start_expert_id,
                              int64_t num_experts_per_rank,
                              torch::Tensor& w2) {
  auto fused_down = get_tensor_with_weight_suffix(state_dict, "down_proj");
  if (!fused_down.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_EQ(fused_down.size(2) % world_size, 0)
        << "down_proj dim2 is not divisible by world_size";
    const int64_t down_shard = fused_down.size(2) / world_size;
    fused_down =
        fused_down.slice(2, rank * down_shard, (rank + 1) * down_shard);
  }

  auto down_slice =
      slice_expert_weights(fused_down, start_expert_id, num_experts_per_rank);
  CHECK_EQ(w2.sizes(), down_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.down_proj";
  w2.copy_(down_slice);
  return true;
}

bool load_fused_up_scale_fallback(const StateDict& state_dict,
                                  int64_t rank,
                                  int64_t world_size,
                                  int64_t start_expert_id,
                                  int64_t num_experts_per_rank,
                                  torch::Tensor& w13_scale) {
  auto fused_gate_up_scale = state_dict.get_tensor("gate_up_proj.weight_scale");
  if (!fused_gate_up_scale.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_GE(fused_gate_up_scale.dim(), 2)
        << "gate_up_proj.weight_scale dim must be >= 2, got "
        << fused_gate_up_scale.dim();
    CHECK_EQ(fused_gate_up_scale.size(1) % 2, 0)
        << "gate_up_proj.weight_scale dim1 must be even, got "
        << fused_gate_up_scale.size(1);
    const int64_t full_intermediate = fused_gate_up_scale.size(1) / 2;
    CHECK_EQ(full_intermediate % world_size, 0)
        << "gate_up_proj.weight_scale intermediate dim is not divisible by "
           "world_size";
    const int64_t inter_shard = full_intermediate / world_size;

    auto gate_full = fused_gate_up_scale.slice(1, 0, full_intermediate);
    auto up_full =
        fused_gate_up_scale.slice(1, full_intermediate, full_intermediate * 2);
    auto gate_shard =
        gate_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    auto up_shard =
        up_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    fused_gate_up_scale = torch::cat({gate_shard, up_shard}, 1);
  }

  auto gate_up_scale_slice = slice_expert_weights(
      fused_gate_up_scale, start_expert_id, num_experts_per_rank);
  if (gate_up_scale_slice.sizes() != w13_scale.sizes() &&
      gate_up_scale_slice.numel() == w13_scale.numel()) {
    gate_up_scale_slice = gate_up_scale_slice.reshape(w13_scale.sizes());
  }
  CHECK_EQ(w13_scale.sizes(), gate_up_scale_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.gate_up_proj.weight_scale";
  w13_scale.copy_(gate_up_scale_slice);
  return true;
}

bool load_fused_down_scale_fallback(const StateDict& state_dict,
                                    int64_t start_expert_id,
                                    int64_t num_experts_per_rank,
                                    torch::Tensor& w2_scale) {
  auto fused_down_scale = state_dict.get_tensor("down_proj.weight_scale");
  if (!fused_down_scale.defined()) {
    return false;
  }

  auto down_scale_slice = slice_expert_weights(
      fused_down_scale, start_expert_id, num_experts_per_rank);
  if (down_scale_slice.sizes() != w2_scale.sizes() &&
      down_scale_slice.numel() == w2_scale.numel()) {
    down_scale_slice = down_scale_slice.reshape(w2_scale.sizes());
  }
  CHECK_EQ(w2_scale.sizes(), down_scale_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.down_proj.weight_scale";
  w2_scale.copy_(down_scale_slice);
  return true;
}

}  // namespace

FusedMoEImpl::FusedMoEImpl(const ModelArgs& model_args,
                           const FusedMoEArgs& moe_args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      num_expert_group_(model_args.n_group()),
      topk_group_(model_args.topk_group()),
      hidden_size_(model_args.hidden_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      is_gated_(moe_args.is_gated),
      renormalize_(model_args.norm_topk_prob() ? 1 : 0),
      swiglu_limit_(static_cast<double>(model_args.swiglu_limit())),
      hidden_act_(model_args.hidden_act()),
      scoring_func_(model_args.scoring_func().empty()
                        ? std::string("softmax")
                        : model_args.scoring_func()),
      is_smoothquant_(quant_args.quant_method() == "smoothquant"),
      quant_args_(quant_args),
      parallel_args_(parallel_args),
      options_(options),
      tp_pg_(parallel_args.tp_group_) {
  const int64_t num_experts = num_total_experts_;
  const int64_t intermediate_size =
      static_cast<int64_t>(model_args.moe_intermediate_size());
  const std::string& topk_method = model_args.topk_method();
  int64_t ep_size = parallel_args.ep_size();
  int64_t ep_rank = 0;
  if (parallel_args.moe_tp_group_ != nullptr) {
    tp_pg_ = parallel_args.moe_tp_group_;
  }
  CHECK(tp_pg_ != nullptr) << "FusedMoE requires a valid MoE TP group.";
  if (ep_size > 1) {
    CHECK(parallel_args.moe_ep_group_ != nullptr)
        << "FusedMoE requires a valid MoE EP group when ep_size > 1.";
    ep_rank = parallel_args.moe_ep_group_->rank();
  }

  CHECK_EQ(num_experts % ep_size, 0)
      << "FusedMoE requires routed experts to be divisible by ep_size.";
  // calculate the number of experts per rank
  num_experts_per_rank_ = num_experts / ep_size;
  start_expert_id_ = ep_rank * num_experts_per_rank_;

  if (topk_method == "noaux_tc") {
    e_score_correction_bias_ = register_parameter(
        "e_score_correction_bias", torch::empty({num_experts}, options), false);
  }

  gate_ = register_module(
      "gate_proj",
      ReplicatedLinear(hidden_size_, num_experts, false, quant_args, options));
  act_ =
      register_module("act", Activation(hidden_act_, is_gated_, swiglu_limit_));
  if (n_shared_experts_ > 0) {
    /*
    The shared_experts are usually implemented using the RowParallelLinear
    layer. Typically, this output serves as the enable_result_reduction results
    for the module. If only tensor parallelism is applied, immediate
    reduction of the shared_experts output isn't necessary; instead, we perform
    the reduction once at the end of the MoE operation.
    */
    shared_experts_ =
        register_module("shared_experts",
                        DenseMLP(hidden_size_,
                                 intermediate_size * n_shared_experts_,
                                 is_gated_,
                                 false,
                                 hidden_act_,
                                 /*enable_result_reduction=*/false,
                                 quant_args,
                                 tp_pg_,
                                 options,
                                 /*module_prefix=*/"",
                                 swiglu_limit_,
                                 /*apply_fc1_sequence_parallel=*/false));
    shared_expert_gate_ = register_module(
        "shared_expert_gate",
        torch::nn::Linear(
            torch::nn::LinearOptions(hidden_size_, 1).bias(false)));
    shared_expert_gate_->weight.set_data(
        shared_expert_gate_->weight.to(options));
  }

  // create weight buffer
  const int64_t world_size = tp_pg_->world_size();
  int64_t local_intermediate_size = intermediate_size / world_size;
  local_intermediate_size_ = local_intermediate_size;
  if (is_smoothquant_) {
    auto quant_option = options_.dtype(torch::kInt8);
    auto fp_option = options_.dtype(torch::kFloat32);
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size * 2, hidden_size_},
            quant_option),
        false);
    w13_scale_ = register_parameter(
        "w13_scale",
        torch::empty({num_experts_per_rank_, local_intermediate_size * 2},
                     fp_option),
        false);
    input_smooth_ = register_parameter(
        "input_smooth",
        torch::empty({num_experts_per_rank_, hidden_size_}, fp_option),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size},
            quant_option),
        false);
    w2_scale_ = register_parameter(
        "w2_scale",
        torch::empty({num_experts_per_rank_, hidden_size_}, fp_option),
        false);
    act_smooth_ = register_parameter(
        "act_smooth",
        torch::empty({num_experts_per_rank_, local_intermediate_size},
                     fp_option),
        false);
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt4) {
    CHECK_EQ(hidden_size_ % 2, 0)
        << "Ascend int4 FusedMoE expects even hidden_size, got "
        << hidden_size_;
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size, hidden_size_},
            options_.dtype(torch::kInt8)),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_ / 2, local_intermediate_size},
            options_.dtype(torch::kInt8)),
        false);
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt8 ||
             !quant_args_.quant_descs().empty()) {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size * 2, hidden_size_},
            options_.dtype(torch::kInt8)),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size},
            options_.dtype(torch::kInt8)),
        false);
  } else {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size * 2, hidden_size_},
            options_),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size},
            options_),
        false);
  }
  initialize_mega_moe();
}

void FusedMoEImpl::validate_resolved_quant_method() const {
  if (!resolved_moe_quant_method_.has_value()) {
    return;
  }
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    if (!is_gated_ || (hidden_act_ != "silu" && hidden_act_ != "swiglu")) {
      LOG(WARNING) << "W8A8_DYNAMIC FusedMoE currently uses dequant+swiglu "
                      "path, but got is_gated="
                   << (is_gated_ ? "true" : "false")
                   << ", hidden_act=" << hidden_act_
                   << ". This may cause activation behavior mismatch.";
    }
  } else if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    CHECK(is_gated_ && (hidden_act_ == "silu" || hidden_act_ == "swiglu"))
        << "W4A8_DYNAMIC FusedMoE currently assumes gated SiLU/SwiGLU. "
        << "got is_gated=" << (is_gated_ ? "true" : "false")
        << ", hidden_act=" << hidden_act_;
    CHECK_GE(quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC group_size must be >= 0, got "
        << quant_args_.group_size();
    CHECK_EQ(quant_args_.quant_version(), "1.0.0")
        << "W4A8_DYNAMIC only supports quant_version 1.0.0, got "
        << (quant_args_.quant_version().empty() ? "<empty>"
                                                : quant_args_.quant_version());
    CHECK_LE(tp_pg_->world_size(), 16)
        << "W4A8_DYNAMIC version 1.0.0 does not support MoE TP > 16, "
        << "got " << tp_pg_->world_size();
  } else {
    LOG(FATAL) << "Unsupported MoE quant_method for NPU FusedMoE: "
               << resolved_moe_quant_method_.value();
  }
}

void FusedMoEImpl::ensure_quant_weight_layout() {
  std::vector<weight::LazyParameterSpec> specs;
  specs.reserve(18);
  auto push = [&](torch::Tensor& tensor,
                  bool& tensor_is_loaded,
                  const char* name,
                  std::vector<int64_t> sizes,
                  const torch::TensorOptions& tensor_options) {
    specs.push_back(weight::LazyParameterSpec{
        &tensor, &tensor_is_loaded, name, std::move(sizes), tensor_options});
  };

  const auto fp32_options = options_.dtype(torch::kFloat32);
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    auto w2_scale_options = options_.dtype() == torch::kBFloat16
                                ? options_.dtype(torch::kBFloat16)
                                : options_.dtype(torch::kFloat32);
    push(w13_,
         w13_is_loaded_,
         "w13",
         {num_experts_per_rank_, local_intermediate_size_ * 2, hidden_size_},
         options_.dtype(torch::kInt8));
    push(w2_,
         w2_is_loaded_,
         "w2",
         {num_experts_per_rank_, hidden_size_, local_intermediate_size_},
         options_.dtype(torch::kInt8));
    push(w13_scale_,
         w13_scale_is_loaded_,
         "w13_scale",
         {num_experts_per_rank_, local_intermediate_size_ * 2},
         fp32_options);
    push(w2_scale_,
         w2_scale_is_loaded_,
         "w2_scale",
         {num_experts_per_rank_, hidden_size_},
         w2_scale_options);
    weight::ensure_parameter_storage(this, specs);
    return;
  }

  if (!is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    return;
  }

  const int64_t w13_weight_out = local_intermediate_size_;
  const int64_t w2_weight_out = hidden_size_ / 2;
  CHECK_EQ(hidden_size_ % 2, 0)
      << "W4A8_DYNAMIC version 1.0.0 expects even hidden_size, got "
      << hidden_size_;

  push(w13_,
       w13_is_loaded_,
       "w13",
       {num_experts_per_rank_, w13_weight_out, hidden_size_},
       options_.dtype(torch::kInt8));
  push(w2_,
       w2_is_loaded_,
       "w2",
       {num_experts_per_rank_, w2_weight_out, local_intermediate_size_},
       options_.dtype(torch::kInt8));

  push(w13_scale_,
       w13_scale_is_loaded_,
       "w13_scale",
       {num_experts_per_rank_, local_intermediate_size_ * 2, 1},
       fp32_options);
  push(w2_scale_,
       w2_scale_is_loaded_,
       "w2_scale",
       {num_experts_per_rank_, hidden_size_, 1},
       fp32_options);

  if (quant_args_.group_size() > 0) {
    CHECK_EQ(hidden_size_ % quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC hidden_size must be divisible by group_size, got "
        << hidden_size_ << " and group_size=" << quant_args_.group_size();
    CHECK_EQ(local_intermediate_size_ % quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC local_intermediate_size must be divisible by "
        << "group_size, got " << local_intermediate_size_
        << " and group_size=" << quant_args_.group_size();
    push(w13_scale_second_,
         w13_scale_second_is_loaded_,
         "w13_scale_second",
         {num_experts_per_rank_,
          local_intermediate_size_ * 2,
          hidden_size_ / quant_args_.group_size()},
         fp32_options);
    push(w2_scale_second_,
         w2_scale_second_is_loaded_,
         "w2_scale_second",
         {num_experts_per_rank_,
          hidden_size_,
          local_intermediate_size_ / quant_args_.group_size()},
         fp32_options);
  }

  push(w13_scale_bias_,
       w13_scale_bias_is_loaded_,
       "w13_scale_bias",
       {num_experts_per_rank_, local_intermediate_size_ * 2, 1},
       fp32_options);
  push(w2_scale_bias_,
       w2_scale_bias_is_loaded_,
       "w2_scale_bias",
       {num_experts_per_rank_, hidden_size_, 16 / tp_pg_->world_size()},
       fp32_options);

  weight::ensure_parameter_storage(this, specs);
}

void FusedMoEImpl::resolve_quant_method_from_state_dict(
    const StateDict& state_dict) {
  resolved_moe_quant_method_ =
      resolve_moe_quant_method(quant_args_, state_dict);
  if (w4a8_dynamic_preprocessed_ &&
      is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    // Preprocessed W4A8 routed weights are already in runtime-packed layout.
    // Later checkpoint shards must not restore the load-time tensor layout.
    return;
  }
  if (is_supported_dynamic_moe_quant_method(resolved_moe_quant_method_)) {
    validate_resolved_quant_method();
    ensure_quant_weight_layout();
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt4 ||
             quant_args_.quant_method() == kQuantMethodAscendInt8 ||
             !quant_args_.quant_descs().empty()) {
    // The constructor may have used an Ascend quantized layout as a
    // model-level hint, but the actual per-weight method resolved to an
    // unsupported/non-quantized path. Restore the unquantized MoE layout so
    // load_experts can copy checkpoint weights correctly.
    std::vector<weight::LazyParameterSpec> specs;
    specs.reserve(2);
    auto push = [&](torch::Tensor& tensor,
                    bool& tensor_is_loaded,
                    const char* name,
                    std::vector<int64_t> sizes) {
      specs.push_back(weight::LazyParameterSpec{
          &tensor, &tensor_is_loaded, name, std::move(sizes), options_});
    };
    push(w13_,
         w13_is_loaded_,
         "w13",
         {num_experts_per_rank_, local_intermediate_size_ * 2, hidden_size_});
    push(w2_,
         w2_is_loaded_,
         "w2",
         {num_experts_per_rank_, hidden_size_, local_intermediate_size_});
    weight::ensure_parameter_storage(this, specs);
  }
}

void FusedMoEImpl::ensure_group_gemm_weight_layout(torch::Tensor& weight,
                                                   bool& prepared,
                                                   int64_t input_dim,
                                                   int64_t output_dim,
                                                   const char* name) {
  CHECK(weight.defined()) << name << " must be defined.";
  CHECK_EQ(weight.dim(), 3)
      << name << " must be 3D [expert, *, *], got " << weight.sizes();

  if (!prepared) {
    if (weight.size(1) == output_dim && weight.size(2) == input_dim) {
      weight.set_data(weight.transpose(1, 2));
    } else if (weight.size(1) == input_dim && weight.size(2) == output_dim) {
      // Already in grouped-matmul [expert, input, output] layout.
    } else {
      LOG(FATAL) << name << " shape " << weight.sizes()
                 << " is incompatible with grouped matmul input_dim="
                 << input_dim << " output_dim=" << output_dim;
    }
    prepared = true;
  }

  CHECK_EQ(weight.size(1), input_dim)
      << name << " grouped matmul input dim mismatch after layout prepare, got "
      << weight.sizes() << ", expected dim1=" << input_dim;
  CHECK_EQ(weight.size(2), output_dim)
      << name
      << " grouped matmul output dim mismatch after layout prepare, got "
      << weight.sizes() << ", expected dim2=" << output_dim;
}

std::pair<torch::Tensor, torch::Tensor> FusedMoEImpl::select_global_experts(
    const torch::Tensor& router_logits_2d) {
  torch::Tensor topk_weights;
  torch::Tensor topk_ids;
  // Use NPU fused kernel for simple softmax routing without bias.
  if (scoring_func_ == "softmax" && !e_score_correction_bias_.defined()) {
    xllm::kernel::MoeFusedTopkParams moe_active_topk_params;
    moe_active_topk_params.input = router_logits_2d;
    moe_active_topk_params.topk = topk_;
    moe_active_topk_params.normalize = static_cast<bool>(renormalize_);
    moe_active_topk_params.scoring_func = scoring_func_;
    std::tie(topk_weights, topk_ids) =
        xllm::kernel::moe_active_topk(moe_active_topk_params);
    topk_ids = topk_ids.to(torch::kInt32);
  } else {
    // PyTorch-based routing for sigmoid scoring, routing bias, etc.
    auto logits_f32 = router_logits_2d.to(torch::kFloat32);
    torch::Tensor routing_scores;
    if (scoring_func_ == "sigmoid") {
      routing_scores = torch::sigmoid(logits_f32);
    } else {
      routing_scores = torch::softmax(logits_f32, /*dim=*/-1);
    }

    auto choice_scores = routing_scores;
    if (e_score_correction_bias_.defined()) {
      choice_scores = choice_scores + e_score_correction_bias_;
    }

    auto topk_result = torch::topk(choice_scores,
                                   topk_,
                                   /*dim=*/-1,
                                   /*largest=*/true,
                                   /*sorted=*/false);
    topk_ids = std::get<1>(topk_result).to(torch::kInt32).contiguous();
    topk_weights = routing_scores.gather(
        /*dim=*/1, topk_ids.to(torch::kLong).contiguous());

    if (renormalize_) {
      topk_weights = topk_weights / (topk_weights.sum(-1, true) + 1e-6);
    }
    topk_weights = topk_weights.contiguous();
  }

  return std::make_pair(topk_weights.contiguous(), topk_ids.contiguous());
}

torch::Tensor FusedMoEImpl::select_experts(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& router_logits_2d,
    SelectedExpertInfo& selected_expert_info) {
  auto [topk_weights, topk_ids] = select_global_experts(router_logits_2d);

  const int64_t local_expert_start = start_expert_id_;
  const int64_t local_expert_end = local_expert_start + num_experts_per_rank_;
  if (parallel_args_.ep_size() > 1) {
    // The routing op uses global expert ids, but this rank only contributes
    // outputs for its active expert range.
    auto local_expert_mask = torch::logical_and(topk_ids >= local_expert_start,
                                                topk_ids < local_expert_end);
    topk_weights = topk_weights * local_expert_mask.to(topk_weights.dtype());
  }

  xllm::kernel::MoeInitRoutingV2Params moe_init_routing_params;
  moe_init_routing_params.x = hidden_states_2d;
  moe_init_routing_params.expert_idx = topk_ids;
  moe_init_routing_params.scale = std::nullopt;
  moe_init_routing_params.offset = std::nullopt;
  moe_init_routing_params.active_num = hidden_states_2d.size(0) * topk_;
  moe_init_routing_params.expert_capacity = 0;
  moe_init_routing_params.expert_num = num_total_experts_;
  moe_init_routing_params.drop_pad_mode = 0;
  moe_init_routing_params.expert_tokens_num_type = 1;
  moe_init_routing_params.expert_tokens_num_flag = true;
  moe_init_routing_params.row_idx_type = 0;
  std::vector<int64_t> expert_range = {local_expert_start, local_expert_end};
  moe_init_routing_params.active_expert_range = expert_range;
  moe_init_routing_params.quant_mode = -1;
  // TODO: NPU moe_init_routing_v2 is equivalent to moe_gen_idx +
  // moe_expand_input (and the token_count/cusum outputs) on other backends.
  auto [expand_hidden_states, expand_row_ids, group_list, dynamic_scale] =
      xllm::kernel::moe_init_routing_v2(moe_init_routing_params);
  (void)dynamic_scale;
  CHECK_EQ(group_list.size(0), num_experts_per_rank_)
      << "npu_moe_init_routing_v2 returned " << group_list.size(0)
      << " groups, expected local experts " << num_experts_per_rank_
      << " for active expert range [" << local_expert_start << ", "
      << local_expert_end << ")";

  // collect the selected tensor
  selected_expert_info.reduce_weight = topk_weights;
  selected_expert_info.combine_idx = expand_row_ids.abs();
  selected_expert_info.token_count_slice = group_list.to(torch::kInt64);
  selected_expert_info.cusum_token_count = group_list;
  return expand_hidden_states;
}

void FusedMoEImpl::initialize_mega_moe() {
  if (!::xllm::KernelConfig::get_instance().enable_mega_moe()) {
    return;
  }
  CHECK_GT(parallel_args_.ep_size(), 1) << "mega_moe requires ep_size > 1";
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "mega_moe requires moe_ep_group";
  CHECK(xllm::kernel::has_mega_moe()) << "aclnnMegaMoe symbol not available";
  CHECK(quant_args_.quant_method().empty() && quant_args_.quant_descs().empty())
      << "mega_moe only supports unquantized weights";
  CHECK_EQ(options_.dtype(), torch::kBFloat16) << "mega_moe requires bf16";

  ProcessGroup* ep_group = parallel_args_.moe_ep_group_;
  MegaMoeCommSpec comm_spec;
  comm_spec.group_name = ep_group->hccl_comm_name(/*init_comm=*/true);
  comm_spec.hccl_comm = ep_group->hccl_comm();
  comm_spec.ep_world_size = ep_group->world_size();
  comm_spec.device_index = options_.device().index();
  comm_spec.max_num_tokens_per_rank =
      ::xllm::SchedulerConfig::get_instance().max_tokens_per_batch();
  mega_moe_comm_resource_ = ep_group->acquire_mega_moe_comm_resource(comm_spec);
  mega_moe_enabled_ = true;
}

void FusedMoEImpl::ensure_mega_moe_weights() {
  if (mega_moe_w1_storage_.defined() && mega_moe_w2_storage_.defined()) {
    return;
  }
  CHECK(w13_is_loaded_ && w2_is_loaded_)
      << "MegaMoe weights must be loaded before first execution.";
  mega_moe_w1_storage_ = (w13_.size(1) == hidden_size_)
                             ? w13_.contiguous()
                             : w13_.transpose(1, 2).contiguous();
  mega_moe_w2_storage_ = (w2_.size(2) == hidden_size_)
                             ? w2_.contiguous()
                             : w2_.transpose(1, 2).contiguous();
  mega_moe_w1_list_.reserve(static_cast<size_t>(num_experts_per_rank_));
  mega_moe_w2_list_.reserve(static_cast<size_t>(num_experts_per_rank_));
  for (int64_t i = 0; i < num_experts_per_rank_; ++i) {
    mega_moe_w1_list_.push_back(mega_moe_w1_storage_.select(0, i));
    mega_moe_w2_list_.push_back(mega_moe_w2_storage_.select(0, i));
  }
}

torch::Tensor FusedMoEImpl::forward_mega_moe(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_logits,
    const MoeExecutionInput& input_params) {
  CHECK(mega_moe_enabled_);
  auto comm = mega_moe_comm_resource_.lock();
  CHECK(comm != nullptr)
      << "MegaMoe communication resource expired before collective launch.";

  ensure_mega_moe_weights();
  const auto hidden_states_shape = hidden_states.sizes();
  auto input_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
  auto router_logits_2d = router_logits.reshape({-1, router_logits.size(-1)});

  // Expert selection always runs on the real rows; padded rows never take
  // part in routing.
  auto [topk_weights, topk_ids] = select_global_experts(router_logits_2d);
  topk_weights = topk_weights.to(torch::kFloat32).contiguous();
  topk_ids = topk_ids.to(torch::kInt32).contiguous();

  // Unmasked EP ranks derive the per-rank token budget from global DP
  // metadata, never from the local batch size.
  const auto& dp_nums = input_params.parallel.dp_global_token_nums;
  int64_t num_max_tokens_per_rank = input_2d.size(0);
  if (!dp_nums.empty() && !input_params.parallel.mega_active_mask.defined()) {
    num_max_tokens_per_rank =
        static_cast<int64_t>(*std::max_element(dp_nums.begin(), dp_nums.end()));
  }
  // max_recv_token_num must be identical on every EP rank; the kernel's
  // dispatch clamps use it as the receive capacity on both sides. Leaving
  // it at 0 auto-resolves it from the LOCAL bs, which breaks mixed DP
  // steps where per-rank token counts differ.
  const int64_t ep_world_size = parallel_args_.ep_size();
  const int64_t recv_topk = std::min<int64_t>(topk_, num_experts_per_rank_);
  std::optional<torch::Tensor> x_active_mask = std::nullopt;
  bool mega_padded = false;
  int64_t mega_real_tokens = 0;
  if (input_params.parallel.mega_active_mask.defined()) {
    // ACL graph capture: the executor hands the persistent mask slice
    // (length = padded bucket tokens) and the input is already padded to
    // the same bucket, so pass the mask straight through. This covers any
    // dp size: bucket padding separates real from padded rows regardless
    // of the DP topology.
    x_active_mask = input_params.parallel.mega_active_mask;
    // The operator's max_recv_token_num freezes at capture time; it must
    // cover the full padded bucket width (input_2d.size(0)), not the
    // capture step's actual token count. dp_global_token_nums for DP=1
    // is the real token count (not padded), so keep the initialized
    // bucket-aligned size.
  } else if (dp_nums.size() > 1) {
    // Eager non-uniform or empty DP shards zero-pad x and the routing
    // results to the global max token count and hand aclnnMegaMoe an
    // int8 x_active_mask marking the real rows; the kernel excludes
    // masked rows from dispatch/combine (validated at the operator
    // level). This replaces the legacy allgather fallback. Uniform
    // steps pass no mask so ACL graph capture keeps the stable no-mask
    // op sequence.
    const bool dp_uniform = std::all_of(
        dp_nums.begin(),
        dp_nums.end(),
        [first_num = dp_nums.front()](int32_t n) { return n == first_num; });
    const int64_t n_local = input_2d.size(0);
    if (!dp_uniform || n_local != num_max_tokens_per_rank ||
        input_params.meta.num_sequences == 0) {
      const int64_t pad_rows = num_max_tokens_per_rank - n_local;
      if (pad_rows > 0) {
        input_2d = torch::constant_pad_nd(
                       input_2d, /*pad=*/{0, 0, 0, pad_rows}, /*value=*/0)
                       .contiguous();
        topk_ids = torch::constant_pad_nd(
                       topk_ids, /*pad=*/{0, 0, 0, pad_rows}, /*value=*/0)
                       .contiguous();
        topk_weights = torch::constant_pad_nd(topk_weights,
                                              /*pad=*/{0, 0, 0, pad_rows},
                                              /*value=*/0)
                           .contiguous();
      }
      auto mask = torch::zeros(
          {num_max_tokens_per_rank},
          torch::TensorOptions().dtype(torch::kInt8).device(input_2d.device()));
      // An empty DP shard carries a single fake token; keep it masked off
      // so the mega kernel skips it entirely.
      if (input_params.meta.num_sequences != 0) {
        mask.slice(/*dim=*/0, /*start=*/0, /*end=*/n_local).fill_(1);
      }
      x_active_mask = mask;
      mega_padded = true;
      mega_real_tokens = n_local;
    }
  }

  xllm::kernel::MegaMoeParams params;
  params.context = comm->context_tensor();
  params.x = input_2d;
  params.topk_ids = topk_ids;
  params.topk_weights = topk_weights;
  params.weight1 = torch::TensorList(mega_moe_w1_list_);
  params.weight2 = torch::TensorList(mega_moe_w2_list_);
  params.moe_expert_num = num_total_experts_;
  params.ep_world_size = ep_world_size;
  params.ccl_buffer_size = comm->ccl_buffer_size();
  params.num_max_tokens_per_rank = num_max_tokens_per_rank;
  params.max_recv_token_num =
      num_max_tokens_per_rank * ep_world_size * recv_topk;
  params.x_active_mask = x_active_mask;

  auto [y, expert_token_nums] = xllm::kernel::mega_moe(params);

  (void)expert_token_nums;
  if (mega_padded) {
    y = y.slice(/*dim=*/0, /*start=*/0, /*end=*/mega_real_tokens);
  }
  return y.reshape(hidden_states_shape);
}

bool FusedMoEImpl::should_use_mega_moe(const MoeExecutionInput& input_params,
                                       int64_t input_size) const {
  if (!mega_moe_enabled_) {
    return false;
  }
  // MegaMoE fused kernel is not validated under MoE tensor parallelism; fall
  // back to the per-expert path so TP>1 keeps the correct weight layout.
  if (tp_pg_->world_size() > 1) {
    return false;
  }
  const auto& dp_nums = input_params.parallel.dp_global_token_nums;
  if (dp_nums.empty()) {
    return input_size <= kMegaMoeMaxTokens;
  }
  const int64_t max_dp_tokens =
      static_cast<int64_t>(*std::max_element(dp_nums.begin(), dp_nums.end()));
  // aclnnMegaMoe requires uniform token counts per EP rank; non-uniform and
  // empty DP shards are handled by padding to max(dp) plus an int8
  // x_active_mask in forward_mega_moe() (operator-level validated), so only
  // the token budget gates the mega path here.
  if (max_dp_tokens <= 0) {
    return false;
  }
  return max_dp_tokens <= kMegaMoeMaxTokens;
}

torch::Tensor FusedMoEImpl::forward_expert(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_logits,
    const std::optional<torch::Tensor>& shared_output,
    const MoeExecutionInput& input_params,
    bool use_mega_moe) {
  if (use_mega_moe) {
    auto output = forward_mega_moe(hidden_states, router_logits, input_params);
    if (shared_output.has_value()) {
      auto shared = shared_output.value();
      if (tp_pg_->world_size() > 1) {
        shared = parallel_state::reduce(shared, tp_pg_);
      }
      output = output + shared;
    }
    return output;
  }
  // prepare the parameters for MoE computation
  torch::IntArrayRef hidden_states_shape = hidden_states.sizes();
  torch::ScalarType hidden_states_dtype = hidden_states.dtype().toScalarType();
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});
  torch::Tensor router_logits_2d =
      router_logits.reshape({-1, router_logits.size(-1)});

  // Step 1-3: select experts
  SelectedExpertInfo selected_expert_info;
  torch::Tensor expand_hidden_states =
      select_experts(hidden_states_2d, router_logits_2d, selected_expert_info);

  torch::Tensor gemm1_out;
  torch::Tensor gemm2_out;
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    CHECK(w13_scale_is_loaded_ && w13_scale_.defined())
        << "w13_scale is required for W8A8 fused MoE.";
    CHECK(w2_scale_is_loaded_ && w2_scale_.defined())
        << "w2_scale is required for W8A8 fused MoE.";

    // Step 4: dynamic quant on expanded inputs.
    xllm::kernel::NpuQuantizeParams quant_params;
    quant_params.input = expand_hidden_states;
    torch::Tensor quantized_expand_hidden_states;
    std::optional<torch::Tensor> pertoken_scale;
    std::tie(quantized_expand_hidden_states, pertoken_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(pertoken_scale.has_value() && pertoken_scale->defined())
        << "dynamic_quant must return per-token scale for W8A8 fused MoE.";

    // Step 5: first grouped matmul (int32 output expected for dequant+swiglu).
    ensure_group_gemm_weight_layout(w13_,
                                    w13_group_gemm_layout_prepared_,
                                    quantized_expand_hidden_states.size(1),
                                    local_intermediate_size_ * 2,
                                    "w13");

    // Step 5-6: first grouped matmul + dequant + swiglu + quant.
    torch::Tensor act_quantized;
    torch::Tensor act_scale;
    std::vector<torch::Tensor> x_list = {quantized_expand_hidden_states};
    std::vector<torch::Tensor> weight_list = {w13_};
    xllm::kernel::GroupGemmParams group_gemm_params;
    group_gemm_params.x_list = torch::TensorList(x_list);
    group_gemm_params.weight_list = torch::TensorList(weight_list);
    group_gemm_params.group_list = selected_expert_info.token_count_slice;
    group_gemm_params.split_item = 2;
    group_gemm_params.group_type = 0;
    group_gemm_params.group_list_type = 1;
    group_gemm_params.output_dtype = torch::kInt32;
    gemm1_out = xllm::kernel::group_gemm(group_gemm_params);

    xllm::kernel::DequantSwigluQuantParams params;
    params.x = gemm1_out;
    params.weight_scale = w13_scale_;
    params.activation_scale = pertoken_scale.value();
    params.group_index = selected_expert_info.token_count_slice;
    params.activate_left = true;
    params.quant_mode = 1;
    apply_swiglu_limit(params, swiglu_limit_);
    std::tie(act_quantized, act_scale) =
        xllm::kernel::dequant_swiglu_quant(params);

    // Step 7: second grouped matmul (dequant to hidden dtype).
    ensure_group_gemm_weight_layout(w2_,
                                    w2_group_gemm_layout_prepared_,
                                    act_quantized.size(1),
                                    hidden_size_,
                                    "w2");
    {
      std::vector<torch::Tensor> x_list = {act_quantized};
      std::vector<torch::Tensor> weight_list = {w2_};
      std::vector<torch::Tensor> scale_list = {w2_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {act_scale};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = hidden_states_dtype;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  } else if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    preprocess_w4a8_dynamic_weights();
    CHECK(w4a8_dynamic_preprocessed_)
        << "W4A8_DYNAMIC fused MoE weights were not preprocessed. Check "
        << "whether all W4A8 weight/scale tensors have been loaded and "
        << "whether the NPU preprocess implementation completed.";
    CHECK(w13_scale_is_loaded_ && w13_scale_.defined())
        << "w13_scale is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w2_scale_is_loaded_ && w2_scale_.defined())
        << "w2_scale is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w13_scale_bias_is_loaded_ && w13_scale_bias_.defined())
        << "w13_scale_bias is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w2_scale_bias_is_loaded_ && w2_scale_bias_.defined())
        << "w2_scale_bias is required for W4A8_DYNAMIC fused MoE.";
    // Match vllm-ascend's current W4A8_DYNAMIC TODO path. Revisit once the
    // real grouped matmul operator contract can report the desired dtype.
    const auto w4a8_group_gemm_output_dtype = torch::kBFloat16;

    xllm::kernel::NpuQuantizeParams quant_params;
    quant_params.input = expand_hidden_states;
    torch::Tensor quantized_expand_hidden_states;
    std::optional<torch::Tensor> pertoken_scale;
    std::tie(quantized_expand_hidden_states, pertoken_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(pertoken_scale.has_value() && pertoken_scale->defined())
        << "dynamic_quant must return per-token scale for W4A8_DYNAMIC "
        << "fused MoE.";

    // W4A8_DYNAMIC weights are expected to be transposed/NZ-converted and
    // packed by preprocess_w4a8_dynamic_weights(), matching vllm-ascend's
    // process_weights_after_loading path. Do not do the ad-hoc transpose used
    // by the unquantized/W8A8 layout fallback.
    {
      std::vector<torch::Tensor> x_list = {quantized_expand_hidden_states};
      std::vector<torch::Tensor> weight_list = {w13_};
      std::vector<torch::Tensor> scale_list = {w13_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {
          pertoken_scale.value()};
      std::vector<torch::Tensor> bias_list = {w13_scale_bias_};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.bias_list = torch::TensorList(bias_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = w4a8_group_gemm_output_dtype;
      gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
    }

    torch::Tensor act_out;
    act_->forward(gemm1_out, act_out);
    const auto w4a8_quant_input_dtype =
        dynamic_quant_supported_dtype(w4a8_group_gemm_output_dtype);
    if (act_out.scalar_type() != w4a8_quant_input_dtype) {
      act_out = act_out.to(w4a8_quant_input_dtype);
    }

    torch::Tensor act_quantized;
    std::optional<torch::Tensor> act_scale;
    quant_params = xllm::kernel::NpuQuantizeParams{};
    quant_params.input = act_out;
    std::tie(act_quantized, act_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(act_scale.has_value() && act_scale->defined())
        << "dynamic_quant must return activation scale after W4A8_DYNAMIC "
        << "SwiGLU.";

    {
      std::vector<torch::Tensor> x_list = {act_quantized};
      std::vector<torch::Tensor> weight_list = {w2_};
      std::vector<torch::Tensor> scale_list = {w2_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {act_scale.value()};
      std::vector<torch::Tensor> bias_list = {w2_scale_bias_};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.bias_list = torch::TensorList(bias_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = w4a8_group_gemm_output_dtype;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  } else {
    // Step 4: group gemm 1
    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = expand_hidden_states;
      ensure_group_gemm_weight_layout(w13_,
                                      w13_group_gemm_layout_prepared_,
                                      expand_hidden_states.size(1),
                                      local_intermediate_size_ * 2,
                                      "w13");
      group_gemm_params.b = w13_;
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
    }

    // Step 5: activation
    torch::Tensor act_out;
    act_->forward(gemm1_out, act_out);

    // Step 6: group gemm 2
    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = act_out;
      ensure_group_gemm_weight_layout(w2_,
                                      w2_group_gemm_layout_prepared_,
                                      act_out.size(1),
                                      hidden_size_,
                                      "w2");
      group_gemm_params.b = w2_;
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  }

  // Step 8: combine the intermediate results and get the final hidden states.
  xllm::kernel::MoeCombineResultParams moe_combine_params;
  moe_combine_params.input = gemm2_out;
  moe_combine_params.reduce_weight = selected_expert_info.reduce_weight;
  moe_combine_params.gather_ids = selected_expert_info.combine_idx;
  torch::Tensor final_hidden_states =
      xllm::kernel::moe_combine_result(moe_combine_params);
  // reshape the final hidden states to the original shape
  final_hidden_states = final_hidden_states.reshape(hidden_states_shape);

  if (shared_output.has_value()) {
    if (parallel_args_.ep_size() == 1) {
      // reduce(a) + reduce(b) == reduce(a + b). Combining the routed and shared
      // partial outputs avoids one small TP allreduce in each MoE decode layer.
      final_hidden_states.add_(shared_output.value());
      if (tp_pg_->world_size() > 1) {
        final_hidden_states =
            parallel_state::reduce(final_hidden_states, tp_pg_);
      }
    } else {
      if (tp_pg_->world_size() > 1) {
        final_hidden_states =
            parallel_state::reduce(final_hidden_states, tp_pg_);
      }
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);

      auto reduced_shared_output = shared_output.value();
      if (tp_pg_->world_size() > 1) {
        reduced_shared_output =
            parallel_state::reduce(reduced_shared_output, tp_pg_);
      }
      final_hidden_states = final_hidden_states + reduced_shared_output;
    }
  } else {
    if (tp_pg_->world_size() > 1) {
      final_hidden_states = parallel_state::reduce(final_hidden_states, tp_pg_);
    }
    if (parallel_args_.ep_size() > 1) {
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);
    }
  }
  return final_hidden_states;
}

torch::Tensor FusedMoEImpl::forward(const torch::Tensor& hidden_states,
                                    const MoeExecutionInput& input_params) {
  auto input = hidden_states;
  bool need_slice = false;
  std::vector<int32_t> moe_dp_token_nums;
  const bool use_mega_moe = should_use_mega_moe(input_params, input.size(0));
  if (should_gather_dp_inputs_for_moe() && !use_mega_moe) {
    moe_dp_token_nums =
        make_moe_dp_token_nums(input_params.parallel.dp_global_token_nums);
    input = parallel_state::gather(
        input, parallel_args_.dp_local_process_group_, moe_dp_token_nums);
    need_slice = true;
  }

  std::optional<torch::Tensor> shared_output = std::nullopt;
  if (n_shared_experts_ > 0) {
    auto shared = shared_experts_(input);
    shared_output =
        torch::sigmoid(shared_expert_gate_->forward(input)) * shared;
  }
  auto router_logits = gate_(input);
  auto output = forward_expert(
      input, router_logits, shared_output, input_params, use_mega_moe);

  if (need_slice) {
    const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
    auto start = std::accumulate(
        moe_dp_token_nums.begin(), moe_dp_token_nums.begin() + dp_rank, 0);
    auto end = start + moe_dp_token_nums[dp_rank];
    output = output.slice(0, start, end);
  }
  return output;
}

bool FusedMoEImpl::should_gather_dp_inputs_for_moe() const {
  return parallel_args_.dp_size() > 1;
}

void FusedMoEImpl::load_e_score_correction_bias(const StateDict& state_dict) {
  if (e_score_correction_bias_.defined() &&
      !e_score_correction_bias_is_loaded_) {
    LOAD_WEIGHT(e_score_correction_bias);
  }
}

void FusedMoEImpl::preprocess_w4a8_dynamic_weights() {
  if (w4a8_dynamic_preprocessed_ ||
      !is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    return;
  }

  CHECK_EQ(quant_args_.quant_version(), "1.0.0")
      << "W4A8_DYNAMIC only supports quant_version 1.0.0, got "
      << (quant_args_.quant_version().empty() ? "<empty>"
                                              : quant_args_.quant_version());
  const bool base_loaded = w13_is_loaded_ && w2_is_loaded_ &&
                           w13_scale_is_loaded_ && w2_scale_is_loaded_;
  if (!base_loaded) {
    return;
  }
  if (quant_args_.group_size() > 0 &&
      !(w13_scale_second_is_loaded_ && w2_scale_second_is_loaded_)) {
    return;
  }
  if (!(w13_scale_bias_is_loaded_ && w2_scale_bias_is_loaded_)) {
    return;
  }

  xllm::kernel::W4A8DynamicMoePreprocessParams params;
  params.w13_weight = w13_;
  params.w2_weight = w2_;
  params.w13_weight_scale = w13_scale_;
  params.w2_weight_scale = w2_scale_;
  params.w13_weight_scale_second =
      w13_scale_second_is_loaded_
          ? std::optional<torch::Tensor>(w13_scale_second_)
          : std::nullopt;
  params.w2_weight_scale_second =
      w2_scale_second_is_loaded_
          ? std::optional<torch::Tensor>(w2_scale_second_)
          : std::nullopt;
  params.w13_scale_bias = w13_scale_bias_is_loaded_
                              ? std::optional<torch::Tensor>(w13_scale_bias_)
                              : std::nullopt;
  params.w2_scale_bias = w2_scale_bias_is_loaded_
                             ? std::optional<torch::Tensor>(w2_scale_bias_)
                             : std::nullopt;
  params.group_size = quant_args_.group_size();

  torch::Tensor processed_w13;
  torch::Tensor processed_w2;
  torch::Tensor processed_w13_scale;
  torch::Tensor processed_w2_scale;
  std::optional<torch::Tensor> processed_w13_scale_bias;
  std::optional<torch::Tensor> processed_w2_scale_bias;
  std::tie(processed_w13,
           processed_w2,
           processed_w13_scale,
           processed_w2_scale,
           processed_w13_scale_bias,
           processed_w2_scale_bias) =
      xllm::kernel::w4a8_dynamic_moe_preprocess(params);

  w13_.set_data(processed_w13);
  w2_.set_data(processed_w2);
  w13_scale_.set_data(processed_w13_scale);
  w2_scale_.set_data(processed_w2_scale);
  if (processed_w13_scale_bias.has_value() &&
      processed_w13_scale_bias->defined()) {
    w13_scale_bias_.set_data(processed_w13_scale_bias.value());
    w13_scale_bias_is_loaded_ = true;
  }
  if (processed_w2_scale_bias.has_value() &&
      processed_w2_scale_bias->defined()) {
    w2_scale_bias_.set_data(processed_w2_scale_bias.value());
    w2_scale_bias_is_loaded_ = true;
  }
  w4a8_dynamic_preprocessed_ = true;
  clear_w4a8_dynamic_source_weight_cache();
}

void FusedMoEImpl::clear_w4a8_dynamic_source_weight_cache() {
  w1_ = torch::Tensor();
  w3_ = torch::Tensor();
  w1_scale_ = torch::Tensor();
  w3_scale_ = torch::Tensor();
  w1_scale_second_ = torch::Tensor();
  w3_scale_second_ = torch::Tensor();
  w1_scale_bias_ = torch::Tensor();
  w3_scale_bias_ = torch::Tensor();
  w13_scale_second_ = torch::Tensor();
  w2_scale_second_ = torch::Tensor();

  w1_is_loaded_ = false;
  w3_is_loaded_ = false;
  w1_scale_is_loaded_ = false;
  w3_scale_is_loaded_ = false;
  w1_scale_second_is_loaded_ = false;
  w3_scale_second_is_loaded_ = false;
  w1_scale_bias_is_loaded_ = false;
  w3_scale_bias_is_loaded_ = false;
  w13_scale_second_is_loaded_ = false;
  w2_scale_second_is_loaded_ = false;

  w1_list_.clear();
  w3_list_.clear();
  w1_scale_list_.clear();
  w3_scale_list_.clear();
  w1_scale_second_list_.clear();
  w3_scale_second_list_.clear();
  w1_scale_bias_list_.clear();
  w3_scale_bias_list_.clear();
  w13_scale_second_list_.clear();
  w2_scale_second_list_.clear();
}

void FusedMoEImpl::load_experts(const StateDict& state_dict) {
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  if (w4a8_dynamic_preprocessed_ &&
      is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    // Routed expert weights have been fully materialized and packed.
    // Subsequent shards may still carry shared-expert tensors only.
    return;
  }
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  if (is_smoothquant_) {
    LOAD_MOE_FUSED_WEIGHT("qweight", w1, w3, w13);
    LOAD_MOE_FUSED_WEIGHT("per_channel_scale", w1_scale, w3_scale, w13_scale);
    LOAD_MOE_WEIGHT("up_proj.", "smooth", input_smooth, -1);
    LOAD_MOE_WEIGHT("down_proj.", "qweight", w2, 1);
    LOAD_MOE_WEIGHT("down_proj.", "per_channel_scale", w2_scale, -1);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
    return;
  }

  LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  if (!w13_is_loaded_) {
    prefixes = {"w1.", "w3."};
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  }
  LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  if (!w2_is_loaded_) {
    LOAD_MOE_WEIGHT("w2.", "weight", w2, 1);
  }
  // Some Qwen3.5-MoE checkpoints store expert weights in fused tensors
  // (gate_up_proj / down_proj). Fall back to this format when split
  // gate_proj/up_proj tensors are absent.
  if (!w13_is_loaded_) {
    w13_is_loaded_ = load_fused_gate_up_fallback(state_dict,
                                                 rank,
                                                 world_size,
                                                 start_expert_id,
                                                 num_experts_per_rank,
                                                 w13_);
  }
  if (!w2_is_loaded_) {
    w2_is_loaded_ = load_fused_down_fallback(state_dict,
                                             rank,
                                             world_size,
                                             start_expert_id,
                                             num_experts_per_rank,
                                             w2_);
  }

  if (is_supported_dynamic_moe_quant_method(resolved_moe_quant_method_)) {
    prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
    if (!w13_scale_is_loaded_) {
      prefixes = {"w1.", "w3."};
      LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
    }
    LOAD_MOE_WEIGHT("down_proj.", "weight_scale", w2_scale, -1);
    if (!w2_scale_is_loaded_) {
      LOAD_MOE_WEIGHT("w2.", "weight_scale", w2_scale, -1);
    }
    if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
      if (!w13_scale_is_loaded_) {
        w13_scale_is_loaded_ =
            load_fused_up_scale_fallback(state_dict,
                                         rank,
                                         world_size,
                                         start_expert_id,
                                         num_experts_per_rank,
                                         w13_scale_);
      }
      if (!w2_scale_is_loaded_) {
        w2_scale_is_loaded_ = load_fused_down_scale_fallback(
            state_dict, start_expert_id, num_experts_per_rank, w2_scale_);
      }
    }
  }

  if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    if (quant_args_.group_size() > 0) {
      prefixes = {"gate_proj.", "up_proj."};
      LOAD_MOE_FUSED_WEIGHT("weight_scale_second",
                            w1_scale_second,
                            w3_scale_second,
                            w13_scale_second);
      if (!w13_scale_second_is_loaded_) {
        prefixes = {"w1.", "w3."};
        LOAD_MOE_FUSED_WEIGHT("weight_scale_second",
                              w1_scale_second,
                              w3_scale_second,
                              w13_scale_second);
      }
      LOAD_MOE_WEIGHT("down_proj.", "weight_scale_second", w2_scale_second, 1);
      if (!w2_scale_second_is_loaded_) {
        LOAD_MOE_WEIGHT("w2.", "weight_scale_second", w2_scale_second, 1);
      }
    }

    prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT(
        "scale_bias", w1_scale_bias, w3_scale_bias, w13_scale_bias);
    if (!w13_scale_bias_is_loaded_) {
      prefixes = {"w1.", "w3."};
      LOAD_MOE_FUSED_WEIGHT(
          "scale_bias", w1_scale_bias, w3_scale_bias, w13_scale_bias);
    }
    LOAD_MOE_WEIGHT("down_proj.", "scale_bias", w2_scale_bias, 1);
    if (!w2_scale_bias_is_loaded_) {
      LOAD_MOE_WEIGHT("w2.", "scale_bias", w2_scale_bias, 1);
    }
  }
}

void FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  resolve_quant_method_from_state_dict(state_dict);

  if (n_shared_experts_ > 0) {
    StateDict shared_expert_state =
        state_dict.get_dict_with_prefix("shared_expert.");
    if (shared_expert_state.size() == 0) {
      shared_expert_state = state_dict.get_dict_with_prefix("shared_experts.");
    }
    if (shared_expert_state.size() > 0) {
      if (has_w_style_shared_expert_weights(shared_expert_state)) {
        shared_experts_->load_state_dict(
            shared_expert_state, {"w1.", "w3."}, "w2.");
      } else {
        shared_experts_->load_state_dict(shared_expert_state);
      }
    }
    torch::Tensor weight = state_dict.get_tensor("shared_expert_gate.weight");
    if (!weight.defined()) {
      weight = state_dict.get_tensor("shared_experts_gate.weight");
    }
    if (weight.defined()) {
      weight = weight.reshape({weight.size(0), -1});
      DCHECK_EQ(shared_expert_gate_->weight.sizes(), weight.sizes())
          << "proj weight size mismatch for " << name();
      shared_expert_gate_->weight.data().copy_(weight);
    }
  }

  gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));
  load_e_score_correction_bias(state_dict.get_dict_with_prefix("gate."));
  load_experts(state_dict.get_dict_with_prefix("experts."));
  preprocess_w4a8_dynamic_weights();
}

}  // namespace layer
}  // namespace xllm
