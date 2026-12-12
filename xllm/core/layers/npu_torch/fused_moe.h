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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model/moe_execution_input.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/mega_moe_comm_resource.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quantization/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "framework/state_dict/utils.h"
#include "layers/common/activation.h"
#include "layers/common/dense_mlp.h"
#include "layers/common/fused_moe_base.h"
#include "layers/common/linear.h"

namespace xllm {
namespace layer {

class FusedMoEImpl : public torch::nn::Module {
 public:
  FusedMoEImpl() = default;
  FusedMoEImpl(const ModelArgs& model_args,
               const FusedMoEArgs& moe_args,
               const QuantArgs& quant_args,
               const ParallelArgs& parallel_args,
               const torch::TensorOptions& options);

  torch::Tensor forward_expert(
      const torch::Tensor& hidden_states,
      const torch::Tensor& router_logits,
      const std::optional<torch::Tensor>& shared_output,
      const MoeExecutionInput& input_params,
      bool use_mega_moe);
  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const MoeExecutionInput& input_params);

  template <typename InputParams>
  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const InputParams& input_params) {
    return forward(hidden_states, MoeExecutionInput(input_params));
  }

  void load_state_dict(const StateDict& state_dict);

 private:
  // struct to store the selected expert info
  struct SelectedExpertInfo {
    torch::Tensor reduce_weight;
    torch::Tensor combine_idx;
    torch::Tensor token_count_slice;
    torch::Tensor cusum_token_count;
    std::optional<torch::Tensor> input_scale;
  };

  // initial steps for MoE computation, select the experts for each token
  torch::Tensor select_experts(const torch::Tensor& hidden_states_2d,
                               const torch::Tensor& router_logits_2d,
                               SelectedExpertInfo& selected_expert_info);

  std::pair<torch::Tensor, torch::Tensor> select_global_experts(
      const torch::Tensor& router_logits_2d);

  void initialize_mega_moe();
  void ensure_mega_moe_weights();
  // Runs the fused aclnnMegaMoe path end to end: expert selection on the
  // real rows, all-to-all layout padding with an int8 active mask for
  // non-uniform or empty DP shards, and output shape restoration.
  torch::Tensor forward_mega_moe(const torch::Tensor& hidden_states,
                                 const torch::Tensor& router_logits,
                                 const MoeExecutionInput& input_params);

  // Returns true when the mega_moe fused kernel should be used instead of
  // the allgather + dispatch/combine path.
  bool should_use_mega_moe(const MoeExecutionInput& input_params,
                           int64_t input_size) const;

 private:
  int64_t num_total_experts_;
  int64_t topk_;
  int64_t num_expert_group_;
  int64_t topk_group_;
  int64_t hidden_size_;
  int64_t n_shared_experts_;
  bool is_gated_;
  bool has_score_bias_;
  bool has_bias_;
  bool skip_bias_add_;
  int64_t renormalize_;
  double swiglu_limit_ = 0.0;
  std::string hidden_act_;
  std::string scoring_func_;
  bool is_smoothquant_;
  std::optional<std::string> resolved_moe_quant_method_;

  int64_t num_experts_per_rank_;
  int64_t start_expert_id_;
  int64_t local_intermediate_size_;
  bool w4a8_dynamic_preprocessed_ = false;
  bool w13_group_gemm_layout_prepared_ = false;
  bool w2_group_gemm_layout_prepared_ = false;

  ReplicatedLinear gate_{nullptr};
  Activation act_{nullptr};
  DenseMLP shared_experts_{nullptr};
  torch::nn::Linear shared_expert_gate_{nullptr};
  QuantArgs quant_args_;
  ParallelArgs parallel_args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_pg_;

  DEFINE_WEIGHT(w13);
  DEFINE_FUSED_WEIGHT(w1);
  DEFINE_FUSED_WEIGHT(w3);
  DEFINE_FUSED_WEIGHT(w2);
  DEFINE_WEIGHT(e_score_correction_bias);
  DEFINE_WEIGHT(w13_scale);
  DEFINE_FUSED_WEIGHT(w1_scale);
  DEFINE_FUSED_WEIGHT(w3_scale);
  DEFINE_FUSED_WEIGHT(w2_scale);
  DEFINE_FUSED_WEIGHT(w1_scale_second);
  DEFINE_FUSED_WEIGHT(w3_scale_second);
  DEFINE_FUSED_WEIGHT(w13_scale_second);
  DEFINE_FUSED_WEIGHT(w2_scale_second);
  DEFINE_FUSED_WEIGHT(w1_scale_bias);
  DEFINE_FUSED_WEIGHT(w3_scale_bias);
  DEFINE_FUSED_WEIGHT(w13_scale_bias);
  DEFINE_FUSED_WEIGHT(w2_scale_bias);
  DEFINE_FUSED_WEIGHT(input_smooth);
  DEFINE_FUSED_WEIGHT(act_smooth);

  void load_e_score_correction_bias(const StateDict& state_dict);
  void load_experts(const StateDict& state_dict);
  void resolve_quant_method_from_state_dict(const StateDict& state_dict);
  void validate_resolved_quant_method() const;
  void ensure_quant_weight_layout();
  void ensure_group_gemm_weight_layout(torch::Tensor& weight,
                                       bool& prepared,
                                       int64_t input_dim,
                                       int64_t output_dim,
                                       const char* name);
  void preprocess_w4a8_dynamic_weights();
  void clear_w4a8_dynamic_source_weight_cache();
  bool should_gather_dp_inputs_for_moe() const;

  bool mega_moe_enabled_ = false;
  std::weak_ptr<MegaMoeCommResource> mega_moe_comm_resource_;
  torch::Tensor mega_moe_w1_storage_;
  torch::Tensor mega_moe_w2_storage_;
  std::vector<torch::Tensor> mega_moe_w1_list_;
  std::vector<torch::Tensor> mega_moe_w2_list_;
};
TORCH_MODULE(FusedMoE);

}  // namespace layer
}  // namespace xllm
