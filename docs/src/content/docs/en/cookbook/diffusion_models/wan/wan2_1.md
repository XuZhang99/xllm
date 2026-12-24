---
title: "Wan2.1"
description: "Python DiT execution for Wan2.1-I2V-14B"
---

## Checkpoint and dependencies

Use `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` or
`Wan-AI/Wan2.1-I2V-14B-480P-Diffusers`. The Diffusers layout includes
`model_index.json` and the `transformer`, `text_encoder`,
`tokenizer`, `image_encoder`, `image_processor`, `vae`, and `scheduler`
directories. Original Wan `.pth` checkpoints cannot be loaded directly.

Install PyTorch, torch_npu, Diffusers 0.43.0, Transformers, `ftfy`, and
`sentencepiece`. Text conditioning uses the UMT5 SentencePiece tokenizer,
image conditioning uses CLIP, and denoising uses the checkpoint's UniPC
flow-matching configuration.

Install the xLLM wheel using the [Ascend NPU environment guide](/en/hardware/ascend_npu/)
before starting the service.

## Server configuration

Use this four-device TP2/SP2 configuration once the checkpoint is available:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/Wan2.1-I2V-14B-720P-Diffusers
export OMP_NUM_THREADS=8
export HCCL_BUFFSIZE=256

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=wan21-i2v \
  --model_impl=python --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=1 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

Wan2.1 I2V requires `--model_impl=python` and eager execution. TP shards the
attention and FFN weights. SP shards video tokens. `TP * SP` must divide the
40 attention heads, and TP must divide the FFN width. Set CFG, DP, and text
encoder TP to 1.

### Spatially parallel VAE encoding and decoding

In the Python pipeline, `--vae_size=1` (default) encodes the full input on
each rank and decodes on the driver. Set `--vae_size=4` in the four-device
example above to split FP32 encoding and decoding along the height axis.
Send one complete image in `input.media_sources` as described under
[Request contract](#request-contract). The server preprocesses and splits it.

The VAE group size must divide the world size and cannot exceed the latent
height (`height / 8`). The latent height may be unevenly divided across
ranks. Spatial parallelism requires `attn_scales=[]` in `vae/config.json`
and is incompatible with Diffusers VAE tiling.

For 720P on Ascend, you can use `--tp_size=1 --sp_size=4 --cfg_size=1 --vae_size=4`.
To reduce HCCL buffer usage and allocator fragmentation across requests,
replace the `HCCL_BUFFSIZE` export above with these two lines before starting
the server. Memory requirements also depend on the frame count, attention
backend, and Cache-DiT settings.

```bash
export HCCL_BUFFSIZE=64
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

## Laser Attention

Set `--dit_laser_attention_enabled=true` to enable MindIE-SD Laser Attention.
The A2/A3 Docker images include MindIE-SD 3.3.1. If the SDK is unavailable,
keep `--dit_laser_attention_enabled=false`.

Laser is used for video self-attention with at least 2,048 live tokens;
MindIE-SD further selects its supported operator for the input shape. Text
and CLIP image cross-attention, and short sequences, continue to use
`npu_fusion_attention`. Sequence-parallel padding is removed before attention
and restored afterward. The backend handles internal alignment and input-range
scaling, so no manual padding or scaling is required.

Laser can be combined with Cache-DiT below. Keep `--enable_graph=false`
and `--enable_rolling_load=false`. xLLM configures the MindIE-SD operator
paths before NPU initialization. Applications that initialize the NPU
themselves must `import mindiesd` first.

## MindIE-SD RainFusion

For Python Wan2.1 I2V on Ascend 910B2, install a MindIE-SD package that
provides `mindiesd.sparse_attention` with `rf_v3` support. In the `xllm serve`
command above, replace the line containing both attention flags with the
following lines. Keep the trailing `\` before `--master_node_addr`.

```bash
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=true \
  --dit_sparse_attention_version=sparse_attention \
  --dit_sparse_attention_sparse_start_step=12 --dit_sparse_attention_sparsity=0.8 \
```

This configuration uses Laser for the first 12 denoising steps and RainFusion
v3 for eligible BF16 video self-attention from step 13. The start index is
zero-based and counts Cache-DiT hits. `sparse_attention` selects `rf_v3` and
`rain_fusion` (the default) selects `rf_v2`. Keep `--dit_sparse_attention_pool_size=128`
and `--dit_sparse_attention_mask_refresh_steps=1`.

The target sparsity must be in `[0, 1)`. Video self-attention stays dense at
zero sparsity, below 4,096 live tokens, or when either spatial patch grid
dimension is below 8. Text and image cross-attention stay dense. Use the
same request format below. The server handles image preprocessing and token ordering.

## Request contract

`POST /v1/video/generation` uses the existing video generation protocol:

- Set `model` to the server's `--model_id` (`wan21-i2v` above). The server
  encodes `input.prompt` and optional `input.negative_prompt`.
- `input.media_sources` contains exactly one Base64 or binary image source
  with `name="image"` and `modality="image"`.
- Optional `input.prompt_embed` and `input.negative_prompt_embed` accept
  floating point UMT5 features of shape `[512, 4096]`, including zero-padded
  text tokens. The server adds the batch dimension.
- Set `parameters.max_sequence_length=512` and `parameters.num_videos_per_prompt=1`.
  Use positive values for `num_frames`, `num_inference_steps` and `flow_shift`,
  and a finite `guidance_scale`. Suggested values are `num_frames=81`, `fps=16`,
  `num_inference_steps=50`, `guidance_scale=5.0` and `seed=42`.
  For 720P, use `size="1280*720"` and `flow_shift=5.0`. For
  480P, use `size="832*480"` and `flow_shift=3.0`.

Height and width must be positive multiples of 16. Frames are aligned to
`floor(num_frames / 4) * 4 + 1`. The request controls `flow_shift`; omitting it
retains xLLM's default of 1.0. Results use the existing MP4 encoding and
Base64/binary response contract. This model does not generate audio.

For clips longer than 81 frames after alignment, Wan2.1 I2V adjusts temporal
rotary position embeddings (RoPE). The first three temporal pairs complete at
least one rotation in 20 latent intervals and retain their original frequencies.
The remaining temporal pairs use positions scaled to the 81-frame range.
Spatial positions stay unchanged. For example, a 241-frame clip has 61 latent
positions, so the slower pairs use positions 0–20 across the full 0–60 span.
This can help preserve subject outlines but may reduce motion. Check subject
movement and brightness in the opening frames, especially with W8A8.

For long clips conditioned on a single image, the VAE encoder receives the
image in the first frame and zeros in the remaining frames. Once a layer's
temporal receptive field no longer includes the image, the encoder reuses
that layer's output within the request. Deeper layers continue computing
until their own receptive fields exclude the image. A nonzero later frame
keeps the full encoding path. This requires no extra configuration and
preserves the denoising step count and output frame count.

## Cache-DiT

Python Wan2.1 I2V supports Cache-DiT for both 480P and 720P. Install
`cache-dit==1.5.1` when building from source; the NPU Docker requirements
already include it. `python setup.py install` does not install dependencies.
Cache-DiT is disabled by default and requires resident weights and eager execution.

Enable it with `--enable_cache_dit=true`. `--cache_dit_config=/path/to/cache.json`
sets service defaults; for example:

```json
{
  "Fn_compute_blocks": 1,
  "Bn_compute_blocks": 0,
  "max_warmup_steps": 8,
  "residual_diff_threshold": 0.12,
  "max_continuous_cached_steps": 2,
  "enable_taylorseer": true,
  "taylorseer_order": 1
}
```

Each request can override `parameters.enable_cache_dit` and individual fields
of `parameters.cache_dit_params`. Explicit `false` and zero values are preserved.
`Fn_compute_blocks` must be at least 1, and the sum of Fn and Bn cannot exceed
40 blocks. With dynamic caching, `max_continuous_cached_steps=0` forces full
computation and `-1` removes the continuous-hit limit.

The adapter uses Cache-DiT's Pattern_2 contract. Positive and negative CFG
branches share weights and the first self-attention computation, with separate
residual and TaylorSeer histories. Histories reset for every request, and cache
decisions use global TP/SP statistics. Per-rank `Cache-DiT end` logs identify
the branch, cache-hit steps and actual block calls.

Caching approximates denoiser outputs. Compare quality on representative inputs
when choosing the residual threshold and TaylorSeer settings. To validate the
integration against Cache-Off, enable caching, remove `static_step_mask`, set
`max_continuous_cached_steps=0` and use the same request and seed.

### Four NPUs at 720p, 241 frames and 20 steps

This fixed schedule was tested on four Ascend 910B2 NPUs with the jellyfish
and castle kitten examples. The requests used `size="1280*720"`, `num_frames=241`,
`fps=24`, `num_inference_steps=20`, `guidance_scale=1.0`, `flow_shift=12.0` and `seed=42`.

Use `--tp_size=1 --sp_size=4 --vae_size=4` and the 64 MiB HCCL buffer from the
four-NPU setup above. Keep the attention switches and version in the RainFusion
example and set `--dit_sparse_attention_sparsity=0.95` and
`--dit_sparse_attention_sparse_start_step=0`. Also set
`--dit_sp_communication_overlap=true --dit_vae_decode_dtype=bf16`.
Enable Cache-DiT and point `--cache_dit_config` to a JSON file containing the following settings.

```json
{
  "Fn_compute_blocks": 1,
  "Bn_compute_blocks": 0,
  "max_warmup_steps": 1,
  "residual_diff_threshold": 0.4,
  "max_continuous_cached_steps": 4,
  "enable_taylorseer": true,
  "taylorseer_order": 2,
  "static_step_mask": "11001000000100000010"
}
```

The mask must start with `1` and contain one bit per denoising step. This
example runs all 40 blocks on steps 0, 1, 4, 11 and 18 (zero-based) and only
the first block on the other 15 steps, for 215 block calls. The fixed mask
takes precedence over the dynamic threshold and continuous-hit limit.
Change or remove the mask when changing the number of steps.

For long sequences, sparse attention computes the mask for the original
head group before processing individual heads with their full key and value
sequences. On 910B with CANN 9.3, batch size 1 and a hidden width of 5,120,
the default LayerNorm path uses BF16 inputs and FP32 affine parameters to
reduce intermediate allocations. These optimizations require no new flags.
Caching, sparsity, quantization and decoding precision can affect results.
Check the full clip and subject motion when changing inputs.

Use `--dit_online_quantization=none` for BF16 or
`--dit_online_quantization=w8a8_dynamic` for online W8A8. Online quantization
for Wan2.1 keeps the feed-forward down projections and the first block's
cross-attention query projection (`blocks.0.attn2.to_q`) in BF16. Preserving
the query projection can reduce brightness jumps in the opening frames
and changes the output of earlier online W8A8 configurations. Prequantized
weights retain the precision stored in the checkpoint.
