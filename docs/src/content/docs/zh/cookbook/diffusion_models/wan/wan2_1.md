---
title: "Wan2.1"
description: "Wan2.1-I2V-14B 的 Python 组图"
---

## 模型和依赖

使用 `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` 或
`Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` 权重。
模型根目录需要 `model_index.json`，以及 `transformer`、`text_encoder`、
`tokenizer`、`image_encoder`、`image_processor`、`vae`、`scheduler` 目录。
原始 Wan 仓库的 `.pth` 权重不能直接用于此路径。

运行环境需要 PyTorch、torch_npu、Diffusers 0.43.0、Transformers、
`ftfy` 和 `sentencepiece`。文本编码使用 UMT5 SentencePiece tokenizer，
图像编码使用 CLIP，去噪调度使用 checkpoint 的 UniPC flow-matching 配置。

启动服务前，按 [Ascend NPU 环境指南](/zh/hardware/ascend_npu/) 安装 xLLM wheel。

## 启动配置

以下是四卡 TP2/SP2 的启动配置，需在模型下载完成后使用：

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

Wan2.1 I2V 需设置 `--model_impl=python` 并使用 eager 执行模式。
TP 切分注意力和 FFN 权重，SP 切分视频 token。`TP * SP` 必须整除
40 个注意力头，TP 必须整除 FFN 宽度。
CFG、DP 和文本编码器 TP 均设为 1。

### VAE 空间并行编解码

Python 组图默认使用 `--vae_size=1`，各卡分别编码完整的输入图像，由主卡解码视频。
将上方四卡示例中的参数改为 `--vae_size=4`，即可沿高度方向分片，在四张卡上
并行执行 FP32 编码和解码。请按[请求约定](#请求约定)在 `input.media_sources`
中传入一张完整图像，服务端会完成预处理和分片。

VAE 组大小必须整除总卡数，且不能超过潜空间高度（`height / 8`）。各卡分到的
行数可以不同。启用空间并行时，`vae/config.json` 中的 `attn_scales` 必须为
空列表 `[]`，且不能同时启用 Diffusers 的 VAE tiling。

在 Ascend 上生成 720P 视频时，可使用 `--tp_size=1 --sp_size=4 --cfg_size=1 --vae_size=4`。
为减少 HCCL 缓冲区占用和多次请求产生的显存碎片，可在启动服务前将上例中的
`export HCCL_BUFFSIZE=256` 替换为以下两行。实际显存需求还取决于视频帧数、
注意力后端和 Cache-DiT 配置。

```bash
export HCCL_BUFFSIZE=64
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

## Laser Attention

设置 `--dit_laser_attention_enabled=true` 可启用 MindIE-SD Laser Attention。
本仓库 A2/A3 Docker 镜像包含 MindIE-SD 3.3.1。未安装 SDK 时，请保持
`--dit_laser_attention_enabled=false`。

Laser 用于有效长度至少为 2,048 的视频 self-attention，MindIE-SD 会进一步按
输入形状选择其支持的算子。文本和 CLIP 图像 cross-attention、短序列继续使用
`npu_fusion_attention`。SP padding 在 attention 前移除，计算后恢复；后端负责
算子内部的维度对齐及数值范围处理，无需手动 padding 或缩放。

Laser 可与下文的 Cache-DiT 组合使用。保持 `--enable_graph=false` 和
`--enable_rolling_load=false`。xLLM 会在 NPU 初始化前配置 MindIE-SD
算子路径。自行初始化 NPU 的应用需要先执行 `import mindiesd`。

## MindIE-SD RainFusion

在 Ascend 910B2 上使用 Python Wan2.1 I2V 时，请安装提供
`mindiesd.sparse_attention` 且支持 `rf_v3` 的 MindIE-SD 版本。
将上方 `xllm serve` 命令中包含两个注意力开关的那一行替换为以下三行，
保留最后一行末尾的 `\`，以便接续 `--master_node_addr`。

```bash
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=true \
  --dit_sparse_attention_version=sparse_attention \
  --dit_sparse_attention_sparse_start_step=12 --dit_sparse_attention_sparsity=0.8 \
```

此配置在前 12 个去噪步骤使用 Laser，从第 13 步起对符合条件的 BF16 视频
自注意力使用 RainFusion v3。起始步索引从 0 开始，Cache-DiT 命中的步骤也计入。
`sparse_attention` 对应 `rf_v3`，默认值 `rain_fusion` 对应 `rf_v2`。
保持 `--dit_sparse_attention_pool_size=128` 和
`--dit_sparse_attention_mask_refresh_steps=1`。

目标稀疏率的取值范围为 `[0, 1)`。当稀疏率为 0、有效视频 token 少于 4,096 个，
或空间 patch 网格的高度或宽度小于 8 时，视频自注意力使用稠密注意力。
文本和图像交叉注意力始终使用稠密注意力。请求格式见下文，服务端负责图像预处理和
视频 token 排序。

## 请求约定

`POST /v1/video/generation` 使用现有视频生成协议。

- 将 `model` 设为服务端的 `--model_id`（上例为 `wan21-i2v`）。服务端编码
  `input.prompt` 和可选的 `input.negative_prompt`。
- `input.media_sources` 必须包含且仅包含一个 Base64 或 binary 图像来源，
  设置 `name="image"` 和 `modality="image"`。
- 可选的 `input.prompt_embed` 和 `input.negative_prompt_embed` 接受形状为
  `[512, 4096]` 的 UMT5 浮点特征，文本 token 补零至 512 个。服务端添加 batch 维度。
- 设置 `parameters.max_sequence_length=512` 和 `parameters.num_videos_per_prompt=1`。
  `num_frames`、`num_inference_steps` 和 `flow_shift` 必须为正数，`guidance_scale`
  必须为有限值。建议使用 `num_frames=81`、`fps=16`、`num_inference_steps=50`、
  `guidance_scale=5.0` 和 `seed=42`。720P 使用 `size="1280*720"`、`flow_shift=5.0`，
  480P 使用 `size="832*480"`、`flow_shift=3.0`。

宽高必须为正的 16 的倍数，帧数按 `floor(num_frames / 4) * 4 + 1`
对齐。`flow_shift` 使用请求值，未指定时遵循 xLLM 的默认值 1.0。
输出沿用原有 MP4 编码和 Base64/binary 返回协议；此模型不生成音频。

对齐后超过 81 帧时，Wan2.1 I2V 会调整时间旋转位置编码（RoPE）。
前三对时间分量在 20 个潜空间时间间隔内能完成至少一次旋转，保留原始频率。
其余时间分量线性映射到 81 帧对应的位置范围，空间编码保持不变。
例如，241 帧对应 61 个潜空间时间位置，较慢分量的位置从 0–60 映射到 0–20。
这可以减轻长视频中主体轮廓消失的问题，也可能减小动作幅度。评估时建议同时检查
主体动作和开头几帧的亮度，尤其是使用 W8A8 时。

单图生成长视频时，VAE 编码器的条件输入只有首帧是原图，后续帧均为零。
当某一层的时间感受野不再覆盖首帧时，编码器会在当前请求内复用这层的输出，
后面的层仍按各自的感受野继续计算。若后续帧中包含非零输入，编码器会逐块
计算整段条件视频。这项优化无需额外配置，也不会减少去噪步数或输出帧数。

## Cache-DiT

Python Wan2.1 I2V 的 480P、720P 均支持 Cache-DiT。源码安装需要额外安装
`cache-dit==1.5.1`，NPU Docker 依赖已包含该版本。
`python setup.py install` 不会安装依赖。Cache-DiT 默认关闭，要求权重常驻、
eager 执行。

使用 `--enable_cache_dit=true` 开启。
`--cache_dit_config=/path/to/cache.json` 可以设置服务默认参数，例如：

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

请求可以通过 `parameters.enable_cache_dit` 和
`parameters.cache_dit_params` 按字段覆盖默认值，显式的 `false` 和零值均会保留。
`Fn_compute_blocks` 至少为 1，Fn 与 Bn 的和不能超过 40 层。
在动态策略下，`max_continuous_cached_steps=0` 强制全计算，`-1` 表示不限制连续命中次数。

适配器采用 Cache-DiT 的 Pattern_2 接口。正、负 CFG 分支共享权重和首层
自注意力计算，分别维护残差及 TaylorSeer 历史。每个请求都会重置历史，
缓存决策使用 TP/SP 全局统计。各 rank 的 `Cache-DiT end` 日志包含分支名、
命中步数和实际 block 调用次数。

缓存会近似去噪器输出，选择残差阈值及 TaylorSeer 参数时需要比较代表性输入的
生成质量。验证适配逻辑时，可以开启缓存，移除 `static_step_mask` 并设置
`max_continuous_cached_steps=0`，使用相同请求和 seed 与 Cache-Off 对比。

### 四卡 720P、241 帧、20 步示例

下面的固定计算步配置在四张 Ascend 910B2 上使用海洋水母和城堡小猫两组样例验证。
请求参数为 `size="1280*720"`、`num_frames=241`、`fps=24`、`num_inference_steps=20`、
`guidance_scale=1.0`、`flow_shift=12.0` 和 `seed=42`。

在上文四卡配置中使用 `--tp_size=1 --sp_size=4 --vae_size=4` 和 64 MiB 的 HCCL 缓冲区。
使用 RainFusion 示例的注意力开关及版本，将稀疏率改为
`--dit_sparse_attention_sparsity=0.95`，从 `--dit_sparse_attention_sparse_start_step=0` 开始。
同时设置 `--dit_sp_communication_overlap=true --dit_vae_decode_dtype=bf16`。
开启 Cache-DiT 并将 `--cache_dit_config` 指向以下 JSON 文件。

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

掩码长度应等于去噪步数，首位必须为 `1`。本例从 0 开始计数，第 0、1、4、11、18 步
各执行 40 层，其余 15 步各执行首层，共 215 次块计算。固定掩码优先于动态阈值
和连续命中上限。改用其他步数时需要调整或移除掩码。

在长序列上，稀疏注意力按原分组计算掩码，再逐头执行，保留每个头的完整键值序列。
对于 910B、CANN 9.3、批量为 1、隐藏宽度为 5120 的默认归一化路径，LayerNorm
使用 BF16 输入和 FP32 仿射参数，减少中间张量。上述实现优化无需调整服务参数。
切换缓存、稀疏率、量化或解码精度会影响生成结果。更换输入时请复核整段画面和运动。

使用 `--dit_online_quantization=none` 运行 BF16，或设置
`--dit_online_quantization=w8a8_dynamic` 启用在线 W8A8。Wan2.1 的在线量化
保留各块的前馈下投影和第 0 块的交叉注意力查询投影（`blocks.0.attn2.to_q`）
为 BF16。后者有助于减轻片头的亮度突变，输出可能与此前的在线 W8A8 不同。
已量化检查点中的权重仍按存储精度加载。
