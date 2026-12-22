# Muse-Glimmer 1.5 30B INT4 后续优化交接文档

> 状态：第一版文本支持与基础优化已完成，位于分支 `feature/muse-glimmer-1.5-30b-int4`，改动尚未提交。  
> 用于切换会话后继续开发和性能优化。

---

## 1. 分支与当前改动

### 分支

```bash
git switch feature/muse-glimmer-1.5-30b-int4
git status
```

当前未提交文件（截至第八轮）：

- 修改：
  - `CMakeLists.txt`
  - `include/devices/cuda/fastllm-cuda.cuh`
  - `include/devices/cuda/fastllm-dense-prefill.cuh`
  - `src/devices/cpu/cpudevice.cpp`
  - `src/devices/cuda/attention/fastllm-attention.cu`
  - `src/devices/cuda/cudadevice.cpp`
  - `src/devices/cuda/linear/fastllm-linear-int4group.cu`
  - `src/devices/multicuda/fastllm-multicuda.cu`
  - `src/model.cpp`
  - `src/models/basellm.cpp`
  - `tools/src/pytools.cpp`
  - `tools/fastllm_pytools/util.py`
  - `tools/fastllm_pytools/weight_formats.py`
  - `tools/fastllm_pytools/hybrid_auto.py`
  - `tools/fastllm_pytools/auto_config.py`
  - `docs/auto.md`
  - `docs/auto_en.md`
- 新增：
  - `include/models/muse_glimmer.h`
  - `src/models/muse_glimmer.cpp`
  - `src/devices/cuda/models/muse-glimmer-kernels.cu`
  - `test/api/test_muse_auto.py`
  - `docs/muse_glimmer.md`
  - `docs/muse_glimmer_optimization.md`（本文档）

> 第二轮优化（sliding-window prefill、原生 INT4 embedding、GPU logits softcap/采样、batch>1 正确性）已完成并验证，尚未提交，详见第 8 节。
> 第三轮优化（group_size=256 专用 W4A16 GEMV）已完成并验证，尚未提交，详见第 9 节。
> 第四轮优化（group_size=256 W4A8：动态 per-token INT8 激活 + dp4a，以及 qkv/gate 与 mlp gate/up 共享激活量化的多线性融合）已完成并验证，尚未提交，详见第 10 节。
> 第五轮优化（prefill n>16 的 W8A8 INT8 tensor core 路径，基于 cuBLAS INT8 GEMM）已完成并验证，尚未提交，详见第 11 节。  
> 第六轮优化（DFlash2 草稿模型与多 token 验证、TP2 张量并行）已完成并验证，尚未提交，详见第 12、13 节。  
> 第七轮优化（sliding prefill FlashInfer、W8A8 多线性共享激活量化、DFlash selector 置信度截断）已完成并验证，尚未提交，详见第 14 节。  
> 第八轮优化（TP2 草稿/ lm_head 分片、selector TopK 加速、DFlash 验证路径修复与数值回退）已完成并验证，尚未提交，详见第 15 节。  
> `ftllm launch` 网页启动器的自动配置现已支持 Muse-Glimmer（单卡或双卡 TP、FP16、默认 128K 上下文，可附带外部 DFlash2 草稿预算）。

### 编译方式（使用已有缓存）

```bash
ninja -C build-venv tools/ftllm/libfastllm_tools.so -j$(nproc)
```

本次开发验证使用的动态库：

```text
build-venv/tools/ftllm/libfastllm_tools.so
```

构建配置：CUDA ON、CUDA_ARCH=75、USE_NUMAS=OFF、Release。

---

## 2. 已完成的模型规格

真实模型目录：

```text
/home/wd/models/Muse-Glimmer-1.5-30B-INT4
/home/wd/models/Muse-Glimmer-1.5-30B-INT4-assistant
```

### 文本模型配置

- Dense 模型，约 29.6B 参数（含视觉）
- 52 层，3:1 结构：`[Local, Local, Local, Global]`
  - 39 层 sliding_attention，window=2048
  - 13 层 full_attention，位于 3、7、11、...、51，全部 NoPE
- hidden_size=6656
- intermediate_size=19968
- vocab_size=202048
- GQA：32 Q heads / 2 KV heads，head_dim=128
- q/k 无权重 RMSNorm，q 额外乘 `qk_scale_factor=3.87`
- attention scaling = `1 / sqrt(head_dim)`
- gated attention：`attn_out * sigmoid(attn.gate_proj(x))`
- local 层 RoPE theta=500000；global 层 `layer_rope_theta=0`（NoPE）
- centered RMSNorm：decoder 内所有 norm 是 `norm(x) * (1 + weight)`
- post-attention / post-ffn norm 的 eps=1e-8
- 其余 norm eps=1e-5
- embedding 查表后还有一次无权重 RMSNorm
- logits：`output_multiplier=0.19611613513818404`，再做 `20 * tanh(x / 20)`
- `lm_head` 与 `embed_tokens` 都使用 INT4 权重

### INT4 权重布局

官方 INT4 为 `fractional_q4`，group_size=256：

```text
<module>.weight_packed: U8   [N, K/2]
<module>.weight_scale:  F16  [N, K/256]
<module>.weight_offset: F16  [N, K/256]
```

- packing：`q_even = packed & 0x0F; q_odd = packed >> 4`（偶数列在低 nibble）
- dequant：`(q + offset) * scale`
- 权重列表：`model.language_model.embed_tokens`、`lm_head`、每层 attn `q/k/v/o/gate_proj`、mlp `gate/up/down_proj`
- 真实模型张量命名已核对，与上述布局完全一致

### 视觉塔（尚未接入）

- 50 层 ViT-G/14，width=1536，patch=14，temporal=2，merge=2
- 语言模型外还有 vision tower、vision adapter、vision projection
- 视觉权重混合量化：
  - `int4_affine` gs32：`q/k/proj/fc1`
  - `int8_symmetric` gs32：`v/fc2`（等价 GGUF Q8_0）
- 当前 `MuseGlimmerModel::GetTensorMap` 会过滤所有 `model.vision*` 权重

### DFlash2 草稿（尚未接入）

`Muse-Glimmer-1.5-30B-INT4-assistant`：

- 5 层 DFlash2DraftModel
- hidden_size=6656，32Q/8KV，head_dim=128
- block_size=16，mask_token_id=201818
- target_layer_ids=[1,13,25,37,49]
- conv_kernel_size=2，conv_group_size=16
- selector_rank=256，selector_top_k=16
- 权重也是 packed fractional Q4 gs256（W4A16）

---

## 3. 已实现代码要点

### 3.1 `src/model.cpp`：Muse packed INT4 加载

新增逻辑：

1. `TryGetMusePackedInt4GroupCnt` 识别：
   - `.weight_packed` dtype=`U8`
   - 同名 `.weight_scale` 与 `.weight_offset` dtype 都是 F16/F32
   - shape 推导 groupCnt（实际为 256）
2. `PackedInt4GroupInfo` 新增：
   - `isMuse`
   - `logicalColumnsMultiplier = 2`
   - `offsetTensorName`
3. `SafeTensorItem::CreateBufferWithMusePackedInt4Group`：
   - 目标 `INT4_GROUP`：
     - 交换每个字节的高/低 nibble，转换成 FastLLM 规范的高 nibble 偶数列
     - `scalesBuffer[i] = scale`
     - `minsBuffer[i] = scale * offset`
   - 目标 `FLOAT16`：
     - 直接反量化输出 F16（保留分支；第二轮起 `embed_tokens` 已改为直接保留 `INT4_GROUP`）
4. `IsSafeTensorQuantAuxTensorName` 识别 `.weight_offset` 为辅助张量
5. 准备阶段：
   - `realShape.back() *= packedInt4Info.logicalColumnsMultiplier`（Muse 是 2，原来是 8）
   - 第二轮起 `embed_tokens` 不再强制 `FLOAT16`，统一保留 `INT4_GROUP`
6. 加载阶段：
   - Muse 分支调用 `CreateBufferWithMusePackedInt4Group`
   - scale/offset 以 FLOAT32 读出，避免 F16 直接参与主机计算

注意：
- `INT4_GROUP` 的 groupCnt=256 在当前 CPU / CUDA 路径都能工作，已实测
- `embed_tokens` 已改为原生 INT4 lookup（见第 8.2 节），不再占用约 2.7GB F16 空间

### 3.2 `src/models/muse_glimmer.cpp`

主要方法：

- `InitParams`：读取嵌套 `text_config`，解析：
  - `layer_types`
  - `layer_rope_theta`
  - `hidden_size / heads / kv_heads / head_dim`
  - `sliding_window / rms_norm_eps / post_norm_eps`
  - `qk_scale_factor / output_multiplier / final_logit_softcapping`
  - 生成 `__muse_embed_norm.weight` 与 `__muse_qk_norm.weight` 两个全 1 权重
- `OnModelWeightsLoaded`：
  - 将每层的 `input_layernorm / post_attention_layernorm / pre_feedforward_layernorm / post_feedforward_layernorm` 权重加 1，折叠 centered RMSNorm
  - 最终 `model.language_model.norm.weight` 保持原样（非 centered）
- `GetTensorMap`：
  - 只保留 `model.language_model.*` 和 `lm_head.*`
  - 视觉相关权重直接跳过，不加载
- `NeedAttentionMask`：
  - `qlen == 1 || qlen >= 1024` 返回 false（与 Gemma4/Qwen3 模式一致）
- `GetKVCacheRetainedTokens`：
  - full 层返回 -1（无界）
  - local 层返回 `max(0, sliding_window - 1)` = 2047
- `EnsureRopeTables`：
  - 按 `layer_rope_theta` 懒加载 sin/cos 表，按每层不同 theta 缓存
  - 当前最小 16384 位置，按 4096 对齐增长
- `BuildSlidingMask`：
  - 支持 2D/3D attentionMask（单请求、batch 左填充）
  - 用当前 query block 的最后一个 token 计算 slot 到绝对位置的 offset：
    - `slotOffset = lastQueryAbs - (pastLen + qLen - 1)`
    - `keyAbs = k + slotOffset`
  - mask 条件：`keyAbs > queryAbs`（causal）或 `queryAbs - keyAbs >= sliding_window`
  - 同一个 forward 中所有 local 层复用一份 sliding mask
- `RunForward`：
  - embedding -> F16 -> 无权重 embedding RMSNorm
  - 52 层：
    1. `input_layernorm`（已折叠 `1+w`）
    2. `q/k/v/gate_proj` 线性层
    3. reshape 后 q/k 无权重 RMSNorm，q 乘 `qk_scale_factor`
    4. local 层应用 RoPE（global 层跳过）
    5. permute 成 `[bsz*kv_heads, seq, head_dim]`，写 KV cache
    6. attention：group=16，scale=`1/sqrt(128)`，maskType=1
    7. local 层 KV 压缩：
       - 超过 `retainedTokens + unitLen`（unitLen CPU=64 / CUDA=128）后
       - `Split` 取最后 2047 个 token
       - `CopyFrom` 回 cache 后再 `Expansion` 恢复可写容量
    8. attention 输出 reshape，`SigmoidMulTo(qkv, gate)`，`o_proj`
    9. `post_attention_layernorm`（eps=1e-8）后残差
    10. `pre_feedforward_layernorm` -> SwiGLU -> `down_proj`
    11. `post_feedforward_layernorm`（eps=1e-8）后残差
  - 最后 token final norm -> `lm_head` -> F32
  - logits 上 CPU 做 `tanhf(x * output_multiplier / softcap) * softcap`
  - `LLMSampling` 按 `GenerationConfig` 采样
- `Forward` / `ForwardBatch`：
  - 统一调用 `RunForward`
  - 当前 `ForwardBatch` 假设 `inputIds` 是 `[batch, maxLen]` 左填充布局，`pastKeyValues` 是每层一个合并 batch 的 cache（`[batch*kv_heads, seq, hd]`）

### 3.3 其他文件

- `src/models/basellm.cpp`：`SetDataType` 允许 `muse_glimmer` 使用 F16/BF16
- `tools/src/pytools.cpp`：`set_model_atype("auto")` 对 `muse_glimmer` 选择 FLOAT16
- `MuseGlimmerModel` 构造函数直接设置：
  - `dataType = FLOAT16`
  - `kvCacheDataType = FLOAT16`

---

## 4. 已完成的验证与测试脚本

测试脚本和 fixture 位于 `/tmp/opencode`（切换会话后如果 `/tmp` 未清空可直接复用；建议把关键脚本复制进仓库或重新生成）：

- `/tmp/opencode/make_muse_tiny.py`
  - 生成 tiny Muse 模型（hidden=256、intermediate=512、8 层、4Q/2KV、head_dim=64、sliding_window=4、vocab=512）
  - 按官方 fractional Q4 gs256 布局打包权重
  - 同时保存反量化后的参考权重
- `/tmp/opencode/make_refs.py`
  - 用 `transformers` 的 `MuseGlimmerForConditionalGeneration` 生成参考 logits / 贪心 token 序列
- `/tmp/opencode/test_muse_steps.py [cpu|cuda:0]`
  - 对比 fastllm 与 transformers 的 5 步 logits 和 token
  - 覆盖短 prompt、等于/超过 sliding_window、decode
- `/tmp/opencode/test_muse_compact.py [cpu|cuda:0]`
  - 生成 80 个 token，对比长 decode（触发 local KV 压缩）与重新 prefill 的 logits
- `/tmp/opencode/test_muse_tiny.py`
  - 单 prompt 简单检查
- `/tmp/opencode/test_muse_real.py`
  - 真实模型加载 + 生成，默认 prompt 来自 `/tmp/opencode/real_ids.txt`
- `/tmp/opencode/test_muse_real36.py` / 长 prompt 版本
  - 真实模型长 prompt（2100 token）prefill 验证

### 已验证结论

1. Tiny 模型：
   - CPU / CUDA 路径与 transformers 参考 logits 余弦相似度 > 0.999，最大误差约 0.003~0.006（F16 激活 vs F32 参考）
   - 多组 prompt、超过 sliding_window、逐步 decode 的 token 基本一致
   - 80 步 decode 在触发 local KV 压缩后结果仍与重新 prefill 一致（CPU/CUDA 都通过）
2. 真实模型：
   - 单张 RTX 2080 Ti 22GB 可加载（约 16s）
   - 单卡 decode 约 23.5 tok/s（F16 激活、packed INT4、未做融合 kernel）
   - 2100 token 长 prompt prefill 正常，无崩溃
   - Chat 模板 + 生成能正确回答 `23 + 19 = 42`

### 当前测试命令

```bash
# 重建
ninja -C build-venv tools/ftllm/libfastllm_tools.so -j$(nproc)

# tiny 对齐测试
python3 /tmp/opencode/test_muse_steps.py cpu
python3 /tmp/opencode/test_muse_steps.py cuda:0

# local KV 压缩测试
python3 /tmp/opencode/test_muse_compact.py cpu
python3 /tmp/opencode/test_muse_compact.py cuda:0

# 真实模型
python3 /tmp/opencode/test_muse_real.py cuda:0
```

注：`test_muse_steps.py` 中第 4 组 `border4` 第 5 步因 tiny 模型 logits 幅度非常小（约 0.05）出现单 token 贪心翻转，但 logits 余弦仍为 0.9996，不是结构错误。

---

## 5. 已知问题 / 风险点（优先检查）

### 5.1 `ForwardBatch` 多请求（部分完成）

- 第二轮已补充调度器使用的指针型 `ForwardBatch` 重载，并发两个真实请求的输出与单请求完全一致（见 8.4）。
- 当前为 per-request 顺序执行，未做融合 batch decode/prefill 算子。
- 旧 `ResponseBatch` 风格的 `[batch, maxLen]` 左填充批量输入仍未单独做端到端测试。
- 仍可继续：
  - local 层 compaction 后多 batch 的 slotOffset 融合测试
  - 融合 batch 线性层 / attention

### 5.2 长 prefill local 层 dense mask 内存开销（已部分优化）

第二轮已实现 CUDA 单请求 F16 的专用 sliding-window prefill kernel（见第 8.1 节）：

- local 层按 query chunk 分块，只对窗口内 key 做 QK/AV，不再构建 dense mask
- 仍走 dense mask 的情况：
  - CPU 路径
  - `bsz > 1` 或带外部 padding mask 的 prefill
  - 非 F16 激活
- 后续可把该 kernel 扩展到 batch>1 / 带 padding mask，并考虑 CPU 分块路径。

### 5.3 KV cache 目前是每层普通 Data

- local 层已经做到有界（保留 2047 token）
- global 层（13 层）目前是完整 FP16 KV，没有量化
- QAT 配方要求：
  - local 层：BF16/FP16 KV
  - global 层：非对称 INT4 group32 KV（per token per KV head，scale+offset）
- 后续：
  - global 层 KV 按 QAT 配方压缩，否则 1M 上下文仍然放不下
  - 可考虑 paged KV / CUDA Graph / 环形缓冲
  - 当前 local KV compaction 每次 `Split + CopyFrom + Expansion`，有拷贝开销，可改成 ring buffer

### 5.4 `embed_tokens` 显存（已优化）

- 第二轮已实现 CPU/CUDA 原生 INT4 lookup，`embed_tokens` 保持 packed INT4，不再反量化成 2.7GB F16
- 权重约 0.67GB + scale/offset，比 F16 节省约 1.9GB 显存
- 详见第 8.2 节

### 5.5 真实模型参考对齐

- tiny 模型已对齐；真实模型目前只做了生成正确性 smoke test
- 建议用一个轻量方式对齐真实模型前若干 token logits：
  - 用 vLLM 的 Muse 实现或官方 muse-inference 跑同一 prompt 导出 logits
  - 对比第一 token logits 余弦 / top-k 重合率
- 重点确认：
  - q/k 行顺序（HF half-split rotate_half 顺序）在真实权重上正确
  - global 层 NoPE、local 层 RoPE 层选择正确
  - 真实 tokenizer chat template 下 reasoning 输出行为

### 5.6 量化激活（QAT 配方）已实现 W4A8

- 官方 QAT 是 `INT4w / INT8a / Q4-global-KV`：
  - 线性层输入：动态 per-token 对称 INT8
  - global KV：非对称 INT4 group32（尚未实现）
- 第四轮已实现 gs=256 的 W4A8 线性层路径（`n <= 16` 的 decode / 小 batch prefill），见第 10 节：
  - 激活按 token 动态量化为对称 INT8；
  - 权重保持 packed INT4 + per-group half scale/min；
  - 使用 `__dp4a` 计算 `scale_x * (scale_w * dot(q_x, q_w) + min_w * sum(q_x))`。
- 第五轮已为 `n > 16` 的 prefill 接入 W8A8 INT8 tensor core 路径（权重按行重新量化为 INT8 + 动态 per-token INT8 激活 + cuBLAS INT8 GEMM），见第 11 节。
- 可用 `FASTLLM_INT4G_DISABLE_G256_W4A8=1` 回退到 W4A16 gs256 专用 GEMV；可用 `FASTLLM_INT4G_DISABLE_G256_W8A8_PREFILL=1` 回退 prefill 到 W4A16 反量化 + cuBLAS。

### 5.7 采样与输出

- 第二轮已把 logits softcap 移到 GPU，并接通 CUDA top-k 采样路径（见 8.3）；进一步单 kernel 融合仍可继续
- `lm_head` 每次 decode 会做完整 202k 词表投影；可考虑：
  - 融合 softcap + top-k / argmax
  - 若只需贪心，尝试在 GPU 直接取 argmax 减少 D2H/CPU 扫描
- 当前 `LLMSampling` 使用传入 `GenerationConfig`，已支持 top_k/top_p/temperature/repeat_penalty，但真实模型性能测试应统一使用 `do_sample=False`。

### 5.8 当前模型只支持文本

- `GetTensorMap` 直接跳过 `model.vision*`
- 图像/视频占位 token（`image_token_id=200092`、`video_token_id=200091`）尚未处理
- 视觉塔 + adapter/projection 尚未实现

---

## 6. 后续优化路线（建议顺序）

### P0：整理与提交

1. 按规范整理提交（可拆分为：loader、model、docs）
2. 将 `/tmp/opencode` 中的测试脚本整理进仓库测试目录（可选但推荐）
3. 验证 `ForwardBatch` / `ResponseBatch` batch>1
4. 对比真实模型参考 logits（vLLM / muse-inference）

### P1：长上下文与 KV

1. local 层 attention 分块计算，消除完整 dense mask
2. local 层 KV ring buffer，替代 Split/CopyFrom/Expansion 拷贝
3. global 层 QAT INT4 gs32 KV：
   - FastLLM 已有 `INT4_GROUP32` 对称压缩格式，但 Muse 是非对称 fp16 scale + offset
   - 可参考 `INT4_GROUP32` 增加 Muse 专用 KV dtype 或扩展元数据
4. chunked prefill / paged attention / CUDA Graph（先用已有框架能力）

### P2：线性层与融合算子

1. 现状：
   - decode 小 batch 走 `FastllmCudaHalfMatMulFloatInt4Group`；第三轮已为 groupCnt=256 增加专用 W4A16 GEMV（见第 9 节）
   - prefill n>16 走反量化到 FP16 scratch + cuBLAS
   - Marlin 目前 `FastllmCudaInt4GroupMarlinEnabled` 只支持 groupCnt 32/128；group_size=256 扩展已评估并回退（见 8.5）
2. 优化方向：
   - 已完成：groupCnt=256 专用 W4A16 GEMV（见第 9 节）
   - 已完成：groupCnt=256 W4A8（动态 per-token INT8 激活 + `__dp4a`，见第 10 节，decode 约 +21%）
   - 已完成：prefill n>16 的 W8A8 INT8 tensor core 路径（cuBLAS INT8 GEMM，见第 11 节，prefill 约 +30%~40%）
   - 后续：不一定需要自定义 INT4 on-the-fly IMMA kernel；若继续压缩 prefill，可考虑 per-group scale 融合或自定义 m8n8k16 kernel
   - 后续融合：
     - RMSNorm + QKV/gate 激活量化（q/k/v/gate 与 mlp gate/up 共享量化结果）
     - SwiGLU + down_proj 激活量化
     - sigmoid(gate) 乘 attention 输出 + o_proj 激活量化
     - QK norm + RoPE
     - lm_head + output_multiplier + softcap + sampling
3. 目标平台 2×T10 16GB 需要：
   - TP2 分片（embedding/lm_head 以及 dense 线性层）
   - 结合已有 multicuda/TP 基础设施

### P3：多模态视觉编码器

1. 读取：
   - `model.vision_tower.*`
   - `model.vision_adapter.*`
   - `model.vision_projection.weight`
2. 结构：
   - patch_embedding：`temporal(2) * 3 * patch(14)^2` -> hidden 1536
   - 位置编码网格双线性插值（`grid_sample` align_corners=False）
   - Vision Attention：Q/K/V 有 bias，2D axial RoPE，window/full 交替
   - LayerNorm + GELU MLP
   - patch merge 2×2 -> vision_adapter fc1/fc2 -> vision_projection -> hidden 6656
   - `image_token_id=200092`、`video_token_id=200091`
3. 量化：
   - vision tower 权重：`int4_affine` gs32（q/k/proj/fc1）与 `int8_symmetric` gs32（v/fc2）
   - 现有 `INT4_GROUP32`/`INT8_PERCHANNEL` 可评估复用或新增 gs32 视觉量化格式
4. 复用 `src/models/gemma4.cpp` 的 multimodal 管线思路（pixel_values / position ids / image features merge）

### P4：DFlash2 投机解码（已完成，见第 12 节）

1. 加载 `Muse-Glimmer-1.5-30B-INT4-assistant`
2. 结构：5 层 DFlash2DraftModel，block=16，target layers `[1,13,25,37,49]`
3. 需要：
   - 目标模型抽取指定层 hidden states
   - selector（rank=256, top_k=16）
   - conv kernel 2 + block mask token 201818
   - 草稿权重 W4A16 INT4 gs256
   - 验证与接受 token 逻辑
4. 现有 FastLLM 已有 DFlash2 相关代码：
   - `src/models/qwen_dflash_runtime.h`
   - `src/devices/cuda/fastllm-dflash-selector.cuh`
   - `src/devices/cuda/attention/fastllm-dflash-graph.cuh`
   - `src/models/qwen4_exp*` / `qwen3_5.cpp` 中的 DFlash 集成
   - 可复用 selector/runtime 思路，主要适配 Muse target 的层输出和 global NoPE 结构

---

## 7. 快速继续开发检查表

- [ ] 提交当前分支改动
- [x] 跑通 `test_muse_steps.py` / `test_muse_compact.py`（`border4` 单 token 贪心翻转仍是已知小 logits 现象）
- [x] 实现 batch>1 端到端测试（并发请求验证通过；当前 per-request 顺序执行，未做融合 batch 算子）
- [ ] 真实模型 logits 对齐（tiny 已对齐；真实 30B 外部参考 logits 未导出）
- [x] local prefill 分块 attention（CUDA、单请求、F16、无外部 padding mask 路径；CPU/batch>1 仍走 dense mask）
- [ ] local KV ring buffer
- [ ] global INT4 gs32 KV
- [x] group256 专用 W4A16 GEMV（decode 约 +6.5%，见第 9 节）
- [x] W4A8（gs256 动态 per-token INT8 激活 + dp4a，decode 约 +21%，见第 10 节）
- [x] prefill n>16 W8A8 INT8 tensor core（cuBLAS INT8 GEMM，1024~4096 prefill 约 +29%~40%，见第 11 节）
- [x] embedding 原生 INT4 lookup（CUDA + CPU）
- [x] TP2 支持（Muse 专用线程级张量并行，2×CUDA，见第 13 节）
- [ ] 视觉塔
- [x] DFlash2 投机解码（草稿投影/卷积/attention/selector + 贪心/拒绝采样验证，见第 12 节）
- [x] TP2 草稿/lm_head 分片与 selector TopK 加速（见第 15 节）
- [ ] 自定义 INT4 on-the-fly m8n8k16 prefill kernel（可选后续）

---

## 8. 第二轮优化记录（已实现，未提交）

### 8.1 local 层 sliding-window prefill（`muse-glimmer-kernels.cu`）

- 新增 `FastllmCudaMuseSlidingAttentionPrefill`：
  - 仅用于 local/sliding 层、`bsz == 1`、`seqlen > 1`、CUDA、F16、`attentionMask` 为空的单请求 prefill；
  - 支持 GQA（2 KV heads / 32 Q heads）；
  - 按 query chunk（256，内存不足自动减半）计算，只对窗口内 key 做 QK/AV，不再构造 `[qLen, kLen]` dense mask；
  - 支持 `keySlotOffset`，因此 local KV 压缩后 slot 与绝对位置的偏移仍正确；
  - softmax 在 kernel 内完成 causal + sliding-window mask，并只清零可见区外的首尾段；
  - scratch 使用 `FastllmCudaTryMalloc`，最多 64 MiB，分配失败会缩小 chunk 或返回 false 回退。
- `MuseGlimmerModel::RunForward` 在满足条件时直接调用该 kernel，否则保持原 `Attention`/`BuildSlidingMask` 路径。
- 可用环境变量 `FASTLLM_MUSE_DISABLE_SLIDING_PREFILL=1` 关闭快速路径用于 A/B 对比。

验证结果：

- tiny 模型 1100 token（sliding_window=4）与优化前 logits 对齐：`max ≈ 0.0015`，`cos ≥ 0.9999`，3 步 token 完全一致；
- 真实模型 2100 token prompt 输出 token 仍为 `[13544, 3495]`；
- 真实模型 4096 token prefill：约 7.62s（关闭快速路径约 7.67s）；
- 真实模型 8192 token prefill：约 11.66s，关闭快速路径在 22GB 2080 Ti 上因 dense mask/workspace 内存压力加载阶段即 OOM。

### 8.2 `embed_tokens` 原生 INT4 lookup

- 加载层不再把 Muse 的 `embed_tokens` 反量化为 F16，保持 `INT4_GROUP`（gs=256）打包布局；`CreateBufferWithMusePackedInt4Group` 的 INT4 路径直接复用。
- CPU：
  - `CpuEmbedding::Reshape` 允许 `INT4_GROUP` 并输出 F16；
  - `CpuEmbedding::Run` 增加 INT4_GROUP 按行反量化查表。
- CUDA：
  - 新增 `FastllmCudaInt4GroupEmbeddingKernel` + `FastllmCudaEmbeddingInt4Group`（`fastllm-linear-int4group.cu`）；
  - `CudaEmbedding::Run` 在权重为 `INT4_GROUP` 时走该 kernel；
  - scale/min 复用 `FastllmCudaInt4GroupEnsureScalesMinsAndBiasOnDevice`。
- 效果：
  - `embed_tokens` 从约 2.7GB F16 降为约 0.8GB INT4（含 scale/min），节省约 1.9GB 显存；
  - 真实模型加载时间从约 15.6s 降到约 11.8s；
  - 真实模型生成 token 与之前完全一致，decode 约 23.5 tok/s（F16 激活、通用 INT4 GEMV）。

### 8.3 GPU logits softcap 与 CUDA 采样路径

- 新增 `FastllmCudaMuseApplyLogitTransform`（`muse-glimmer-kernels.cu`）：
  - 在 CUDA 上直接对 F32 logits 做 `tanh(x * output_multiplier / cap) * cap`（或 `x * output_multiplier`）。
  - 普通生成路径不再把 202k logits 复制到 CPU 做 softcap；保持 logits 在 CUDA 上，
    `LLMSampling` 走已有 `CudaSamplingCandidates`（top-k 在 GPU 完成，只回传候选）。
  - 请求 `output_logits` 时仍按需 D2H 回传完整 logits，用于测试/调试。
- 验证：同一 prompt 下 `output_logits=False` 与 `output_logits=True` 生成 token 完全一致。
- 说明：未做 top-k/softcap 的完全单 kernel 融合，只把 softcap 与采样前 logits 搬运解耦。

### 8.4 batch>1 / 并发请求验证

- 修复 `basellm::ForwardBatch` 通用逐请求回退路径对空 `attentionMask` / `positionIds` 指针解引用的问题。
- `MuseGlimmerModel` 新增调度器使用的指针型 `ForwardBatch` 重载：
  - 按请求切片输入并直接使用各自的 KV cache，不再通过 `Mul` 克隆/回写 cache；
  - 每个请求保持独立配置/token 历史，logits 按行写回。
- 真实验证：同一模型并发启动两个请求（`set_max_batch=4`），输出 token 与分别单请求结果完全一致。
- 说明：当前仍为 per-request 顺序执行，未做真正的融合 batch decode/prefill 算子。

### 8.5 已评估但未采用

- 尝试把 Marlin 扩展为 group_size=256（使用 FP16 zero point）：
  - tiny 模型精度通过，但真实 2080 Ti 上 decode 从约 23.6 tok/s 降到约 21.0 tok/s，且首次使用需要额外 repack 显存与时间；
  - 已回退该改动，Marlin 仍只用于 group 32/128 的既有路径。

### 8.6 后续可继续

- 为 sliding prefill 增加 batch>1 / 带 padding mask 的支持，使多请求 prefill 也免去 dense mask；
- CPU local prefill 仍用 dense mask，长上下文 CPU 可继续优化；
- 融合算子（SwiGLU/o_proj/QK norm+RoPE、lm_head+softcap+sampling）；
- local KV ring buffer、global INT4 KV、TP2、视觉塔、DFlash2。

---

## 9. 第三轮优化记录（已实现，未提交）

### 9.1 group_size=256 专用 W4A16 GEMV

- 文件：`src/devices/cuda/linear/fastllm-linear-int4group.cu`
- 新增 `FastllmGemvHalfInt4GroupG256KernelWarpMultiRow<W, PART>`：
  - 当 `groupCnt == 256 && m % 256 == 0` 时启用，覆盖 decode 小 batch 和 prefill n<=16 的 GEMV 路径（n>16 仍走反量化 + cuBLAS）；
  - 每 16 个元素为一个 unit，group 下标由运行时除法 `i / groupCnt` 改为 `u >> 4`；
  - 保持与通用 warp kernel 完全相同的 lane 遍历顺序和累加顺序，因此数值逐 bit 一致；
  - 反量化使用成对 `__floats2half2_rn` + `__half22float2`，仍保留原有 FP16 舍入语义；
  - 主循环 `#pragma unroll 4`，权重流式加载使用 `__ldcs`，减少对 activation / scale / min 的 L1/L2 污染；
  - 支持环境变量 `FASTLLM_INT4G_DISABLE_G256_GEMV=1` 回退到通用 warp kernel，便于 A/B 对比。
- 验证结果：
  - 真实模型固定 prompt 的首 token logits 与通用 kernel 逐字节一致（`equal=True, maxdiff=0.0`）；
  - 64 token 贪心输出完全一致；
  - 单卡 RTX 2080 Ti 22GB、F16 激活，64 token 生成：
    - 通用 path：约 `23.42 tok/s`
    - 专用 gs256 path：约 `24.92 ~ 24.95 tok/s`（约 `+6.5%`）
  - nsys profile 显示专用 GEMV 仍占总 GPU 时间约 80%+，已接近该卡实际显存带宽上限；进一步明显提升需要 W4A8、融合算子、batch/投机解码或 TP2。
- 已尝试但未采用：
  - 每 lane 处理 32 个元素（16B 权重加载、每 warp 4 个 group）：约 `23.0 tok/s`，受 group 数尾部不均和寄存器占用影响反而变慢；
  - 每 warp 一次计算多行输出以复用 activation：rows=2 约 `24.26 tok/s`、rows=4 约 `21.5 tok/s`、rows=8 约 `17.2 tok/s`，说明当前瓶颈不是 activation 读取，而是显存带宽/寄存器占用。

---

## 10. 第四轮优化记录（已实现，未提交）

### 10.1 group_size=256 W4A8（动态 per-token INT8 激活 + dp4a）

- 文件：`src/devices/cuda/linear/fastllm-linear-int4group.cu`
- 针对 Muse 官方 QAT 的 `INT4w / INT8a` 配方，新增：
  - `FastllmCudaInt4G256QuantizeActKernel`：
    - 每个 token 一行，动态计算 `max_abs` -> `scale_x = max_abs / 127`；
    - 输出对称 INT8 激活 `q_x`（clamp 到 `[-127, 127]`）和每个 256 组内 `sum(q_x)`；
    - 每行 launch 256 线程（8 warp），先 block 内求 max，再按 warp 负责 group 量化并做 warp 归约求 group sum；向量化 16B/8B 读写。
  - `FastllmGemvHalfInt4GroupG256W4A8Kernel<W, PART>`：
    - warp 处理一行输出；每 16 lane 负责一个 256 元素 group，一次处理 2 个 group；
    - 每 lane 一次读 16 元素（8B INT4 权重 + 16B INT8 激活），用 `__byte_perm` 将偶/奇 nibble 与对应激活 byte 对齐，再用 `__dp4a` 计算 4 组 int8 点积；
    - 用 `__shfl_xor_sync` 在 16 lane 子 warp 内归约 group 点积，再按 `scale_x * (scale_w * dot + min_w * sum_qx)` 累加；
    - 支持 `n = 1..8` 直接模板展开、`n = 9..16` 分块调用；`n > 16` prefill 后续在第五轮接入 W8A8（见第 11 节）；
    - 激活量化临时缓冲通过 `FastllmBorrowCudaTempBuffer` 借用，单次线性层内完成 quantize + GEMV。
  - 在 `FastllmCudaHalfMatMulFloatInt4Group` 中接入条件：
    - `!routedMoeWeight && !useZeroPoint && groupCnt == 256 && m % 256 == 0 && n <= 16`；
    - 支持环境变量 `FASTLLM_INT4G_DISABLE_G256_W4A8=1` 回退到 W4A16 专用 gs256 GEMV 做 A/B 对比。
- 验证结果（单卡 RTX 2080 Ti 22GB）：
  - 64 token 生成：W4A16 约 `24.94 tok/s` -> W4A8 约 `30.23 tok/s`（约 `+21%`）；
  - 加载时间约 `7.0s`（W4A16 约 `7.4s`，无额外权重 repack）；
  - 64 token 贪心输出与 W4A16 完全一致；
  - 数学 prompt `What is 23 + 19?` 均正确输出 `42`；`The capital of France is` 输出 `Paris`，文本与 W4A16 一致；
  - 首 token logits 对比 W4A16：`cos ≈ 0.9945`、top-5 overlap 4/5、top-1 一致（差异来自动态 INT8 激活量化，符合 W4A8 预期）；
  - nsys profile：W4A8 GEMV 约占总 GPU 时间 `80.5%`，激活量化 kernel 约 `3.9%`（平均约 `3.1us/call`）；GEMV 有效权重带宽已接近该卡 copy 实测带宽（约 `485 GB/s`）。
- 后续可继续：
  - prefill `n > 16` 接入 INT8 tensor core / W4A8；
  - 其它融合算子与 local KV ring buffer / global INT4 KV / TP2 / 视觉塔 / DFlash2。

### 10.2 共享激活量化的多线性融合（q/k/v/gate 与 mlp gate/up）

- 文件：
  - `src/devices/cuda/linear/fastllm-linear-int4group.cu`
  - `src/models/muse_glimmer.cpp`
- 新增 `FastllmCudaInt4GroupG256W4A8MultiLinear`：
  - 对同一输入激活只做一次动态 INT8 量化（qA / scalesX / group sums），然后连续对多个权重执行 W4A8 GEMV；
  - 校验所有 weight/output 的合法性后才准备输出，不满足条件时完整回退到原逐层 `Linear` 路径；
  - 输出准备与单线性路径保持一致，共享临时 scratch 通过 `FastllmBorrowCudaTempBuffer` 借用。
- Muse `RunForward` 接入：
  - `self_attn.q_proj / k_proj / v_proj / gate_proj` 4 个投影共享同一次激活量化；
  - `mlp.gate_proj / up_proj` 2 个投影共享同一次激活量化；
  - 每层激活量化次数从 8 次降到 4 次（剩余 o_proj / down_proj 输入唯一，以及 lm_head）。
- 验证结果：
  - 首 token logits 与原 W4A8 单线性路径逐字节一致；
  - 64 token 贪心输出完全一致；
  - 64 token 生成从约 `30.23 tok/s` 提升到约 `30.81 ~ 30.83 tok/s`；
  - 量化 kernel 调用次数/耗时约减半（profile：从约 `46.8ms` 降到 `25.9ms` / 36 次 warmup+decode forward）。
- 已尝试但未采用：
  - 把 `SigmoidMulTo` / `Silu+MulTo` 与激活量化合并成单 kernel：虽然少了一次 launch，但每行只有 1 个 block（decode n=1），SiLU 的 exp 计算在单 SM 上串行化，mode1 平均约 `10.2us/call`，总耗时反而比独立 kernel 路径更慢，已回退。
- 说明：当前 decode 仍主要受 W4A8 GEMV 权重带宽限制（约 82% 时间），进一步明显提升需要减少每 token 权重读取（投机解码 / 多 token 验证）或 TP2。

---

## 11. 第五轮优化记录（已实现，未提交）

### 11.1 prefill n>16 的 W8A8 INT8 tensor core 路径

- 文件：`src/devices/cuda/linear/fastllm-linear-int4group.cu`
- 之前 `n > 16` 的 prefill 走 `INT4_GROUP -> FP16 反量化 scratch -> FP16 cuBLAS GEMM`。本轮新增 W8A8 路径：
  - `FastllmCudaInt4G256RepackWeightInt8Kernel`：
    - 每个输出行一个 block，先求整行反量化后的 `max_abs`，得到 per-row INT8 scale；
    - 第二次遍历 packed INT4，按 Muse `scale*q + min` 反量化并对称量化为 INT8（clamp `[-127,127]`）写入共享临时缓冲。
  - 激活量化直接复用 `FastllmCudaInt4G256QuantizeActKernel`（动态 per-token 对称 INT8 + scale）。
  - `cublasGemmEx` 使用 `CUDA_R_8I × CUDA_R_8I -> CUDA_R_32I`，`CUBLAS_COMPUTE_32I` + `CUBLAS_GEMM_DEFAULT_TENSOR_OP` 执行 INT8 tensor core GEMM。
  - `FastllmCudaInt4G256W8A8ScaleKernel`：把 INT32 结果乘 `scale_x[token] * scale_w[out_channel]`，加 half bias 后写回 FP16 输出。
  - 临时缓冲使用 `FastllmBorrowCudaTempBuffer`：权重 INT8 缓冲一次占用，激活/INT32 输出按 token tile（最大 2048 行）分块，按剩余 workspace 动态减小 tile，空间不足时自动回退原 W4A16 prefill 路径。
  - 支持环境变量 `FASTLLM_INT4G_DISABLE_G256_W8A8_PREFILL=1` 回退到 W4A16 反量化 + cuBLAS 做 A/B 对比。
- 性能（RTX 2080 Ti 22GB，随机 token prompt，含首 token）：
  - 1024 token prefill：`0.929s -> 0.719s`（约 `1.29x`）
  - 2048 token prefill：`1.643s -> 1.176s`（约 `1.40x`）
  - 4096 token prefill：`3.528s -> 2.558s`（约 `1.38x`）
  - decode 路径未受影响，仍约 `30.8 tok/s`
- 精度验证：
  - 19 token 数学 prompt `What is 23 + 19?`：输出仍为正确的 `42`，文本与 W4A16 prefill 完全一致；
  - 19 token 首 token logits：`cos ≈ 0.9965`，top-1 一致，top-5 重合 4/5；
  - 1024 token 随机 prompt 首 token logits：`cos ≈ 0.9955`，top-1/top-2 互换（差距很小），top-5 重合 4/5；
  - 差异来源：权重从 group256 INT4 重新量化为 per-row INT8 引入额外量化误差，以及动态 INT8 激活量化。
- profile（4096 prefill）：
  - INT8 cuBLAS GEMM 约 `1.385s`（约 54% 时间）
  - W8A8 scale kernel 约 `0.168s`（约 6.5%，读 INT32 写 FP16，已接近显存带宽）
  - 激活量化约 `0.109s`（约 4.2%）
  - 权重重打包约 `0.085s`（约 3.3%）
- 后续可继续：
  - 投机解码 / 多 token 验证：W4A8 GEMV 已支持 `n <= 16` 的模板展开并对同一权重行复用多 token，实际接入还需适配 DFlash2 草稿模型与验证流程；
  - TP2：目标 2×T10 16GB 需要分片 embedding/lm_head/线性层并接入 multicuda/TP；
  - 自定义 INT4 on-the-fly m8n8k16 kernel 可进一步消除 W8A8 的权重 int8 重打包与 INT32 输出读写，但实现复杂度高。

---

## 12. 第六轮实现：DFlash2 投机解码与多 token 验证

### 12.1 权重加载与草稿模型适配

- 支持 `FASTLLM_DFLASH_MODEL_PATH` 指向 `Muse-Glimmer-1.5-30B-INT4-assistant`（也支持 CLI `--speculative_algorithm dflash --draft ...`）。
- `MuseGlimmerModel::GetTensorMap` 将草稿 checkpoint 的布局映射到 `dflash.*`：
  - `fc.weight_packed/scale/offset` 与 `layers.N.{self_attn.{q,k,v,o},mlp.{gate,up,down}}` 的 packed fractional Q4 gs256 权重映射为 `INT4_GROUP`；
  - norm 映射为 FLOAT32，conv `base_kernel`/`kernel_projection` 与 selector hidden projection 映射为 FLOAT16；
  - selector 两个 codebook 保持 BFLOAT16 并在 CPU 上参与路径选择。
- 草稿前向按 DFlash2 结构实现：
  - 目标模型 `embed_tokens`（保持原生 INT4 lookup）加无权重 RMSNorm 作为 anchor/mask token embedding；
  - 目标模型在 `target_layer_ids=[1,13,25,37,49]` 的 **decoder layer 输出**（与 HF `output_hidden_states=list` 索引一致）被抽取并缓存；
  - `fc` 投影 + `hidden_norm`，随后按层生成 context 的 K/V（k_norm + RoPE）并维护滑动窗口缓存；
  - block 内执行 `attention_conv`/`mlp_conv` 分组动态卷积、qk RMSNorm + RoPE、GQA attention、SwiGLU；
  - 使用目标 `lm_head`（不应用 target 的 output multiplier/softcap）计算候选 top-k，再由 selector 的 predecessor/successor codebook 生成逐位置候选概率与草稿 token；
  - selector codebook 仅按 token 行读取，常驻 CPU，避免把约 206MB 的 codebook 移入显存。
- 新增 CUDA kernel（`src/devices/cuda/models/muse-glimmer-kernels.cu`）：
  - FP16 dynamic grouped conv（`FastllmCudaMuseDFlashConv`）；
  - 多行 logits argmax（`FastllmCudaMuseLogitsArgmaxRows`），用于贪心验证。

### 12.2 投机解码验证流程

- 以目标模型 `pastKeyValues` 首个 Data 对象地址作为会话 key（`OnResponseContextCreated/Removed` 时清理），每个会话维护：
  - `committedTokens`、草稿上下文 KV（5 层，滑动窗口保留 2047 token）、已验证待返回的 `pendingOutputs`。
- 解码循环：
  1. prefill / 普通 decode 时按层尾行捕获目标 hidden states（长 prompt 只保留最后 `sliding_window-1` 行），更新草稿上下文；
  2. 单 token decode 且配置支持时，生成 `blockSize-1` 个草稿 token；
  3. 将 `[anchor, draft...]` 一次送入目标模型验证（复用 `n<=16` W4A8 多 token GEMV 路径和已有 sliding prefill kernel），捕获 accepted prefix 的目标 hidden states；
  4. 贪心：逐行比较目标 argmax 与草稿；非贪心：调用 `FastllmCudaDFlashRejectionSampling` 做拒绝采样；
  5. 将目标 KV 回滚/提交到 accepted prefix，追加 accepted prefix 的 draft 上下文，待返回队列保存其余 accepted tokens + bonus token；后续 Forward 调用直接从队列弹出，不重复执行目标模型；
  6. 本地层在验证期间跳过 KV 压缩，提交后统一压缩，避免验证回滚丢失被压缩掉的 key。
- 支持 `FASTLLM_DFLASH_BLOCK_SIZE` 覆盖运行时草稿块大小；默认暴露 `min(checkpoint_block_size, 8)`（即 7 个 draft token，与官方 vLLM DFlash2 配置一致）。设置 `FASTLLM_MUSE_DFLASH_DEBUG=1` 可每 16 轮打印 proposed/accepted 统计。
- 草稿权重强制走 W4A16 gs256 路径（与 assistant 的 QAT W4A16 / 无激活量化配方一致）；草稿前向只计算 `dflashRuntimeBlockSize` 行，不再为未使用的 checkpoint 尾部槽位重复计算（block=8 时草稿耗时约减半）。
- 体验证结果（RTX 2080 Ti 22GB，固定重复 token 的简单 prompt，256 token warm run）：
  - 单卡基线 `~30.6 tok/s`，DFlash2 `block=8` `~58.6 tok/s`（约 `1.9x`）；TP2 基线 `~46.2 tok/s`，TP2 + DFlash2 `block=8` `~87.4 tok/s`；
  - 简单重复 prompt 上 block=8 接受率约 85%–92%（`95/112`、`207/224`，accepted/proposed）；
  - 真实自然语言 prompt（解释 tensor parallelism，256 token）上接受率只有约 23%–27%，TP2 + DFlash2 `block=8` 约 `35 tok/s`，反而低于 TP2 基线；此时 `block=4/3` 可到约 `50.5/54.8 tok/s`，建议低接受率场景用 `FASTLLM_DFLASH_BLOCK_SIZE=4` 或后续做自适应块大小/多 token W4A8 GEMM 优化；
  - 2100 token 长 prompt 下单卡 / TP2 输出首若干 token 一致；长自然语言贪心输出在近 tie token 上会因验证路径（W4A8 PART=n、sliding prefill/TP allreduce 数值顺序）与普通 decode 出现分叉，严格逐 token 对齐仍需统一验证与单 token 的数值路径。

---

## 13. 第六轮实现：TP2 张量并行

- 入口：设置 `FASTLLM_TP=cuda:0,1`（CLI `--tp 2` 会设置该环境变量），`MuseGlimmerModel` 自动在首次 Forward 时准备 TP2；设备数当前要求恰好 2 张 CUDA 卡。
- 权重分片（复用 `SplitMultiCudaWeight` 与 multicuda 通信）：
  - 列并行（按输出行切分）：`self_attn.q_proj`、`k_proj`、`v_proj`、`gate_proj`、`mlp.gate_proj`、`mlp.up_proj`；Muse INT4_GROUP gs256 的 row split 调度单元已改为按行对齐，支持 256 行 KV 权重切成 2×128 行；
  - 行并行（按输入列切分 + all-reduce）：`self_attn.o_proj`、`mlp.down_proj`，切分后按 `groupCnt=256` 对齐保留 scale/min；
  - `embed_tokens`/`lm_head` 与全部 norm 保持在 rank0/logits 路径（embed 只在 rank0 计算后 broadcast 到 rank1；lm_head 只在 rank0 计算），节省每卡显存；
  - 目标每层 KV cache 在 root `Data.multiDeviceDatas[device]` 中维护本地 KV head 分片（2 KV heads -> 1 KV head/rank），root 元数据同步全局 shape 供调度器使用。
- 执行流程：
  - 两个持久 worker 线程各自持有线程局部 Executor、本地权重 shard、本地 KV cache；
  - 每层本地算 head 分片 attention（GQA group=16，支持 sliding prefill kernel 与本地 KV 压缩），`o_proj`/`down_proj` 后通过 `FastllmNcclAllReduce` 归约并保持 hidden 在两张卡上复制；
  - 目标特征捕获、DFlash2 草稿和验证都在 rank0 的完整 hidden/logits 上执行，TP 验证回滚同时裁剪两张卡的本地 KV cache；验证后本地 KV 压缩通过持久 worker 并行执行。
- 验证结果（2×RTX 2080 Ti 22GB，64 token gibberish prompt，第二次 warm run）：
  - TP2 基线：`~46.6 tok/s`（相对单卡 `~30.8 tok/s` 约 `1.51x`），输出 token 与单卡完全一致；
  - TP2 + DFlash2 block=8：`~70.7 tok/s`（相对单卡基线约 `2.30x`），输出 token 与单卡完全一致；
  - 真实 prompt tokens 与 2100 token 长 prompt 的 baseline / TP2 / TP2+DFlash2 输出首若干 token 一致。
- 已知限制与后续：
  - 当前 TP2 每次 Forward 走 eager 路径，未接入 CUDA Graph；
  - 本地 KV 压缩仍为周期性 Split/CopyFrom/Expansion 拷贝，可选后续使用环形缓冲；
  - `global` 层 KV 仍为 FP16，未实现 QAT 的 INT4 group32 非对称 KV；
  - 视觉塔与多模态输入仍未接入；
  - 可选的自定义 INT4 on-the-fly m8n8k16 prefill kernel 尚未实现（当前 prefill 继续走 W8A8 INT8 IMMA）。

---

## 14. 第七轮优化：prefill 加速与草稿采纳率

### 14.1 Local 层 prefill 接入 FlashInfer sliding-window attention

- 新增 `DensePrefillHalf128Sliding`：使用 `DefaultAttention<false, true, false, false>` + `MaskMode::kCausal` + `window_left=window-1`，直接让 FlashInfer 在单次融合 kernel 内完成 `QK -> causal/swa mask -> softmax -> AV`，替代原先 cuBLAS QK/AV + 独立 softmax kernel。
- `FastllmCudaMuseSlidingAttentionPrefill` 在 F16、head_dim=128、单请求、Sliding 条件下优先走 FlashInfer；结果先用 NHD 临时缓冲写出再转回 HND；不满足条件或设置 `FASTLLM_MUSE_DISABLE_SLIDING_FLASHINFER=1` 时回退原 cuBLAS 路径。
- 1024 token 随机 prompt 对比：新旧路径 top-1 / top-5 完全一致，logits 余弦 `0.9967`（差异来自 FP16 attention 累加顺序）。
- 2×RTX 2080 Ti warm prefill 实测：
  - 单卡：4K `2.55s -> 2.33s`（约 `1602 -> 1755 tok/s`）；
  - TP2：4K `1.58~1.60s -> 1.40s`（约 `2560 -> 2918 tok/s`）；
  - TP2 1K `0.46~0.47s -> 0.41s`（约 `2496 tok/s`），2K `0.766s -> 0.734s`（约 `2789 tok/s`）。

### 14.2 W8A8 prefill 多线性共享激活量化

- 新增 `FastllmCudaInt4GroupG256W8A8MultiLinear`：对共享同一输入的 QKV+gate（4 权重）和 MLP gate/up（2 权重）一次把整个 `[n, m]` 输入量化为动态 per-token INT8，然后逐权重 repack/GEMM/scale；避免同一激活被重复量化及重复按 tile 量化。
- 单卡和 TP2 的 Muse prefill 路径均接入；不支持的形状/设备回退原有单线性路径。输出与单线性 W8A8 保持一致。

### 14.3 DFlash 草稿采纳率与验证效率

- 草稿 `dflash.*` 权重强制走 W4A16（与官方 assistant 配方一致），并将草稿块计算缩小到 `dflashRuntimeBlockSize` 行（不再计算 checkpoint 未使用尾部槽位）。
- 新增 selector 置信度截断：默认 `FASTLLM_DFLASH_CONF_THRESHOLD=0.7`（环境变量可覆盖，设 0 关闭）。贪心草稿在某个位置 selector softmax 置信度低于阈值时提前停止提议，并同步截断 `candidateIds/candidateProbs`；目标验证行数和验证耗时随提议数下降。
- 真实自然语言 prompt（解释 tensor parallelism，256 token，TP2）：
  - block=8 默认阈值 0.7：约 `51.5 tok/s`（此前无截断约 `35.1 tok/s`，TP2 基线约 `46.2 tok/s`）；
  - 80 轮累计 accepted/proposed `160/223 = 71.7%`（此前约 `27%`）；
  - 简单重复 prompt：`89.0 tok/s`，32 轮 accepted/proposed `202/203`，高置信度流基本不受截断影响。
- 仍存在：TP2+DFlash 时 GPU1 在草稿/`lm_head`/selector 阶段约 44% 利用率，后续可将草稿/lm_head 分片或并行到 rank1。（第八轮已处理，见第 15 节）

---

## 15. 第八轮优化：TP2 草稿/lm_head 分片与 DFlash 验证修复

### 15.1 TP2 `lm_head` 行分片与 logits AllGather

- `PrepareMuseTp` 将 `lm_head.weight` 按输出行切分到两张卡（202048 行 → 每卡 101024 行），不再集中在 rank0；`PrepareDFlash` 的草稿 `lm_head` 复用同一分片。
- 新增 `MuseGlimmerModel::ComputeTpLmHeadLogits`：
  - 两卡 worker 各自对本地 hidden 做 final RMSNorm 和本地 `lm_head` 分片投影，输出 F32；
  - 用 `FastllmNcclAllGather` 收集两卡词表分片，rank0 上 `Permute + Reshape` 还原 `[rows, vocab]`；
  - 同时覆盖普通单 token decode、prefill 的 last-token logits，以及 DFlash 验证的 all-rows logits。
- 草稿 `slotHidden` 的 `lm_head` 也在两卡上分片计算后 AllGather 到 rank0，再进入 selector。
- 效果：单卡/草稿的 `lm_head` 带宽压力分摊到两卡，释放 rank0 约 350MB 显存。

### 15.2 TP2 DFlash 草稿模型张量并行

- `PrepareDFlash` 在 TP2 下：
  - 草稿每层 `q/k/v/gate/up_proj` 行切分，`o_proj/down_proj` 列切分；`o_proj` 与 `down_proj` 后做 NCCL all-reduce；
  - norm、动态卷积 `kernel_projection/base_kernel`、rope 逆频率复刻到两卡；
  - `fc` 与 selector `hidden_projection` 保留在 rank0，selector codebook 仍常驻 CPU。
- `AppendDFlashContext` 在 TP2 下把 rank0 计算出的 context hidden 广播到 rank1，两卡各自按本地 KV head（8→每卡4）拼装草稿 K/V 缓存；`CompactDFlashContext` 同步压缩 rank0/rank1 缓存。
- `DraftDFlash` 在 TP2 下两卡并行跑 5 层草稿、分片 KV attention、SwiGLU 与动态卷积；两个 worker 线程各持有线程局部 Executor，并在启动广播/首次 Append 前显式同步主线程与 worker 流，避免读到尚未完成的 context。
- 草稿权重仍保持 W4A16（与 assistant 官方配方一致），TP 分片不改变每个输出元素的权重反量化语义。

### 15.3 DFlash selector TopK 加速

- 草稿 selector 的候选 TopK 从旧的 64 线程 `FastllmLayerNormKernelTopK` 改为复用采样路径的 `FastllmCudaLogitsTopK`（256 线程、64 容量候选，按 `slots` 批量执行），并缓存每设备的 workspace。
- 保留环境变量 `FASTLLM_MUSE_DFLASH_OLD_TOPK=1` 可回退旧 TopK 做 A/B 对比。
- 旧路径每轮草稿 TopK 在 profile 中约 `3.1ms`（35 轮累计约 `108ms`）；新路径复用批量 radix TopK，显著减少该热点耗时，候选排序与 tie 规则保持“分数降序、token 升序”。

### 15.4 正确性与健壮性修复

- **单卡 DFlash 验证跳过 sliding prefill 快速路径**：`verificationMode` 下单卡 local 层不满足 FlashInfer sliding prefill 的验证多行语义，会错误接受草稿并丢 token（例如重复 `220,29,26` 变成 `220,29,26,29`）。单卡验证现在走 dense mask + 原 `Attention`，普通 prefill 仍走 FlashInfer sliding prefill。
- **DFlash 非有限值回退**：长自然语言生成中一旦草稿 hidden/logits 出现 NaN/Inf，草稿 selector 不再触发 `DFlash selector probability is invalid` 断言崩溃，而是返回失败并关闭本会话草稿、回退普通目标解码，输出仍然完整。
- **TP2 验证**：仍保留已验证正确的 TP2 sliding prefill 验证路径；修复后 easy 重复 prompt 首 8 token 与单卡/基线完全一致。

### 15.5 性能结果（2×RTX 2080 Ti 22GB，DFlash block=8）

- easy 重复 prompt（`[200000,9707,11,264,1899,13]`，255 token，warm run）：
  - TP2 DFlash：`89.03 -> 108.29 tok/s`（相对第 14 节配置约 `+22%`；相对第 13 节 70.7 tok/s 约 `+53%`）；
  - 单卡 DFlash：约 `61.2 tok/s`。
- 真实自然语言 prompt（解释 tensor parallelism，256 token，TP2）：
  - `51.47 -> 58.33 tok/s`（约 `+13%`）；
  - GPU1 平均利用率从约 `44.1%` 提升到约 `75.4%`，GPU0 约 `72.1%`；
  - 测试中草稿在约 160+ token 后出现一次非有限值并按 15.4 回退到普通解码；回退前加速有效，输出正常。
- 普通模型加载 + 生成验证：`dtype=int4g256`（`--auto` 网页启动器实际传入的 dtype）可正常加载并输出 `[220,29,26,...]`。

### 15.6 网页启动器 / `--auto` 支持

- `tools/fastllm_pytools/weight_formats.py`：
  - 为 `quant_method=fractional_q4` 增加 inventory normalizer，把 `.weight_packed + .weight_scale + .weight_offset` 合并成保留 packed 字节的 `INT4_GROUP` 逻辑张量；
  - Muse 目标自动过滤未加载的 `model.vision*` 权重。
- `tools/fastllm_pytools/hybrid_auto.py`：
  - `geometry` 支持 `muse_glimmer/muse_glimmer_text`：52 层 3:1 local/global，local 层按 `sliding_window-1+128` 估算固定 KV state，global 层按全上下文 KV；TP 按 2 个 KV head 分片；
  - 支持 Muse 外部 DFlash2 草稿权重预算；TP 下草稿权重与额外缓冲按 rank 分摊；
  - `prepare` 对 Muse 的 `dtype=int4g256` 规划时按 FP16 激活误差处理，权重保持 packed 字节。
- `tools/fastllm_pytools/auto_config.py`：
  - 新增 `_resolve_dense_muse`：两卡可用时优先选择 TP2，单卡退化为单卡；默认 `max_batch=1`、`max_context_length=131072`、`chunked_prefill_size=4096`、`kv_cache_dtype=float16`；容量不足时按 128 对齐回退搜索更小上下文；
  - 支持显式 `--speculative_algorithm dflash + --speculative_draft_model_path ...` 并计入草稿预算。
- 在 2×2080 Ti 上调用 `launcher.recommend_launch_config` 与 `auto_config.resolve` 验证：网页推荐配置给出 `strategy=tensor_parallel`（`tp=0,1`，`quantization=INT4 group 256`），`--auto` 计划为：
  - `device=cuda:0,1, tp=cuda:0,1, max_context_length=131072, tokens=131072, max_batch=1, chunked_prefill_size=4096, atype=float16`；
  - 预估每卡显存约 `14.3GB~16.3GB`（含/不含 DFlash 草稿），预算约 `20.2GB`。
- 注意：如果使用已安装的 `ftllm` 命令而不是仓库源码，需要重新安装/打包对应的 `ftllm` Python 包或把 `tools/` 放到 `PYTHONPATH`，网页启动器才会加载上述支持。
