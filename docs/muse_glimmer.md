# Muse-Glimmer 1.5 30B INT4（文本支持）

当前分支 `feature/muse-glimmer-1.5-30b-int4` 已接入 Muse-Glimmer 1.5 30B INT4 的文本模型推理，支持官方的 packed fractional Q4 权重布局，无需加载时展开成 BF16。

## 已支持

- 配置解析：`muse_glimmer` / `muse_glimmer_text`，读取嵌套 `text_config`
- 权重加载：
  - `.weight_packed`（U8，低 nibble 偶数列）
  - `.weight_scale`（F16，group_size 256）
  - `.weight_offset`（F16，fractional zero point）
  - 映射到 FastLLM `INT4_GROUP`（groupCnt=256），保留 scale/offset 元数据
  - `embed_tokens` 保持原生 INT4 packed 并在 CPU/CUDA 上按 token 行反量化查表；norm 保持 F32
- 模型结构：
  - 52 层 Dense，`[Local, Local, Local, Global]` 混合注意力
  - 39 层 sliding window（2048）+ 13 层 full attention（NoPE）
  - 仅 local 层应用 RoPE（theta=500000）
  - GQA 32Q / 2KV，gated attention（`sigmoid(gate_proj)` 乘注意力输出）
  - centered RMSNorm（加载时将 `1 + weight` 折叠进权重）
  - embedding 后无权重 RMSNorm、q/k 无权重 RMSNorm + `qk_scale_factor`
  - `output_multiplier` + `logits` tanh softcap（20）
- KV 缓存：
  - local 层采用有界缓存（保留 `sliding_window - 1` 个历史 token，按 `retained + unitLen` 间隔压缩）
  - full 层保留完整上下文
- 滑块窗口 mask：支持单请求与 batch/left-padding 的 local 层滑动窗口 mask
- 对话输出解析：
  - 识别 Muse 的 `to=self` / `to=user` 等 recipient 通道，将 `assistant to=self<|message|>...<|eom|>` 解析为 `reasoning_content`，将 `to=user` 输出为 `content`
  - 流式输出按任意分块边界剥离 `<|start|>`、`<|message|>`、`<|eom|>`、`<|eot|>` 等控制 token，不再把思考内容或控制标记混入正文
  - `/v1/models` 声明 `reasoning_effort` 档位 `low` / `medium` / `high` / `xhigh`（默认 `xhigh`），并支持 `reasoning_effort` 与 `chat_template_kwargs.reasoning_effort`
  - 支持 Muse 的 `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` 工具调用协议，流式和非流式都会解析为 OpenAI `tool_calls`；`commentary` 保留为正文，多轮工具调用历史会按模板要求把参数反序列化为对象后再渲染
- Prefill 优化：
  - local 层 sliding-window prefill 优先使用 FlashInfer fused attention（`FASTLLM_MUSE_DISABLE_SLIDING_FLASHINFER=1` 可回退）
  - 单卡 DFlash 验证多行输入走 dense mask 路径，避免 sliding prefill 快速路径的验证错误；普通长 prefill 与 TP2 验证仍保留快速路径
  - W8A8 prefill 对 QKV+gate 与 MLP gate/up 共享激活量化
- DFlash2 投机解码：
  - `FASTLLM_DFLASH_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant`（或 `--speculative_algorithm dflash --draft ...`）
  - 适配 DFlash2DraftModel 的 `fc`、动态 grouped conv、gated attention、selector codebook 与 target layer hidden 抽取
  - 支持贪心多 token 验证与非贪心拒绝采样，目标 KV 回滚/提交与草稿上下文同步
  - 默认运行时 block=8（7 draft tokens），可用 `FASTLLM_DFLASH_BLOCK_SIZE` 覆盖到 checkpoint block=16
  - selector 置信度默认截断阈值 0.7（`FASTLLM_DFLASH_CONF_THRESHOLD` 可调，0 关闭）
  - selector TopK 使用 GPU 批量 TopK 快速路径（`FASTLLM_MUSE_DFLASH_OLD_TOPK=1` 可回退）
  - 草稿产生非有限 logits/hidden 时自动关闭本会话草稿并回退普通解码，不再因 selector softmax NaN 崩溃
- TP2 张量并行：
  - `FASTLLM_TP=cuda:0,1`（CLI `--tp 2`）
  - QKV/gate/up 列并行，o/down 行并行 + NCCL all-reduce；本地 KV head 分片与本地滑动窗口压缩
  - 目标 `lm_head` 按词表行分片到两张卡，AllGather 后在 rank0 还原完整 logits
  - DFlash2 草稿在 TP2 下同样按 q/k/v/gate/up 行分片、o/down 列分片 + all-reduce；本地草稿 KV head 分片，selector 仍在 rank0/CPU
  - 支持与 DFlash2 组合；`embed_tokens` 仅在 rank0 计算，`lm_head` 在两卡分片计算

## 验证

- 使用小型随机 Muse 模型（含 3:1 local/global 层、sliding_window=4）与 HuggingFace `transformers` `MuseGlimmer` 对齐：
  - CPU 与 CUDA 路径均与参考 logits 余弦相似度 > 0.999
  - 预填充和逐步 decode（含超过滑窗长度、KV 压缩之后）token 与参考一致
- 真实模型 `Muse-Glimmer-1.5-30B-INT4` 在 2×RTX 2080 Ti 22GB 上可加载并生成：
  - 单卡基线约 31 tok/s（F16 激活、packed INT4 权重、W4A8 + 多线性融合后）
  - DFlash2（block=8）：单卡约 61 tok/s（easy 重复 prompt），TP2 easy 重复 prompt 约 108 tok/s，TP2 自然语言 prompt 约 58 tok/s
  - 2100 token 长提示词 prefill 正常工作
  - TP2+DFlash 下两卡 GPU 利用率基本均衡（约 72%/75%）

## 使用示例

```python
from ftllm import llm
llm.set_device_map("cuda:0")
model = llm.model(
    "/home/wd/models/Muse-Glimmer-1.5-30B-INT4",
    dtype="auto",
)
print(model.response("What is 23 + 19? Answer with just the number."))
```

### `--auto` 与网页启动器

- 支持 `ftllm server /path/to/Muse-Glimmer-1.5-30B-INT4 --auto`：
  - 两张 CUDA 卡可用时自动选择 TP2（`device=cuda:0,1, tp=cuda:0,1`），单卡时自动退回单卡；
  - 自动选择 FP16 激活、`kv_cache_dtype=float16`、`max_batch=1`、`max_context_length=131072`、`chunked_prefill_size=4096`；
  - 显式 `--max_context_length` / `--tokens` 过大时会按容量报错或（未显式时）向更小上下文回退搜索；
  - 内置规划已识别 packed `fractional_q4`（INT4 gs256）权重并忽略当前未加载的视觉塔权重。
- `ftllm` / `ftllm launch` 的网页启动器可直接选择本地模型目录并用“自动配置”：
  - 检测到 `MuseGlimmerForConditionalGeneration` 时推荐 `INT4 group 256`、两张卡时自动 TP2；
  - 如需 DFlash2，在模型参数中勾选“外挂草稿文件 / 目录”，选择 `Muse-Glimmer-1.5-30B-INT4-assistant`，自动配置会把草稿权重、捕获特征与采样缓冲计入显存预算；显式草稿参数会保留在最终命令中。
- 通过外部草稿命令行启动 TP2 + DFlash2 示例：

```sh
FASTLLM_TP=cuda:0,1 ftllm server /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --auto --speculative_algorithm dflash \
  --speculative_draft_model_path /path/to/Muse-Glimmer-1.5-30B-INT4-assistant
```

> 说明：如果使用的是已安装的旧版 `ftllm` 包，需要重新安装/打包更新后的 `ftllm` Python 包，网页启动器才会包含 Muse-Glimmer 的自动规划支持。

## 后续优化方向

- 视觉编码器与多模态输入
- Global 层 QAT INT4 group32 非对称 KV cache
- TP2 CUDA Graph、local KV ring buffer 与更彻底的融合算子
- 可选的自定义 INT4 on-the-fly m8n8k16 prefill kernel
