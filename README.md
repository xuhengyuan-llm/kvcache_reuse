# cache clip

RAG 场景下 KV cache reuse 与计算压缩的研究工作区。

这个仓库的核心目标是：先验证小模型能否预测大模型在 KV cache reuse 场景下的敏感区域，再把这个 proxy 思路接入 CacheBlend，用更低成本的选择策略指导大模型局部重算。

当前主线围绕 `Qwen2.5-0.5B` 和 `Qwen2.5-7B` 展开。实验部分验证二者在 chunk 独立编码场景下的敏感性相关性；系统部分在 CacheBlend 的 vLLM fork 上接入 Qwen2/Qwen2.5，让后续可以把 proxy sensitivity score 替换为 CacheBlend 的 `imp_indices` 来源。

## 当前进展

- 已完成 `Qwen2.5-0.5B` 与 `Qwen2.5-7B` 的 KV 敏感性 sweep 实验，覆盖 `num_samples`、`chunk_size`、`max_length`。
- 实验结论支持 proxy 假设：小模型和大模型的敏感性排序相关稳定，适合先做 chunk-level 高敏感区域筛选。
- 已将 CacheBlend 源码纳入本仓库的 `cache_blend/` 目录，方便直接改造和复现实验。
- 已在 `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py` 中完成 Qwen2 CacheBlend 接入。
- 已完成 Qwen2.5-0.5B smoke test：普通 `llm.generate()`、`collect=True` 收集 `hack_kv`、`check=True` 进入 `status=1/2` 均通过。

## 仓库结构

```text
.
├── README.md
├── EXPERIMENTS.md
├── todo_list.md
├── kv.py
├── transformer.py
├── transformers_rope.py
├── model/
│   ├── compare_kv_sensitivity.py
│   ├── kv_cache_experiment.py
│   ├── kv_cache_simple_example.py
│   ├── AWQ.py
│   ├── GPTQ_quantize.py
│   ├── pull_dataset.py
│   ├── pull_LLM.py
│   ├── requirements.txt
│   └── experiments/
└── cache_blend/
    ├── README.md
    ├── example/
    ├── inputs/
    ├── requirements.txt
    └── vllm_blend/
        └── vllm/
            ├── attention/
            ├── model_executor/models/
            └── worker/
```

## 目录说明

`model/` 是敏感性实验代码，回答“小模型能否预测大模型 KV 敏感区域”。核心脚本是 `model/compare_kv_sensitivity.py`，当前主要使用 `v3` 独立 chunk 编码方法，对比 `Qwen2.5-0.5B` 与 `Qwen2.5-7B` 的 Pearson、Spearman、Kendall 和 Top-K overlap。

`model/experiments/` 存放本地实验输出，默认不纳入版本管理。当前已完成的一批结果位于 `model/experiments/2026-06-09_sensitivity_sweep/`，其中 `result/summary_metrics.csv` 和相关图表记录了样本规模、chunk size、max length 的 sweep 结果。

`cache_blend/` 是纳入本仓库管理的 CacheBlend 改造代码。我们不是从零重写 serving 系统，而是在 CacheBlend 已有的 vLLM fork 上做增量改造，复用其 chunk prefill、`old_kvs`、`status=1/2` 和 xFormers attention fusion 逻辑。

`kv.py`、`transformer.py`、`transformers_rope.py` 是原理级演示脚本，用于理解 KV cache、Transformer 和 RoPE。

`todo_list.md` 记录当前工程推进计划，包括 Qwen2 接入、Qwen2 入口脚本、proxy score 接入和后续对比实验。

## 研究问题

普通 KV cache reuse 的困难在于：如果把长上下文切成多个 chunk 独立编码，再把每个 chunk 的 KV 拼起来使用，模型行为会和完整 prompt prefill 存在偏差。不是所有 token 都同样重要，因此可以只对高敏感 token 或 chunk 进行重算。

本项目分两步验证这个思路：

1. 敏感性 proxy 验证：判断 `Qwen2.5-0.5B` 是否能预测 `Qwen2.5-7B` 哪些 token/chunk 对独立编码更敏感。
2. CacheBlend 系统接入：把 proxy 预测得到的高敏感区域接入 CacheBlend 的 `imp_indices` 选择逻辑，让大模型只重算关键位置，其余位置复用 `old_kvs`。

当前实验支持第一步：小模型与大模型的敏感性排序相关较稳定，尤其适合做 chunk-level 候选区域筛选。下一步是把这个 proxy selector 接入 CacheBlend，与原始 `value_new - value_old` 策略对比端到端 TTFT 和输出质量。

## CacheBlend 改造流程

CacheBlend 原始流程可以概括为：

```text
chunk prompts
  -> 逐 chunk prefill
  -> collect=True 收集每层 self_attn.hack_kv
  -> 拼接得到 old_kvs
  -> full prompt prefill with check=True
  -> check layer 计算 imp_indices
  -> 后续层 status=2 只重算 imp_indices，其余 token 复用 old_kvs
```

其中关键状态含义如下：

- `cache_fuse_metadata["collect"]`: 控制是否收集当前 prefill 产生的 KV，用来构造 `old_kvs`。
- `cache_fuse_metadata["check"]`: 控制完整 prompt prefill 是否启用 CacheBlend fusion。
- `old_kvs`: 逐 chunk 独立 prefill 后拼接出的历史 KV，是后续 reuse 的来源。
- `status=0`: 普通 full prefill。
- `status=1`: check layer，在这一层选择 `imp_indices`。
- `status=2`: check layer 之后的层，只对 `imp_indices` 做新 KV 计算，其余位置复用 `old_kvs`。
- `imp_indices`: 被认为需要重算的重要 token 下标。

## 我们在 CacheBlend 上改了什么

CacheBlend 原本主要适配了 LLaMA/Mistral 路径，Qwen2/Qwen2.5 虽然可以被 vLLM 正常加载，但没有接入 CacheBlend 的运行时状态和 KV fusion 参数传递。

本仓库已经在 `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py` 中完成 Qwen2 接入，改造点包括：

- 在 `Qwen2Attention` 中加入 `kv_scale` 和 `hack_kv`。
- 在 `Qwen2Attention.forward` 中接收并向下传递 `status`、`cache_fuse_metadata`、`old_kv`。
- `collect=True` 时保存每层 `[k, v]` 到 `self_attn.hack_kv`。
- `status in [1, 2]` 时对 `old_kv[0]` 按原始位置做 RoPE 对齐。
- 在 `Qwen2DecoderLayer.forward` 中继续传递 CacheBlend 状态，并在 check layer 后裁剪 `residual`。
- 在 `Qwen2Model` 中加入 `cache_fuse_metadata` 和 `old_kvs`。
- 在 `Qwen2Model.forward` 中复用 LLaMA 路径的状态机：prefill/decode 初始化、check layer 进入 `status=1`、后续层进入 `status=2`、check layer 后裁剪 `positions`。

这一步只让 Qwen2/Qwen2.5 对齐 CacheBlend 原始能力，还没有替换 `imp_indices` 的选择策略。当前 `imp_indices` 仍由 `attention/backends/xformers.py` 中的原始逻辑产生，也就是基于 check layer 的 `value_new - value_old` 差异选择 top-k。

## 后续改造方向

下一阶段目标是把我们已有的小模型敏感性结果接进 CacheBlend：

```text
Qwen2.5-0.5B sensitivity score
  -> chunk-level proxy score
  -> 展开为 token-level proxy_indices
  -> 写入 cache_fuse_metadata
  -> xformers.py 使用 proxy_indices 生成 imp_indices
  -> status=2 继续复用 CacheBlend 原本的 KV fusion
```

计划中的关键文件：

- `cache_blend/example/blend.py`: 改成 Qwen2/Qwen2.5 入口，负责构造 chunks、收集 `old_kvs`、设置 `check=True`。
- `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py`: 已完成 Qwen2 CacheBlend 状态机接入。
- `cache_blend/vllm_blend/vllm/attention/backends/xformers.py`: 后续替换或扩展 `imp_indices` 选择逻辑，支持 proxy selector。

## 环境准备

敏感性实验环境：

```bash
cd model
pip install -r requirements.txt
```

CacheBlend/vLLM 改造环境需要编译本地 fork：

```bash
cd cache_blend/vllm_blend
pip install -e .
cd ..
pip install -r requirements.txt
```

CacheBlend README 建议 `Python >= 3.9` 和 `CUDA >= 12.1`。在公共服务器上建议使用隔离环境，避免影响其他项目。

## 运行敏感性实验

下载模型和数据：

```bash
cd model
python pull_LLM.py
python pull_dataset.py
```

单样本分析：

```bash
cd model
python compare_kv_sensitivity.py \
  --mode single \
  --method v3 \
  --chunk_size 32 \
  --max_length 512
```

多样本汇总：

```bash
cd model
python compare_kv_sensitivity.py \
  --mode multi \
  --method v3 \
  --chunk_size 32 \
  --max_length 512 \
  --num_samples 50
```

常用参数：

- `--mode single|multi`
- `--method v2|v3`
- `--chunk_size`
- `--max_length`
- `--num_samples`
- `--skip_7b`
- `--shallow_layers`

## Qwen2 CacheBlend smoke test 标准

Qwen2 接入完成后，最小 smoke 需要满足：

- Qwen2/Qwen2.5 能跑普通 `llm.generate()`，不启用 CacheBlend 时输出正常。
- `collect=True` 时每层能拿到 `self_attn.hack_kv`。
- `check=True` 时能进入 `status=1/2` 分支，不报 shape/device 错。

当前 `Qwen2.5-0.5B` smoke 已通过，验证了 Qwen2 模型路径已经可以复用 CacheBlend 的 `old_kvs -> status=1/2 -> xformers fusion` 链路。

## 不纳入版本管理的内容

以下内容默认不提交：

- 下载得到的模型权重
- 数据集缓存
- 实验结果与日志
- 本地量化产物
- 本地保存的 KV cache
- Python 虚拟环境
- vLLM 编译产物和 `__pycache__`

`cache_blend/` 源码已经纳入本仓库，但本地编译出的 `.so`、build cache 和临时 smoke 环境不应提交。
