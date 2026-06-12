# cache clip

RAG 场景下 KV cache reuse 与计算压缩的研究工作区。

这个仓库的核心目标是：先验证小模型能否预测大模型在 KV cache reuse 场景下的敏感区域，再把这个 proxy 思路接入 CacheBlend，用更低成本的选择策略指导大模型局部重算。

当前主线围绕 `Qwen2.5-0.5B` 和 `Qwen2.5-7B` 展开。实验部分验证二者在 chunk 独立编码场景下的敏感性相关性；系统部分在 CacheBlend 的 vLLM fork 上接入 Qwen2/Qwen2.5，让后续可以把 proxy sensitivity score 替换为 CacheBlend 的 `imp_indices` 来源。

## 当前进展

- 已完成 `Qwen2.5-0.5B` 与 `Qwen2.5-7B` 的 KV 敏感性 sweep 实验，覆盖 `num_samples`、`chunk_size`、`max_length`。
- 实验结论支持 proxy 假设：小模型和大模型的敏感性排序相关稳定，适合先做 chunk-level 高敏感区域筛选。
- 已将 CacheBlend 源码纳入本仓库的 `cache_blend/` 目录，方便直接改造和复现实验。
- 已在 `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py` 中完成 Qwen2 CacheBlend 接入。
- 已完成 cacheclip MVP smoke test：小模型离线生成 `proxy_indices`，大模型在 `check_layer` 做 KV merge，非 `check_layer` 直接复用各层 `old_kv`，debug 日志验证 full query 未被裁剪。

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

`cache_blend/` 是纳入本仓库管理的 CacheBlend 改造代码。我们不是从零重写 serving 系统，而是在 CacheBlend 已有的 vLLM fork 上做增量改造，复用其 chunk prefill、`old_kvs` 和 xFormers attention backend，并新增 cacheclip 的 proxy/reuse 运行语义。

`kv.py`、`transformer.py`、`transformers_rope.py` 是原理级演示脚本，用于理解 KV cache、Transformer 和 RoPE。

`todo_list.md` 记录当前工程推进计划，包括 Qwen2 接入、Qwen2 入口脚本、proxy score 接入和后续对比实验。

## 研究问题

普通 KV cache reuse 的困难在于：如果把长上下文切成多个 chunk 独立编码，再把每个 chunk 的 KV 拼起来使用，模型行为会和完整 prompt prefill 存在偏差。不是所有 token 都同样重要，因此可以只对高敏感 token 或 chunk 进行重算。

本项目分两步验证这个思路：

1. 敏感性 proxy 验证：判断 `Qwen2.5-0.5B` 是否能预测 `Qwen2.5-7B` 哪些 token/chunk 对独立编码更敏感。
2. CacheBlend 系统接入：把小模型 proxy 预测得到的高变化 token 接入 CacheBlend 的 KV reuse 路径，让大模型在 `check_layer` 重算关键位置，其余位置复用自己的 `old_kvs`。

当前实验支持第一步：小模型与大模型的敏感性排序相关较稳定，适合替代大模型完成 token 识别。系统侧已完成 MVP：小模型离线用 `value_new - value_old` 生成 `proxy_indices`，大模型读取这些下标执行 reuse。

## CacheBlend 与 CacheClip 流程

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

当前 cacheclip MVP 不完全沿用 CacheBlend 的后续层 partial recompute，而是先验证“小模型替代大模型完成 token 识别”这条链路：

```text
小模型 Qwen2.5-0.5B
  -> collect=True 构造 small_old_kvs
  -> full prompt 在 check_layer 计算 value_new - value_old
  -> top-k diff 最大 token + query/suffix token
  -> 保存 proxy_indices/proxy_scores

大模型 Qwen2.5-7B
  -> collect=True 构造 large_old_kvs
  -> check_layer 读取 proxy_indices
  -> proxy_indices 位置使用新 KV，其余 token 使用 old_kv
  -> 非 check_layer 直接使用该层 old_kv 作为 attention K/V
```

## 我们在 CacheBlend 上改了什么

CacheBlend 原本主要适配了 LLaMA/Mistral 路径，Qwen2/Qwen2.5 虽然可以被 vLLM 正常加载，但没有接入 CacheBlend 的运行时状态和 KV fusion 参数传递。

本仓库已经在 `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py` 中完成 Qwen2/cacheclip 接入，改造点包括：

- 在 `Qwen2Attention` 中加入 `kv_scale` 和 `hack_kv`。
- 在 `Qwen2Attention.forward` 中接收并向下传递 `status`、`cache_fuse_metadata`、`old_kv`。
- `collect=True` 时保存每层 `[k, v]` 到 `self_attn.hack_kv`。
- `status in [1, 2, 3]` 时对 `old_kv[0]` 按原始位置做 RoPE 对齐。
- 在 `Qwen2DecoderLayer.forward` 中继续传递 cacheclip 状态，并保持 `residual` 不裁剪。
- 在 `Qwen2Model` 中加入 `cache_fuse_metadata` 和 `old_kvs`。
- 在 `Qwen2Model.forward` 中设置 cacheclip 状态机：check layer 进入 `status=1`，非 check layer 进入 `status=3`，`positions` 不裁剪。

当前 Qwen2/Qwen2.5 已接入 cacheclip MVP，关键新增点包括：

- `cacheclip_mode="proxy"`: 小模型在 `check_layer` 用 `value_new - value_old` top-k 生成 `proxy_indices`。
- `cacheclip_mode="reuse"`: 大模型在 `check_layer` 读取离线 `proxy_indices` 做 KV merge。
- `status=3`: 大模型非 `check_layer` 不做 diff/top-k，直接使用该层 `old_kv`。
- `CACHECLIP_DEBUG=1`: 打印 proxy selector、reuse selector、KV merge 和 non-check old-kv reuse 的中间日志，方便验证 smoke。

## 后续改造方向

下一阶段目标是评估并优化 cacheclip MVP：

```text
离线 proxy + 大模型 reuse
  -> 小规模质量/TTFT 对比实验
  -> 与原始 CacheBlend selector 对照
  -> selective Q/K/V projection 或 token gather
  -> 在线 small_worker / large_worker 并行结构
```

计划中的关键文件：

- `cache_blend/example/cacheclip_generate_proxy_qwen.py`: 小模型离线 proxy 生成入口。
- `cache_blend/example/cacheclip_run_reuse_qwen.py`: 大模型 reuse 入口。
- `cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py`: Qwen2 cacheclip 状态机和 `old_kvs` 传递。
- `cache_blend/vllm_blend/vllm/attention/backends/xformers.py`: proxy selector、check-layer KV merge、非 check-layer old-kv direct reuse。

## 环境准备

敏感性实验环境：

```bash
cd model
pip install -r requirements.txt
```

CacheBlend/vLLM 改造环境使用服务器上的 conda 环境：

```bash
conda activate /data3/lsy/conda_envs/kv_cache
cd cache_blend/vllm_blend
python -m pip install -e . --no-deps --no-build-isolation
cd ..
```

当前验证通过的环境信息：

```text
Python 3.10.20
torch 2.5.1+cu121
xformers 0.0.28.post3
transformers 4.41.2
tokenizers 0.19.1
pydantic 2.13.4
vLLM fork: cache_blend/vllm_blend, editable install
```

若环境中缺少 `xformers`，可安装匹配当前 Torch 的 wheel：

```bash
/data3/lsy/conda_envs/kv_cache/bin/python -m pip install \
  xformers==0.0.28.post3 --no-deps --only-binary=:all:
```

注意：重装或切换 Torch 后，需要重新编译 `cache_blend/vllm_blend`，否则 `vllm._C` 可能出现 ABI 符号错误。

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

## CacheClip MVP smoke test 标准

在 `cache_blend/` 目录下运行最小 smoke：

```bash
export CUDA_VISIBLE_DEVICES=2
export CACHECLIP_DEBUG=1

/data3/lsy/conda_envs/kv_cache/bin/python \
  example/cacheclip_generate_proxy_qwen.py \
  --input-dir inputs \
  --sample-start 1 \
  --sample-end 1 \
  --output-dir cacheclip_outputs/smoke_proxy \
  --max-model-len 4096

/data3/lsy/conda_envs/kv_cache/bin/python \
  example/cacheclip_run_reuse_qwen.py \
  --input-dir inputs \
  --sample-start 1 \
  --sample-end 1 \
  --proxy-path cacheclip_outputs/smoke_proxy/proxy_records.pt \
  --output-dir cacheclip_outputs/smoke_reuse \
  --max-model-len 4096 \
  --max-tokens 1
```

通过标准：

- 小模型日志出现 `cacheclip proxy selector`，例如 `prefix_len=3535 topk_num=636`。
- 大模型日志出现 `cacheclip reuse selector`，并且 `recompute_tokens` 与 proxy 产物一致。
- check layer 日志出现 `cacheclip check_layer kv_merge`，且 `query_tokens == full_tokens`，说明 query 未被裁剪。
- 非 check layer 日志出现 `cacheclip non_check_layer old_kv_direct`，说明直接复用该层 `old_kv`。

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
