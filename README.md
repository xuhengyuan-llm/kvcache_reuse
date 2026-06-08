# kvcache_reuse

RAG 场景下 KV cache reuse 与计算压缩的研究工作区。

这个仓库当前聚焦一条主实验线：比较同族不同参数量模型在 **chunk 独立编码后再拼接使用 KV cache** 场景下的敏感性是否相似。现有核心对比对象是 `Qwen2.5-0.5B` 和 `Qwen2.5-7B`，目标是验证小模型能否作为大模型 KV 敏感性的近似代理。

## 当前状态

- 主实验脚本是 `model/compare_kv_sensitivity.py`
- 当前主方法是 `v3` 独立编码法
- 已完成一批 `LongBench-v2` 小规模验证
- 目前的观察是：`0.5B` 与 `7B` 在敏感性趋势上高度相关，但 top-k 高敏感位置的重合度还不够稳定，暂时更适合作为研究性 proxy，而不是直接替代

## 仓库结构

```text
.
├── README.md
├── .gitignore
├── kv.py
├── transformer.py
├── transformers_rope.py
└── model/
    ├── compare_kv_sensitivity.py
    ├── kv_cache_experiment.py
    ├── kv_cache_simple_example.py
    ├── AWQ.py
    ├── GPTQ_quantize.py
    ├── pull_dataset.py
    ├── pull_LLM.py
    └── requirements.txt
```

### 目录说明

- `model/compare_kv_sensitivity.py`
  主实验入口。比较 `0.5B` 和 `7B` 在 KV cache 独立编码拼接场景中的敏感性分布。
- `model/kv_cache_experiment.py`
  较早的原型实验。对 prefill 后的 KV cache 做切块、打乱、合并，并比较生成结果差异。
- `model/kv_cache_simple_example.py`
  更短的最小示例，方便快速理解 KV cache 切块与复用。
- `model/AWQ.py`、`model/GPTQ_quantize.py`
  量化方向的实验脚本。
- `kv.py`、`transformer.py`、`transformers_rope.py`
  KV cache、Transformer、RoPE 的原理级演示脚本。

## 当前实验在回答什么问题

核心问题不是“两个模型整体是否相似”，而是：

> 当文本被分块、每个 chunk 独立编码得到 KV，再把这些 KV 拼接起来用于推理时，哪些 token / chunk 更敏感？小模型和大模型对这些高敏感位置的判断是否一致？

在这个问题下，当前实验主要观察：

- 每个 chunk 的 KV 偏差或输出影响
- token 级敏感性分布
- `0.5B` 与 `7B` 的 Pearson / Spearman / Kendall 相关性
- top-k 高敏感位置的重合比例

## 环境准备

建议使用单独的 Python 环境。

```bash
cd model
pip install -r requirements.txt
```

按脚本依赖情况，你通常还需要：

- CUDA 可用的 PyTorch
- Hugging Face / ModelScope 模型访问权限
- 足够的显存来加载 `Qwen2.5-7B`

## 运行方式

### 1. 下载模型和数据

```bash
cd model
python pull_LLM.py
python pull_dataset.py
```

### 2. 单样本分析

```bash
cd model
python compare_kv_sensitivity.py \
  --mode single \
  --method v3 \
  --chunk_size 32 \
  --max_length 512
```

### 3. 多样本汇总

```bash
cd model
python compare_kv_sensitivity.py \
  --mode multi \
  --method v3 \
  --chunk_size 32 \
  --max_length 512 \
  --num_samples 5
```

### 常用参数

- `--mode single|multi`
- `--method v2|v3`
- `--chunk_size`
- `--max_length`
- `--num_samples`
- `--skip_7b`
- `--shallow_layers`

## 未纳入版本管理的内容

为保证仓库轻量可同步，以下内容默认不提交：

- 下载得到的模型权重
- 数据集缓存
- 实验结果与日志
- 本地量化产物
- 本地保存的 KV cache
- 第三方参考仓库

## 第三方参考项目

本地工作区里还放有两个参考项目，但它们不作为本仓库代码的一部分提交：

- [OSCAR](https://github.com/FutureMLS-Lab/OSCAR): KV cache INT2 quantization / rotation 方向参考
- [CacheBlend](https://github.com/YaoJiayi/CacheBlend): RAG 场景下 cached knowledge fusion 方向参考

如果你需要复现实验或继续做集成验证，请单独克隆这些项目。

## 后续方向

- 扩大 `LongBench-v2` 样本规模，验证统计稳定性
- 比较不同 `chunk_size`、`max_length` 下的相似性变化
- 评估是否能把 `0.5B` 的敏感性结果用于指导 `7B` 的 KV 重算或压缩策略
- 进一步和 KV quantization / cache fusion 方案建立联系
