# KV Cache Sensitivity 扩展实验设计

本文档定义下一阶段实验，用于系统验证同族不同参数量模型之间的 KV cache 敏感性相似性。

## 实验对象

### 模型

- 小模型：`Qwen2.5-0.5B-Instruct`
- 大模型：`Qwen2.5-7B-Instruct`
- 模型关系：同族、不同参数规模

### 数据集

- 数据集：`LongBench-v2`
- 当前脚本默认路径：`model/datasets/ZhipuAI___long_bench-v2`
- 当前使用 split：`train`
- 主要字段：
  - `context`
  - `question`
  - `domain`
  - `sub_domain`
  - `difficulty`
  - `length`

### 主实验脚本

- `model/compare_kv_sensitivity.py`
- 当前推荐方法：`v3`
- `v3` 含义：独立编码法，比较 chunk 独立编码得到的 KV 与完整连续编码得到的 KV 之间的差异。

## 核心问题

当前实验不直接判断两个模型整体能力是否相似，而是判断：

> 在 chunk KV reuse 场景中，`Qwen2.5-0.5B` 能否预测 `Qwen2.5-7B` 对哪些 token / chunk 更敏感。

换句话说，我们关心的是小模型能否作为大模型 KV cache 重算或压缩策略的 proxy。

## 总体目标

本轮实验要回答三个问题：

1. 现有 5 个样本上的相似性结论是否能在更大样本规模下保持。
2. 不同 `chunk_size` 会如何影响 0.5B 与 7B 的敏感性一致性。
3. 不同 `max_length` 会如何影响长上下文下的敏感性一致性。

## 统一评价指标

每组实验都记录以下指标：

- `mean_pearson`
- `std_pearson`
- `mean_spearman`
- `std_spearman`
- `mean_kendall`
- `std_kendall`
- `mean_overlap_15pct`
- `std_overlap_15pct`
- 成功样本数
- 失败样本数
- 失败原因，例如 OOM、模型加载失败、数据异常
- 总耗时

其中：

- Pearson 反映线性趋势相似性。
- Spearman / Kendall 反映排序相似性。
- Top-15% overlap 反映高敏感 token / chunk 的直接重合程度。

## 实验 1：扩大样本规模

### 目标

确认当前 5 个样本上的结论是否稳定，避免偶然样本导致过高估计。

### 固定参数

- `method = v3`
- `chunk_size = 32`
- `max_length = 512`

### 变量

- `num_samples = 50`
- 后续可扩展到 `num_samples = 100`

### 推荐命令

```bash
cd model
python compare_kv_sensitivity.py \
  --mode multi \
  --method v3 \
  --chunk_size 32 \
  --max_length 512 \
  --num_samples 50 \
  --save_dir ./sensitivity_scale_n50
```

### 样本来源检查

开跑前需要统计前 `50` 个样本的分布：

- `domain`
- `sub_domain`
- `difficulty`
- `length`

如果样本高度集中在某一类任务，需要在结果解释中注明偏差。

### 预期产物

- `model/sensitivity_scale_n50/summary.json`
- 每个样本的 `results.json`
- 样本分布统计

## 实验 2：扫描 chunk size

### 目标

判断在什么分块粒度下，小模型对大模型敏感性的预测最可靠。

### 固定参数

- `method = v3`
- `num_samples = 50`
- `max_length = 512`

### 变量

```text
chunk_size = 16, 32, 64, 128
```

### 推荐命令

```bash
cd model

python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 16  --max_length 512 --num_samples 50 --save_dir ./sweep_chunk_16
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 32  --max_length 512 --num_samples 50 --save_dir ./sweep_chunk_32
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 64  --max_length 512 --num_samples 50 --save_dir ./sweep_chunk_64
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 128 --max_length 512 --num_samples 50 --save_dir ./sweep_chunk_128
```

### 重点观察

- `chunk_size` 变小时，top-k overlap 是否提高。
- `chunk_size` 变大时，Pearson / Spearman 是否更稳定。
- 哪个粒度最适合作为后续 0.5B-guided recompute 的策略单位。

### 预期产物

- `model/sweep_chunk_16/summary.json`
- `model/sweep_chunk_32/summary.json`
- `model/sweep_chunk_64/summary.json`
- `model/sweep_chunk_128/summary.json`
- 一个跨 chunk size 的汇总表

## 实验 3：扫描 max length

### 目标

判断上下文长度增加后，0.5B 对 7B 的敏感性预测是否退化。

### 固定参数

- `method = v3`
- `num_samples = 50`
- `chunk_size = 32`

### 变量

```text
max_length = 512, 1024, 2048, 4096
```

### 推荐命令

```bash
cd model

python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 32 --max_length 512  --num_samples 50 --save_dir ./sweep_len_512
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 32 --max_length 1024 --num_samples 50 --save_dir ./sweep_len_1024
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 32 --max_length 2048 --num_samples 50 --save_dir ./sweep_len_2048
python compare_kv_sensitivity.py --mode multi --method v3 --chunk_size 32 --max_length 4096 --num_samples 50 --save_dir ./sweep_len_4096
```

### 重点观察

- `max_length` 增大后，Pearson / Spearman 是否下降。
- 长上下文后段 chunk 是否更容易出现 0.5B 与 7B 不一致。
- `4096` 长度下是否出现明显 OOM 或运行时间不可接受的问题。

### 预期产物

- `model/sweep_len_512/summary.json`
- `model/sweep_len_1024/summary.json`
- `model/sweep_len_2048/summary.json`
- `model/sweep_len_4096/summary.json`
- 一个跨 max length 的汇总表

## 推荐执行顺序

1. 样本来源检查
2. 实验 1：`num_samples = 50`
3. 实验 2：扫 `chunk_size`
4. 实验 3：扫 `max_length`

不建议一开始做完整笛卡尔积：

```text
chunk_size x max_length
```

原因是计算成本较高，而且当前阶段更需要先确认单变量趋势。

## 初步判定标准

如果满足以下条件，可以认为 0.5B proxy 具有继续推进价值：

- `mean_pearson` 在多数设置下保持较高水平。
- `mean_spearman` 在扩大样本后仍然稳定。
- `mean_overlap_15pct` 明显高于随机选择 baseline。
- 长上下文下指标没有快速坍塌。

如果出现以下情况，需要重新评估假设：

- 样本扩大后 `mean_spearman` 大幅下降。
- `mean_overlap_15pct` 接近随机水平。
- `max_length` 增大后相似性明显退化。
- 结果高度依赖某一类 `domain` 或 `difficulty`。

## 下一步

完成以上三组实验后，再进入策略验证：

1. 用 `0.5B` 预测高敏感 chunk。
2. 在 `7B` 上只重算这些 chunk。
3. 与随机重算、全部重算、全部复用进行对比。

这一步将从“相似性判定”推进到“是否能节省 7B 计算”的实用性验证。
