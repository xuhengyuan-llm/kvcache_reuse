# cacheclip MVP in cache_blend

本目录是 cacheclip 的系统实现区域。这里保留并复用 `vllm_blend/` 的执行框架，但 cacheclip 的核心逻辑不是沿用旧 selector 假设，而是：

```text
小模型/量化模型离线用 value_new - value_old 差值算法计算 proxy_scores/proxy_indices
  -> 大模型读取 proxy_indices
  -> 大模型 check_layer 对 proxy_indices 做新 KV merge
  -> 大模型非 check_layer 直接使用自己的 old_kvs
```

MVP 阶段先实现“离线 proxy + 大模型 reuse”的顺序流程。在线并行优化放到后续阶段。

## MVP 整体流程

```text
Step 1: 小模型离线 proxy
  cacheclip_generate_proxy_qwen.py
    -> 加载 Qwen2.5-0.5B 或量化模型
    -> 对 chunks 做 collect=True
    -> 得到小模型自己的 small_old_kvs
    -> full prompt 进入 cacheclip_mode="proxy"
    -> 在小模型内部用 value_new - value_old 差值算法(同CacheBlend)计算 proxy_scores
    -> 对 proxy_scores 取 top-k 得到 proxy_indices
    -> 保存 proxy_records.pt

Step 2: 大模型 reuse
  cacheclip_run_reuse_qwen.py
    -> 加载 Qwen2.5-7B
    -> 读取 proxy_records.pt
    -> 对 chunks 做 collect=True
    -> 得到大模型自己的 large_old_kvs
    -> full prompt 进入 cacheclip_mode="reuse"
    -> xformers.py 读取 proxy_indices 作为 check_layer 需要重算新 KV 的 token 下标
    -> check_layer 对 proxy_indices 使用新 KV，其余 token 使用 old_kv
    -> 非 check_layer 直接使用该层 old_kv 作为 attention K/V
```

注意：小模型 KV 和大模型 KV 不共享、不相减、不互传。离线阶段传递的只有 token 位置级别的 `proxy_indices`、可选的 `proxy_scores`、`chunk_spans`、`suffix_len` 和 `full_input_ids`。

## 关键代码路径

`example/cacheclip_generate_proxy_qwen.py`

小模型离线 proxy 生成入口。它负责加载小模型、构造 chunks、收集小模型自己的 `old_kvs`，并在 `cacheclip_mode="proxy"` 下用 `value_new - value_old` 差值算法生成 `proxy_scores` 和 `proxy_indices`。

关键代码：

```text
build_small_llm(...)
generate_proxy_for_sample(...)
metadata["cacheclip_mode"] = "proxy"
torch.save(records, output_dir / "proxy_records.pt")
```

`example/cacheclip_run_reuse_qwen.py`

大模型 reuse 入口。它负责加载离线 `proxy_records.pt`，构造大模型自己的 `old_kvs`，然后在 `cacheclip_mode="reuse"` 下把 `proxy_indices` 作为 check_layer 需要重算新 KV 的 token 下标。

关键代码：

```text
load_proxy_records(...)
run_reuse_for_sample(...)
metadata["cacheclip_mode"] = "reuse"
metadata["use_proxy_indices"] = True
metadata["proxy_indices"] = proxy_record["proxy_indices"]
```

`example/cacheclip_utils.py`

MVP 共用工具函数。它复用旧 `blend.py` 的样本结构和 chunk prefill 思路，但改为直接使用 `prompt_token_ids`，减少 decode/re-encode 引入的 special token 偏移。

关键函数：

```text
load_cacheclip_sample(...)
build_qwen_token_chunks(...)
collect_old_kvs(...)
assert_token_alignment(...)
get_ttft(...)
```

`vllm_blend/vllm/model_executor/models/qwen2.py`

Qwen2/Qwen2.5 的执行底座。当前已经支持：

```text
collect=True 收集 self_attn.hack_kv
old_kvs 保存逐层 chunk KV
check=True 进入 status=1/3
status=1 在 check_layer 做 proxy/diff 或 KV merge
status=3 在非 check_layer 直接使用 old_kv
不裁剪 positions/residual，保持 full sequence 输出
```

本文件新增了 cacheclip 相关 metadata 字段，使小模型 proxy 与大模型 reuse 能使用同一套运行时字段名。

`vllm_blend/vllm/attention/backends/xformers.py`

status=1 的 proxy/diff 与 check_layer KV merge、status=3 的非 check_layer old_kv 复用都在这里。MVP 已新增：

```text
cacheclip_mode="proxy"
  小模型内部使用 value_new - value_old 差值算法计算 proxy_scores
  对 proxy_scores 取 top-k 得到 proxy_indices

cacheclip_mode="reuse"
  大模型直接读取 proxy_indices 作为 check_layer 需要重算新 KV 的 token 下标
```

check_layer 的 KV merge 使用大模型自己的 `old_kv`，只在 `proxy_indices` 位置写入新 KV：

```text
key_old[proxy_indices] = key[proxy_indices]
value_old[proxy_indices] = value[proxy_indices]
key = key_old
value = value_old
```

非 check_layer 不做 diff/top-k，也不做局部写回，直接使用该层 `old_kv` 作为 attention K/V。

## metadata 字段含义

`cache_fuse_metadata` 是当前 vLLM worker/model/attention 之间传递运行时状态的 dict。MVP 阶段我们复用这个 dict 的传递路径，但新增 cacheclip 语义。

原有字段：

- `collect`: 是否处于 chunk prefill KV 收集阶段。为 `True` 时，`qwen2.py` 会把当前层 `[k, v]` 保存到 `self_attn.hack_kv`。
- `check`: 是否启用 full prompt 的 reuse 路径。为 `True` 时，`qwen2.py` 会设置 `status=1/3`。
- `check_layers`: 哪些层进入 `status=1`。MVP 仍使用当前底座里的默认设置。
- `recomp_ratio`: 控制 top-k 数量。MVP 阶段在小模型 proxy 中用于从 `value_new - value_old` 差值分数里选择最高的一部分 token。
- `suffix_len`: query/suffix token 长度。`xformers.py` 会强制把 suffix/query token 加入 check_layer 重算 KV 下标。
- `imp_indices`: 当前请求在 check_layer 需要重算新 KV 的 token 下标；MVP 中不再用于裁剪 query/positions/residual。
- `old_kvs`: 不在 metadata 内，而是保存在 model 对象上。小模型和大模型各自构造、各自使用。
- `fake_q`、`org_pos`: 用于对 old K 做 RoPE 对齐的运行时字段。
- `attn_bias`: attention backend 中使用的 attention bias。
- `kv_cache_dtype`: 当前 KV cache dtype。

cacheclip 新增字段：

- `cacheclip_mode`: 区分运行语义。
  - `"proxy"`: 小模型离线使用 `value_new - value_old` 差值算法计算 proxy。
  - `"reuse"`: 大模型读取离线 proxy 做 reuse。
  - `None`: 不启用 cacheclip 语义。
- `use_proxy_indices`: 是否直接使用外部传入的 `proxy_indices`。大模型 reuse 阶段设为 `True`。
- `proxy_indices`: 小模型或量化模型导出的 check_layer 重算 KV token 下标。MVP 阶段由 `proxy_records.pt` 加载后写入大模型 metadata。
- `proxy_scores`: 小模型 proxy 阶段导出的 `value_new - value_old` 差值分数，用于 top-k 选取和后续分析。

## 离线 proxy 产物

默认输出目录：

```text
cacheclip_outputs/proxy/
```

主要文件：

```text
config.json
samples.jsonl
proxy_records.pt
```

`proxy_records.pt` 中每条 record 包含：

```text
sample_id
input_path
full_input_ids
chunk_spans
suffix_len
proxy_indices
proxy_scores
```

`full_input_ids` 用于大模型阶段做 token 对齐检查。MVP 假设 Qwen2.5 小模型和大模型 tokenizer 一致；如果后续发现不一致，可改成 chunk-level proxy，再根据大模型 `chunk_spans` 展开成大模型 token indices。

## 大模型 reuse 输出

默认输出目录：

```text
cacheclip_outputs/reuse/
```

主要文件：

```text
config.json
per_sample.jsonl
```

`per_sample.jsonl` 每条样本保存：

```text
sample_id
input_path
chunk_spans
suffix_len
proxy_indices
cached_text
normal_text
cached_ttft
normal_ttft
```

## 运行方式

在 `cache_blend/` 目录下运行。

先生成小模型离线 proxy：

```bash
PYTHONPATH=./vllm_blend CUDA_VISIBLE_DEVICES=3 \
python example/cacheclip_generate_proxy_qwen.py \
  --sample-start 1 \
  --sample-end 1 \
  --output-dir cacheclip_outputs/proxy
```

再运行大模型 reuse：

```bash
PYTHONPATH=./vllm_blend CUDA_VISIBLE_DEVICES=2 \
python example/cacheclip_run_reuse_qwen.py \
  --sample-start 1 \
  --sample-end 1 \
  --proxy-path cacheclip_outputs/proxy/proxy_records.pt \
  --output-dir cacheclip_outputs/reuse
```

如果本地 `vllm_blend` 尚未编译，需要先在隔离环境中执行：

```bash
cd vllm_blend
pip install -e .
```

## MVP 与并行阶段的边界

MVP 阶段：

```text
小模型脚本离线生成 proxy_records.pt
大模型脚本读取 proxy_records.pt
两个阶段顺序执行
不共享 runtime metadata object
不共享 KV tensor
```

并行加速阶段再考虑：

```text
controller 构造 CacheClipRequest
small_worker 返回 ProxyResult
large_worker 构造 large_old_kvs
controller 将 ProxyResult.proxy_indices 下发给 large_worker
large_worker 返回 ReuseResult
```

后续可能新增的数据对象：

- `CacheClipRequest`: 保存 `sample_id`、`full_input_ids`、`chunk_spans`、`suffix_len`、输入样本文本。
- `ProxyResult`: 保存 `sample_id`、`proxy_indices`、`proxy_scores`、tokenizer/config 信息。
- `ReuseResult`: 保存 `sample_id`、生成文本、TTFT、重算比例、运行状态。

并行阶段仍不应传递小模型 KV 给大模型。大模型只接收位置级别的 proxy 结果，并继续使用自己的 `old_kvs` 做 reuse。
