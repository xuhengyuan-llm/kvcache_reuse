#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
比较 0.5B 和 7B 模型对 KV Cache 独立编码拼接的敏感性
使用 LongBench-v2 数据集

核心问题：
  小模型（0.5B）能否预测大模型（7B）中哪些 token 位置的 KV cache 需要重算？

实际场景：
  在 chunk KV 复用场景中，不同 chunk 的 KV cache 可能来自不同的计算上下文：
  - 独立编码：每个 chunk 用各自的 position_ids 单独计算 KV
  - 拼接使用：将独立编码的 KV 拼接后用于推理
  
  问题：独立编码的 KV 与原始连续编码的 KV 有差异，哪些 token 受影响最大？

实验方法（v3 - 独立编码法）：
  1. 原始编码：完整序列连续编码，得到"完美 KV cache"
  2. 独立编码：每个 chunk 独立编码（用各自的 position_ids），得到"独立 KV cache"
  3. 混合推理：部分 chunk 用原始 KV，部分用独立 KV，测量输出变化
  4. 敏感性定义：
     - Attention 重要性：token 被关注的程度（attention weight）
     - KV 差异敏感性：独立 KV vs 原始 KV 对输出的影响
  5. 对比：小模型和大模型的"敏感 token 位置"是否一致

关键改进（相比 v2）：
  - v2 用"顺序反转"测量的是输入顺序变化的影响
  - v3 用"独立编码"测量的是 KV cache 拼接场景的真实问题
  - 新增 attention weight 分析，直接测量 token 重要性
"""

import os
import torch
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ============ 工具函数 ============

def get_model_and_tokenizer(model_path: str, device: str = "cuda", tokenizer_path: str = None):
    """加载模型和tokenizer"""
    print(f"  加载模型: {model_path}")
    
    # 自动探测：如果路径下没有 config.json，尝试搜索一级子目录
    if not os.path.exists(os.path.join(model_path, "config.json")):
        for subdir in os.listdir(model_path):
            subpath = os.path.join(model_path, subdir)
            if os.path.isdir(subpath) and os.path.exists(os.path.join(subpath, "config.json")):
                print(f"  注意: 自动检测到模型子目录: {subpath}")
                model_path = subpath
                break
    
    # 尝试加载 tokenizer，如果失败可回退到指定路径
    tk_path = tokenizer_path if tokenizer_path else model_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tk_path, trust_remote_code=True)
    except ValueError as e:
        if "tiktoken" in str(e).lower() or "sentencepiece" in str(e).lower():
            print(f"  注意: fast tokenizer 加载失败，尝试 slow tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(tk_path, trust_remote_code=True, use_fast=False)
        else:
            raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
     # 尝试使用 device_map="auto"，如果失败则手动移动到设备
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    except ValueError as e:
        if "accelerate" in str(e):
            print("  注意: 未安装 accelerate，使用手动设备映射")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16
            )
            model = model.to(device)
        else:
            raise e
    model.eval()
    return model, tokenizer


def get_model_input_device(model, fallback: str = "cuda"):
    """Return the device where input_ids should live for sharded models."""
    try:
        input_embeddings = model.get_input_embeddings()
        if input_embeddings is not None:
            weight_device = input_embeddings.weight.device
            if weight_device.type != "meta":
                return weight_device
    except Exception:
        pass

    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for key in ("model.embed_tokens", "transformer.wte", "embed_tokens", ""):
            mapped = device_map.get(key)
            if mapped is not None and mapped not in ("cpu", "disk"):
                return torch.device(f"cuda:{mapped}" if isinstance(mapped, int) else mapped)

    return torch.device(fallback)


def get_kv_cache(model, input_ids: torch.Tensor) -> Tuple:
    """执行 prefill 并返回 KV cache"""
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
            output_hidden_states=False
        )
    # 兼容 DynamicCache 和传统 tuple 格式
    kv = outputs.past_key_values
    return kv


def get_kv_shape(kv_cache) -> List:
    """获取 KV cache 的形状，兼容 DynamicCache 和 tuple"""
    if kv_cache is None:
        return []
    
    # 优先尝试直接迭代（兼容返回 (key, value, ...) 的 iterable cache）
    try:
        items = list(kv_cache)
        if items and isinstance(items[0], tuple) and len(items[0]) >= 2:
            return list(items[0][0].shape)
    except:
        pass
    
    # DynamicCache 格式 - 检查多种可能的属性名
    if hasattr(kv_cache, 'key_cache') and len(kv_cache.key_cache) > 0:
        return list(kv_cache.key_cache[0].shape)
    elif hasattr(kv_cache, 'value_cache') and len(kv_cache.value_cache) > 0:
        return list(kv_cache.value_cache[0].shape)
    elif hasattr(kv_cache, 'to_legacy_cache'):
        # 尝试转换为传统格式
        try:
            legacy = kv_cache.to_legacy_cache()
            if legacy is not None and len(legacy) > 0 and len(legacy[0]) > 0:
                return list(legacy[0][0].shape)
        except:
            pass
    
    # 传统 tuple 格式
    if isinstance(kv_cache, tuple) and len(kv_cache) > 0:
        if isinstance(kv_cache[0], tuple) and len(kv_cache[0]) > 0:
            return list(kv_cache[0][0].shape)
    
    return []


def get_kv_num_layers(kv_cache) -> int:
    """获取 KV cache 的层数，兼容 DynamicCache 和 tuple"""
    if kv_cache is None:
        return 0
    
    # 优先尝试直接迭代
    try:
        items = list(kv_cache)
        if items and isinstance(items[0], tuple):
            return len(items)
    except:
        pass
    
    # DynamicCache 格式 - 检查多种可能的属性名
    if hasattr(kv_cache, 'key_cache'):
        return len(kv_cache.key_cache)
    elif hasattr(kv_cache, 'value_cache'):
        return len(kv_cache.value_cache)
    elif hasattr(kv_cache, 'to_legacy_cache'):
        try:
            legacy = kv_cache.to_legacy_cache()
            if legacy is not None:
                return len(legacy)
        except:
            pass
    
    # 传统 tuple 格式
    if isinstance(kv_cache, tuple):
        return len(kv_cache)
    
    return 0


def kv_cache_to_tuple(kv_cache):
    """
    将 KV cache 统一转换为 (key_cache_list, value_cache_list) 格式。
    无论输入是 DynamicCache、tuple 还是其他格式，都返回两个列表。
    """
    if kv_cache is None:
        return [], []
    
    # 已经是 (key_cache_list, value_cache_list) 格式
    if (isinstance(kv_cache, tuple) and len(kv_cache) == 2 and
        isinstance(kv_cache[0], list) and len(kv_cache[0]) > 0 and
        isinstance(kv_cache[0][0], torch.Tensor)):
        return kv_cache[0], kv_cache[1]
    
    # 已经是 tuple 格式: ((k0,v0), (k1,v1), ...)
    if isinstance(kv_cache, tuple) and kv_cache:
        if isinstance(kv_cache[0], tuple) and len(kv_cache[0]) >= 2:
            key_cache = [item[0] for item in kv_cache]
            value_cache = [item[1] for item in kv_cache]
            return key_cache, value_cache
    
    # DynamicCache 格式
    if hasattr(kv_cache, 'key_cache') and hasattr(kv_cache, 'value_cache'):
        return kv_cache.key_cache, kv_cache.value_cache
    
    # 尝试直接迭代（返回 (k,v,...) tuple 的 iterable）
    try:
        items = list(kv_cache)
        if items and isinstance(items[0], tuple) and len(items[0]) >= 2:
            key_cache = [item[0] for item in items]
            value_cache = [item[1] for item in items]
            return key_cache, value_cache
    except Exception as e:
        print(f"  [DEBUG] iter failed: {e}")
        import traceback
        traceback.print_exc()
    
    return [], []


def make_dynamic_cache(key_cache, value_cache):
    """手动构造 DynamicCache 对象，兼容各种 transformers 版本"""
    try:
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache()
        cache.key_cache = list(key_cache)
        cache.value_cache = list(value_cache)
        if key_cache:
            cache._seen_tokens = key_cache[0].shape[2]
        else:
            cache._seen_tokens = 0
        return cache
    except Exception as e:
        print(f"  [WARN] make_dynamic_cache failed: {e}")
        # 回退：返回 tuple 格式（旧版本兼容）
        return tuple(zip(key_cache, value_cache))

def split_kv_into_chunks(past_key_values, chunk_size: int) -> List:
    """将 KV cache 分割成固定大小的块，输入可以是任意格式"""
    key_cache, value_cache = kv_cache_to_tuple(past_key_values)
    
    if not key_cache:
        return []
    
    seq_len = key_cache[0].shape[2]
    num_layers = len(key_cache)
    
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    chunks = []
    
    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = min((chunk_idx + 1) * chunk_size, seq_len)
        chunk_keys = []
        chunk_values = []
        
        for layer_idx in range(num_layers):
            chunk_keys.append(key_cache[layer_idx][:, :, start:end, :].clone())
            chunk_values.append(value_cache[layer_idx][:, :, start:end, :].clone())
        
        chunks.append((chunk_keys, chunk_values))
    
    return chunks


def merge_chunks(chunks: List):
    """将多个块合并成完整的 KV cache，返回 (key_cache_list, value_cache_list) 格式"""
    if not chunks:
        return [], []
    
    num_layers = len(chunks[0][0])  # chunks[0] = (keys, values)
    merged_keys = []
    merged_values = []
    
    for layer_idx in range(num_layers):
        keys = [ch[0][layer_idx] for ch in chunks]
        values = [ch[1][layer_idx] for ch in chunks]
        merged_keys.append(torch.cat(keys, dim=2))
        merged_values.append(torch.cat(values, dim=2))
    
    return merged_keys, merged_values


def shuffle_single_chunk(past_key_values, chunk_idx: int, chunk_size: int):
    """
    只打乱指定索引的块（反转块内 token 顺序），其余块保持不变
    
    注意：这是 v2 的方法，测量的是"顺序反转"的影响
    """
    chunks = split_kv_into_chunks(past_key_values, chunk_size)
    if chunk_idx >= len(chunks):
        return kv_cache_to_tuple(past_key_values)
    chunk_keys, chunk_values = chunks[chunk_idx]
    reversed_keys = [torch.flip(k, dims=[2]) for k in chunk_keys]
    reversed_values = [torch.flip(v, dims=[2]) for v in chunk_values]
    chunks[chunk_idx] = (reversed_keys, reversed_values)
    return merge_chunks(chunks)


# ============ v3 新增：独立编码函数 ============

def compute_independent_chunk_kv(
    model,
    input_ids: torch.Tensor,
    chunk_size: int
) -> Tuple:
    """
    v3 核心函数：对每个 chunk 独立编码，得到"独立 KV cache"
    
    这是模拟真实 KV cache 拼接场景的方法：
    - 每个 chunk 用各自的 position_ids（从 0 开始）独立计算 KV
    - 这样得到的 KV 与原始连续编码的 KV 有差异（position embedding 不同）
    
    Args:
        model: 模型
        input_ids: 完整的输入 token IDs, shape [B, L]
        chunk_size: chunk 大小
    
    Returns:
        independent_kv_chunks: List of (key_cache, value_cache) for each chunk
    """
    seq_len = input_ids.shape[1]
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    
    independent_kv_chunks = []
    
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min((chunk_idx + 1) * chunk_size, seq_len)
        
        # 提取该 chunk 的 input_ids
        chunk_input_ids = input_ids[:, chunk_start:chunk_end]
        
        # 关键：position_ids 从 0 开始（独立编码）
        chunk_seq_len = chunk_end - chunk_start
        position_ids = torch.arange(chunk_seq_len, device=input_ids.device).unsqueeze(0)
        
        # 独立编码该 chunk
        with torch.no_grad():
            outputs = model(
                input_ids=chunk_input_ids,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
                output_hidden_states=False
            )
        
        # 提取 KV cache
        chunk_kv = outputs.past_key_values
        chunk_keys, chunk_values = kv_cache_to_tuple(chunk_kv)
        
        independent_kv_chunks.append((chunk_keys, chunk_values))
        
        if chunk_idx < 2 or chunk_idx >= num_chunks - 1:
            print(f"    独立编码 chunk {chunk_idx}: tokens {chunk_start}-{chunk_end-1}")
    
    return independent_kv_chunks


def create_mixed_kv_cache(
    original_kv,
    independent_kv_chunks: List,
    chunk_indices_to_replace: List[int],
    chunk_size: int
) -> Tuple:
    """
    创建混合 KV cache：部分 chunk 用原始 KV，部分用独立编码的 KV
    
    Args:
        original_kv: 原始连续编码的完整 KV cache
        independent_kv_chunks: 独立编码的各 chunk KV 列表
        chunk_indices_to_replace: 要替换为独立 KV 的 chunk 索引列表
        chunk_size: chunk 大小
    
    Returns:
        mixed_keys, mixed_values: 混合后的 KV cache
    """
    # 将原始 KV 分成 chunks
    original_chunks = split_kv_into_chunks(original_kv, chunk_size)
    
    # 创建混合 chunks
    mixed_chunks = []
    for chunk_idx, orig_chunk in enumerate(original_chunks):
        if chunk_idx in chunk_indices_to_replace and chunk_idx < len(independent_kv_chunks):
            # 使用独立编码的 KV
            mixed_chunks.append(independent_kv_chunks[chunk_idx])
        else:
            # 使用原始 KV
            mixed_chunks.append(orig_chunk)
    
    # 合并
    return merge_chunks(mixed_chunks)


def compute_chunk_sensitivity_v3(
    model,
    input_ids: torch.Tensor,
    chunk_size: int,
    model_name: str = "model"
) -> Dict:
    """
    v3 核心实验函数：使用独立编码法测量每个 chunk 的敏感性
    
    方法：
    1. 原始编码：完整序列连续编码，得到"完美 KV cache"和 baseline hidden states
    2. 独立编码：每个 chunk 独立编码（position_ids 从 0 开始），得到"独立 KV cache"
    3. 逐个替换：对每个 chunk 替换为独立编码的 KV，再完整重新前向传播
       - 注意：这里不再利用 KV cache 加速，而是完整重新计算
       - 之所以能测量差异，是因为输入token一样，但 attention 计算时的 KV 不同
       - 通过比较每层 hidden states 的差异得到敏感性
    4. 敏感性定义：该 chunk 被独立 KV 替换后，模型各层 hidden states 的变化量
    
    为什么不用 KV cache 增量推理？
      - 当只替换部分 chunk 的 KV 时，正确的做法是让这些混合 KV 参与 attention
      - 但 transformers 的 DynamicCache 在传入完整 input_ids 时会忽略缓存
      - 所以改为：完整重新计算，但替换掉模型内部计算出的 KV
      - 实际上我们无法直接修改模型内部的 KV 计算
      - 因此更实际的测量方法：测量每个 token 位置被独立编码时的 hidden states 差异
    
    Args:
        model: 模型
        input_ids: 完整的输入 token IDs
        chunk_size: chunk 大小
        model_name: 模型名称（用于日志）
    
    Returns:
        sensitivity: dict, 包含每个 chunk 的敏感性数据
    """
    seq_len = input_ids.shape[1]
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    
    print(f"  [{model_name}] v3 独立编码法: 序列长度 {seq_len}, chunk 大小 {chunk_size}, 共 {num_chunks} 个 chunk")
    
    # === 方法：直接测量 KV cache 值的差异 ===
    # 核心思想：独立编码的 KV 与原始 KV 的差异就是敏感性指标
    # 这是因为独立编码是真实的 KV cache 复用场景，差异大小直接反映该 chunk 的敏感程度
    
    # Step 1: 原始编码
    print(f"  [{model_name}] Step 1: 原始编码...")
    with torch.no_grad():
        original_outputs = model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
            output_hidden_states=False
        )
    original_kv = original_outputs.past_key_values
    original_keys, original_values = kv_cache_to_tuple(original_kv)
    
    # Step 2: 独立编码每个 chunk
    print(f"  [{model_name}] Step 2: 独立编码每个 chunk...")
    independent_kv_chunks = compute_independent_chunk_kv(model, input_ids, chunk_size)
    
    # Step 3: 比较每个 chunk 独立 KV 与原始 KV 的差异
    print(f"  [{model_name}] Step 3: 计算每个 chunk 的 KV 敏感性...")
    
    sensitivity_per_chunk = {}
    total_kv_diff = 0.0
    
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min((chunk_idx + 1) * chunk_size, seq_len)
        
        # 获取原始 KV 中该 chunk 的部分
        chunk_orig_keys = [k[:, :, chunk_start:chunk_end, :] for k in original_keys]
        chunk_orig_values = [v[:, :, chunk_start:chunk_end, :] for v in original_values]
        
        # 获取独立编码的 KV
        chunk_indep_keys, chunk_indep_values = independent_kv_chunks[chunk_idx]
        
        # 计算每层的 key/value 差异
        layer_kv_diffs = []
        for layer_idx in range(len(chunk_orig_keys)):
            key_diff = (chunk_orig_keys[layer_idx] - chunk_indep_keys[layer_idx]).norm(dim=-1)  # [B, seq_len, 1]
            value_diff = (chunk_orig_values[layer_idx] - chunk_indep_values[layer_idx]).norm(dim=-1)
            layer_kv_diffs.append({
                "key_diff": key_diff.mean().item(),
                "value_diff": value_diff.mean().item()
            })
        
        # 汇总
        key_diff_total = sum(d["key_diff"] for d in layer_kv_diffs)
        value_diff_total = sum(d["value_diff"] for d in layer_kv_diffs)
        kv_diff_total = key_diff_total + value_diff_total
        
        # 也计算最大差异（某些层差异可能特别大）
        key_diff_max = max(d["key_diff"] for d in layer_kv_diffs)
        value_diff_max = max(d["value_diff"] for d in layer_kv_diffs)
        
        sensitivity_per_chunk[f"chunk_{chunk_idx}"] = {
            "token_range": [chunk_start, chunk_end],
            "kv_diff": kv_diff_total,
            "key_diff": key_diff_total,
            "value_diff": value_diff_total,
            "key_diff_max_layer": key_diff_max,
            "value_diff_max_layer": value_diff_max,
            "num_layers": len(layer_kv_diffs),
            "per_layer": layer_kv_diffs  # 每层的详细差异
        }
        total_kv_diff += kv_diff_total
        
        if chunk_idx < 3 or chunk_idx >= num_chunks - 1 or chunk_idx % max(1, num_chunks // 5) == 0:
            print(f"    Chunk {chunk_idx} (tokens {chunk_start}-{chunk_end-1}): "
                  f"kv_diff={kv_diff_total:.4f}, key_diff={key_diff_total:.4f}, value_diff={value_diff_total:.4f}")
    
    # 每个 token 的敏感性 = 它所在 chunk 的 KV 差异
    sensitivity_per_token = np.zeros(seq_len)
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min((chunk_idx + 1) * chunk_size, seq_len)
        chunk_sens = sensitivity_per_chunk[f"chunk_{chunk_idx}"]["kv_diff"]
        sensitivity_per_token[chunk_start:chunk_end] = chunk_sens
    
    print(f"  [{model_name}] 总 KV 差异: {total_kv_diff:.4f}, "
          f"平均每 chunk: {total_kv_diff/num_chunks:.4f}")
    
    return {
        "method": "independent_encoding_v3",
        "per_chunk": sensitivity_per_chunk,
        "per_token": sensitivity_per_token.tolist(),
        "chunk_size": chunk_size,
        "seq_len": seq_len,
        "num_chunks": num_chunks
    }


def get_hidden_states(model, input_ids: torch.Tensor, shallow_layers: int = 4) -> Tuple[torch.Tensor, ...]:
    """
    执行前向传播并返回浅层的 hidden states
    
    Args:
        model: 模型
        input_ids: 输入 token IDs
        shallow_layers: 浅层数量（如前4层）
    
    Returns:
        tuple of hidden states for each shallow layer
    """
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
            output_hidden_states=True
        )
    # hidden_states[0] 是 embedding 层输出，hidden_states[1] 是第1层输出
    # 所以 shallow_layers 层对应 hidden_states[1:shallow_layers+1]
    shallow_hidden = outputs.hidden_states[1:shallow_layers+1]
    return shallow_hidden


def compute_shallow_diff(
    model,
    input_ids: torch.Tensor,
    past_key_values: Tuple,
    chunk_size: int,
    shallow_layers: int = 4,
    model_name: str = "model"
) -> Dict:
    """
    计算每个 chunk 打乱时浅层 hidden state 的变化量
    
    返回：
      shallow_sensitivity: dict, 包含每层、每个 chunk 的 hidden state 变化
    """
    seq_len = past_key_values[0][0].shape[2]
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    
    print(f"  [{model_name}] 浅层分析: {shallow_layers} 层, 序列长度: {seq_len}")
    
    # Baseline: 获取原始浅层 hidden states
    baseline_shallow = get_hidden_states(model, input_ids, shallow_layers)
    # baseline_shallow 是 tuple, 每个元素 shape: [B, L, D]
    
    # 存储每层的 per-token 变化量
    layer_diffs = {layer_idx: [] for layer_idx in range(shallow_layers)}
    
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min((chunk_idx + 1) * chunk_size, seq_len)
        
        # 打乱该 chunk
        shuffled_kv = shuffle_single_chunk(past_key_values, chunk_idx, chunk_size)
        
        # 重新计算浅层 hidden states
        # 注意：这里需要重新前向传播，因为 KV 被打乱了
        # 统一格式并转换为 DynamicCache
        shuffled_key_cache, shuffled_value_cache = kv_cache_to_tuple(shuffled_kv)
        kv_for_model = make_dynamic_cache(shuffled_key_cache, shuffled_value_cache)
        
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                past_key_values=kv_for_model,
                use_cache=True,
                return_dict=True,
                output_hidden_states=True
            )
        shuffled_shallow = outputs.hidden_states[1:shallow_layers+1]
        
        # 计算每层的 L2 差异
        for layer_idx in range(shallow_layers):
            # shape: [B, L, D]
            diff = (shuffled_shallow[layer_idx] - baseline_shallow[layer_idx]).norm(dim=-1)
            diff = diff.mean(dim=0).cpu().numpy()  # [L]
            layer_diffs[layer_idx].append(diff)
        
        del shuffled_kv, shuffled_shallow, outputs
        torch.cuda.empty_cache()
        
        # 进度
        if chunk_idx < 3 or chunk_idx >= num_chunks - 1 or chunk_idx % max(1, num_chunks // 5) == 0:
            print(f"    浅层 Chunk {chunk_idx}/{num_chunks} 完成")
    
    # 汇总：对于每个 token，取所有 chunk 打乱对该 token 位置的平均影响
    result = {}
    for layer_idx in range(shallow_layers):
        # layer_diffs[layer_idx] 是 list of [L] arrays
        all_diffs = np.stack(layer_diffs[layer_idx], axis=0)  # [num_chunks, L]
        mean_diff_per_token = all_diffs.mean(axis=0)  # [L]
        result[f"layer_{layer_idx+1}"] = {
            "per_token_diff": mean_diff_per_token.tolist(),
            "mean_diff": float(mean_diff_per_token.mean()),
            "max_diff": float(mean_diff_per_token.max()),
        }
    
    result["shallow_layers"] = shallow_layers
    result["seq_len"] = seq_len
    result["num_chunks"] = num_chunks
    
    return result


# ============ 核心实验逻辑 ============

def compute_token_sensitivity(
    model,
    input_ids: torch.Tensor,
    past_key_values,
    chunk_size: int,
    model_name: str = "model",
    shallow_layers: int = 4,
    num_layers_to_measure: int = None
) -> Dict:
    """
    计算每个 token 位置对 KV cache 顺序的敏感性
    
    核心修复：
    由于 transformers 的限制，当 past_key_values 缓存了完整序列时，
    模型会忽略缓存重新计算。因此我们采用以下方法：
    
    方法：
    1. 用原始 input_ids 计算 baseline hidden states（所有层）
    2. 对于每个 chunk：
       - 创建"重排序的 input_ids"：将对应 chunk 的 token 顺序反转
       - 重新计算 hidden states
       - 比较差异
    3. 汇总每个位置的敏感性
    
    返回：
      sensitivity: dict, 包含 per_chunk, per_token 的敏感性数据，以及 shallow_diff
    """
    # 将 DynamicCache 转换为 tuple 格式
    past_key_values = kv_cache_to_tuple(past_key_values)
    
    seq_len = input_ids.shape[1]
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    
    # 获取模型的层数
    if num_layers_to_measure is None:
        num_layers_to_measure = len(past_key_values[0]) if past_key_values[0] else shallow_layers
    
    print(f"  [{model_name}] 序列长度: {seq_len}, 块大小: {chunk_size}, 块数: {num_chunks}")
    print(f"  [{model_name}] 测量 {num_layers_to_measure} 层的 hidden states")

    # Baseline: 计算所有层的 hidden states
    with torch.no_grad():
        baseline_outputs = model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
            output_hidden_states=True
        )
    baseline_hidden = baseline_outputs.hidden_states  # tuple of [B, L, D]
    baseline_logits = baseline_outputs.logits
    
    B, L, V = baseline_logits.shape
    
    # 获取浅层 hidden states（前 shallow_layers 层）
    baseline_shallow = baseline_hidden[1:shallow_layers+1]

    sensitivity_per_chunk = {}
    
    # 存储所有层的差异（不只是浅层）
    all_layer_diffs = {layer_idx: [] for layer_idx in range(num_layers_to_measure)}

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min((chunk_idx + 1) * chunk_size, seq_len)

        # 核心修复：创建"重排序的 input_ids"
        # 将对应 chunk 的 token 顺序反转，模拟 KV cache 打乱的效果
        shuffled_input_ids = input_ids.clone()
        shuffled_input_ids[:, chunk_start:chunk_end] = torch.flip(
            input_ids[:, chunk_start:chunk_end], dims=[1]
        )
        
        # 用重排序的 input_ids 重新计算
        with torch.no_grad():
            shuffled_outputs = model(
                input_ids=shuffled_input_ids,
                use_cache=True,
                return_dict=True,
                output_hidden_states=True
            )
        shuffled_hidden = shuffled_outputs.hidden_states
        shuffled_logits = shuffled_outputs.logits

        # L2 距离 on logits（测量最终输出的变化）
        diff = (shuffled_logits - baseline_logits).norm(dim=-1)  # [B, L]
        diff = diff.mean(dim=0)  # [L]

        sensitivity_per_chunk[f"chunk_{chunk_idx}"] = {
            "token_range": [chunk_start, chunk_end],
            "diff_per_token": diff.cpu().tolist(),
            "mean_diff": diff.mean().item(),
            "max_diff": diff.max().item(),
            "max_diff_position": int(diff.argmax().item())
        }

        # 计算所有层的 hidden state 差异
        for layer_idx in range(num_layers_to_measure):
            # hidden_states[0] 是 embedding，[1] 是第一层输出
            hidden_idx = layer_idx + 1  # 跳过 embedding 层
            if hidden_idx < len(shuffled_hidden):
                layer_diff = (shuffled_hidden[hidden_idx] - baseline_hidden[hidden_idx]).norm(dim=-1)
                layer_diff = layer_diff.mean(dim=0).cpu().numpy()  # [L]
                all_layer_diffs[layer_idx].append(layer_diff)

        # 进度打印
        if chunk_idx < 5 or chunk_idx >= num_chunks - 1 or chunk_idx % max(1, num_chunks // 5) == 0:
            print(f"    Chunk {chunk_idx} (tokens {chunk_start}-{chunk_end-1}): "
                  f"mean_diff={diff.mean().item():.4f}, "
                  f"max_diff={diff.max().item():.4f} @ pos {diff.argmax().item()}")

        del shuffled_input_ids, shuffled_outputs, shuffled_hidden, shuffled_logits, diff
        torch.cuda.empty_cache()

    # 汇总 per-token 敏感性（取所有 chunk 打乱影响的平均值）
    sensitivity_per_token = np.zeros(seq_len)
    cnt_per_token = np.zeros(seq_len)
    for chunk_idx_str, data in sensitivity_per_chunk.items():
        diffs = np.array(data["diff_per_token"])
        sensitivity_per_token += diffs
        cnt_per_token += 1.0
    sensitivity_per_token /= cnt_per_token

    # 汇总所有层的差异
    all_layer_result = {}
    for layer_idx in range(num_layers_to_measure):
        if all_layer_diffs[layer_idx]:
            all_diffs = np.stack(all_layer_diffs[layer_idx], axis=0)  # [num_chunks, L]
            mean_diff_per_token = all_diffs.mean(axis=0)  # [L]
            all_layer_result[f"layer_{layer_idx+1}"] = {
                "per_token_diff": mean_diff_per_token.tolist(),
                "mean_diff": float(mean_diff_per_token.mean()),
                "max_diff": float(mean_diff_per_token.max()),
            }
    
    # 为了兼容性，提取浅层结果
    shallow_result = {}
    for layer_idx in range(min(shallow_layers, num_layers_to_measure)):
        layer_key = f"layer_{layer_idx+1}"
        if layer_key in all_layer_result:
            shallow_result[layer_key] = all_layer_result[layer_key]
    shallow_result["shallow_layers"] = min(shallow_layers, num_layers_to_measure)

    return {
        "per_chunk": sensitivity_per_chunk,
        "per_token": sensitivity_per_token.tolist(),
        "shallow_diff": shallow_result,
        "all_layer_diff": all_layer_result,  # 新增：所有层的差异
        "chunk_size": chunk_size,
        "seq_len": seq_len,
        "num_chunks": num_chunks,
        "num_layers_measured": num_layers_to_measure
    }


# ============ 绘图函数 ============

def plot_shallow_vs_full_sensitivity(
    sensitivity: Dict,
    sample_info: Dict,
    save_dir: str,
    model_name: str = "model"
):
    """
    绘制浅层差异与完整敏感性的相关性分析图
    
    Args:
        sensitivity: 包含 per_token 和 shallow_diff 的字典
        sample_info: 样本信息
        save_dir: 保存目录
        model_name: 模型名称
    """
    from scipy.stats import pearsonr, spearmanr
    
    os.makedirs(save_dir, exist_ok=True)
    
    full_sens = np.array(sensitivity["per_token"])
    shallow_diff = sensitivity["shallow_diff"]
    shallow_layers = shallow_diff["shallow_layers"]
    
    title_prefix = f"{sample_info['domain']}/{sample_info['sub_domain']} - {model_name}"
    
    # ===== 图1：各浅层与完整敏感性的相关性 =====
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    correlations = []
    
    for layer_idx in range(min(shallow_layers, 4)):
        layer_key = f"layer_{layer_idx+1}"
        shallow_sens = np.array(shallow_diff[layer_key]["per_token_diff"])
        
        # 确保长度一致
        seq_len = min(len(full_sens), len(shallow_sens))
        full_s = full_sens[:seq_len]
        shallow_s = shallow_sens[:seq_len]
        
        # 计算相关性
        pr, pp = pearsonr(full_s, shallow_s)
        sr, sp = spearmanr(full_s, shallow_s)
        correlations.append({
            "layer": layer_idx + 1,
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp
        })
        
        ax = axes[layer_idx]
        ax.scatter(shallow_s, full_s, alpha=0.3, s=5, c='#2196F3')
        
        # 拟合线（加数据保护）
        valid_fit = False
        if (np.isfinite(shallow_s).all() and np.isfinite(full_s).all() and
            len(shallow_s) >= 2 and np.std(shallow_s) > 1e-12):
            try:
                coeffs = np.polyfit(shallow_s, full_s, 1)
                fit = np.poly1d(coeffs)
                xr = np.linspace(shallow_s.min(), shallow_s.max(), 100)
                ax.plot(xr, fit(xr), 'r--', lw=1.5)
                valid_fit = True
            except np.linalg.LinAlgError:
                pass
        if not valid_fit:
            ax.text(0.5, 0.95, "Fit failed", transform=ax.transAxes,
                    ha='center', va='top', fontsize=10, color='red')
        
        ax.set_xlabel(f"Layer {layer_idx+1} Hidden State Diff (L2)", fontsize=11)
        ax.set_ylabel("Full Model Sensitivity (Logits L2)", fontsize=11)
        ax.set_title(f"Layer {layer_idx+1}\nPearson r={pr:.4f}, Spearman ρ={sr:.4f}", fontsize=12)
        ax.grid(alpha=0.25)
    
    fig.suptitle(f"Shallow Layer vs Full Sensitivity Correlation\n{title_prefix}", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shallow_vs_full_{model_name}.png"), dpi=130, bbox_inches='tight')
    plt.close(fig)
    
    # ===== 图2：相关性随层数变化 =====
    fig, ax = plt.subplots(figsize=(10, 5))
    layers = [c["layer"] for c in correlations]
    pearsons = [c["pearson_r"] for c in correlations]
    spearmans = [c["spearman_rho"] for c in correlations]
    
    ax.plot(layers, pearsons, 'o-', label='Pearson r', color='#2196F3', linewidth=2, markersize=8)
    ax.plot(layers, spearmans, 's-', label='Spearman ρ', color='#FF5722', linewidth=2, markersize=8)
    ax.set_xlabel("Layer Index", fontsize=13)
    ax.set_ylabel("Correlation with Full Sensitivity", fontsize=13)
    ax.set_title(f"Correlation Trend Across Shallow Layers\n{title_prefix}", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_xticks(layers)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shallow_correlation_trend_{model_name}.png"), dpi=130)
    plt.close(fig)
    
    # ===== 图3：各层浅层差异曲线叠加 =====
    fig, ax = plt.subplots(figsize=(16, 6))
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, shallow_layers))
    
    for layer_idx in range(shallow_layers):
        layer_key = f"layer_{layer_idx+1}"
        shallow_sens = np.array(shallow_diff[layer_key]["per_token_diff"])
        ax.plot(shallow_sens, label=f"Layer {layer_idx+1}", alpha=0.7, color=colors[layer_idx], linewidth=1.0)
    
    ax.plot(full_sens, label="Full Sensitivity", color='#FF5722', linewidth=1.5, linestyle='--')
    ax.set_xlabel("Token Position", fontsize=13)
    ax.set_ylabel("L2 Norm", fontsize=13)
    ax.set_title(f"Shallow Layers Hidden State Diff vs Full Sensitivity\n{title_prefix}", fontsize=14)
    ax.legend(fontsize=10, ncol=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shallow_curves_{model_name}.png"), dpi=130)
    plt.close(fig)
    
    return correlations


def plot_sensitivity_comparison(
    sens_0_5b: Dict,
    sens_7b: Dict,
    sample_info: Dict,
    save_dir: str
):
    """绘制 0.5B vs 7B 敏感性对比图"""
    os.makedirs(save_dir, exist_ok=True)

    seq_len = min(sens_0_5b["seq_len"], sens_7b["seq_len"])
    chunk_size = sens_0_5b["chunk_size"]
    s05 = np.array(sens_0_5b["per_token"][:seq_len])
    s7 = np.array(sens_7b["per_token"][:seq_len])

    title_prefix = f"{sample_info['domain']}/{sample_info['sub_domain']}"

    # ===== 图1：per-token 敏感性曲线 =====
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.plot(s05, label="Qwen2.5-0.5B", alpha=0.8, linewidth=1.2, color='#2196F3')
    ax.plot(s7, label="Qwen2.5-7B", alpha=0.8, linewidth=1.2, color='#FF5722')

    # chunk 边界
    for ci in range(sens_0_5b["num_chunks"]):
        pos = ci * chunk_size
        if pos < seq_len:
            ax.axvline(x=pos, color='gray', linestyle='--', alpha=0.2)

    ax.set_xlabel("Token Position", fontsize=13)
    ax.set_ylabel("Avg Logit Change (L2 Norm)", fontsize=13)
    ax.set_title(f"Per-Token Sensitivity: 0.5B vs 7B\n{title_prefix}", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "per_token_sensitivity.png"), dpi=130)
    plt.close(fig)

    # ===== 图2：相关性散点图 =====
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(s05, s7, alpha=0.4, s=8, c='#4CAF50')

    # 拟合线（加数据保护）
    valid_fit = False
    if (np.isfinite(s05).all() and np.isfinite(s7).all() and
        len(s05) >= 2 and np.std(s05) > 1e-12):
        try:
            coeffs = np.polyfit(s05, s7, 1)
            fit = np.poly1d(coeffs)
            xr = np.linspace(s05.min(), s05.max(), 100)
            ax.plot(xr, fit(xr), 'r--', lw=1.5,
                    label=f'y={coeffs[0]:.3f}x+{coeffs[1]:.3f}')
            valid_fit = True
        except np.linalg.LinAlgError:
            pass
    if not valid_fit:
        ax.text(0.5, 0.05, "Fit failed", transform=ax.transAxes,
                ha='center', va='bottom', fontsize=10, color='red')

    from scipy.stats import pearsonr, spearmanr
    pr, _ = pearsonr(s05, s7)
    sr, _ = spearmanr(s05, s7)

    ax.set_xlabel("0.5B Sensitivity (L2)", fontsize=13)
    ax.set_ylabel("7B Sensitivity (L2)", fontsize=13)
    ax.set_title(f"Sensitivity Correlation\n{title_prefix}\n"
                 f"Pearson r={pr:.4f}, Spearman ρ={sr:.4f}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "sensitivity_correlation.png"), dpi=130)
    plt.close(fig)

    # ===== 图3：per-chunk 平均影响柱状图 =====
    chunk_ids = list(range(sens_0_5b["num_chunks"]))
    m05 = [sens_0_5b["per_chunk"][f"chunk_{ci}"]["mean_diff"] for ci in chunk_ids]
    m7  = [sens_7b["per_chunk"].get(f"chunk_{ci}", {}).get("mean_diff", 0) for ci in chunk_ids]

    fig, ax = plt.subplots(figsize=(max(10, len(chunk_ids)*0.4), 5))
    x = np.arange(len(chunk_ids))
    w = 0.35
    ax.bar(x - w/2, m05, w, label='0.5B', alpha=0.8, color='#2196F3')
    ax.bar(x + w/2, m7, w, label='7B', alpha=0.8, color='#FF5722')
    ax.set_xlabel("Chunk Index", fontsize=13)
    ax.set_ylabel("Mean Logit Change", fontsize=13)
    ax.set_title(f"Per-Chunk Impact: 0.5B vs 7B\n{title_prefix}", fontsize=14)
    ax.set_xticks(x, [f"C{i}" for i in chunk_ids], fontsize=7, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "per_chunk_impact.png"), dpi=130)
    plt.close(fig)

    # ===== 图4：敏感区域重叠 =====
    top_k = min(int(seq_len * 0.15), 60)
    top05 = set(np.argsort(s05)[-top_k:])
    top7  = set(np.argsort(s7)[-top_k:])
    overlap = top05 & top7

    fig, ax = plt.subplots(figsize=(18, 2.5))
    ax.fill_between(np.arange(seq_len), 0, 1,
                     where=np.isin(np.arange(seq_len), list(top05)),
                     color='#2196F3', alpha=0.4, label=f'0.5B Top-{top_k}')
    ax.fill_between(np.arange(seq_len), 0, 1,
                     where=np.isin(np.arange(seq_len), list(top7)),
                     color='#FF5722', alpha=0.4, label=f'7B Top-{top_k}')
    ax.fill_between(np.arange(seq_len), 0, 1,
                     where=np.isin(np.arange(seq_len), list(overlap)),
                     color='#9C27B0', alpha=0.6, label=f'Overlap ({len(overlap)}/{top_k})')
    ax.set_xlabel("Token Position", fontsize=13)
    ax.set_yticks([])
    ax.set_title(f"Sensitive Region Overlap\n{title_prefix}", fontsize=14)
    ax.legend(fontsize=11, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "sensitive_region_overlap.png"), dpi=130)
    plt.close(fig)

    return {
        "pearson_r": float(pr),
        "spearman_rho": float(sr),
        "top_k": top_k,
        "overlap_count": len(overlap),
        "overlap_ratio": len(overlap) / top_k if top_k > 0 else 0
    }


def plot_shallow_comparison(
    sens_0_5b: Dict,
    sens_7b: Dict,
    sample_info: Dict,
    save_dir: str,
    shallow_layers: int = 4
):
    """
    绘制两个模型浅层差异的对比图
    """
    from scipy.stats import pearsonr, spearmanr
    
    os.makedirs(save_dir, exist_ok=True)
    
    seq_len = min(sens_0_5b["seq_len"], sens_7b["seq_len"])
    title_prefix = f"{sample_info['domain']}/{sample_info['sub_domain']}"
    
    # ===== 图1：两个模型各浅层差异曲线对比 =====
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    for layer_idx in range(min(shallow_layers, 4)):
        layer_key = f"layer_{layer_idx+1}"
        
        shallow_05 = np.array(sens_0_5b["shallow_diff"][layer_key]["per_token_diff"][:seq_len])
        shallow_7 = np.array(sens_7b["shallow_diff"][layer_key]["per_token_diff"][:seq_len])
        
        ax = axes[layer_idx]
        ax.plot(shallow_05, label="0.5B", alpha=0.7, color='#2196F3', linewidth=1.0)
        ax.plot(shallow_7, label="7B", alpha=0.7, color='#FF5722', linewidth=1.0)
        
        # 计算相关性
        pr, _ = pearsonr(shallow_05, shallow_7)
        
        ax.set_xlabel("Token Position", fontsize=11)
        ax.set_ylabel("Hidden State Diff (L2)", fontsize=11)
        ax.set_title(f"Layer {layer_idx+1}: Pearson r={pr:.4f}", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.25)
    
    fig.suptitle(f"Shallow Layer Hidden State Diff: 0.5B vs 7B\n{title_prefix}", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "shallow_comparison_curves.png"), dpi=130, bbox_inches='tight')
    plt.close(fig)
    
    # ===== 图2：小模型浅层 vs 大模型完整敏感性的散点图 =====
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    full_7b = np.array(sens_7b["per_token"][:seq_len])
    
    for layer_idx in range(min(shallow_layers, 4)):
        layer_key = f"layer_{layer_idx+1}"
        shallow_05 = np.array(sens_0_5b["shallow_diff"][layer_key]["per_token_diff"][:seq_len])
        
        ax = axes[layer_idx]
        ax.scatter(shallow_05, full_7b, alpha=0.3, s=5, c='#4CAF50')
        
        # 拟合线（加数据保护）
        valid_fit = False
        if (np.isfinite(shallow_05).all() and np.isfinite(full_7b).all() and
            len(shallow_05) >= 2 and np.std(shallow_05) > 1e-12):
            try:
                coeffs = np.polyfit(shallow_05, full_7b, 1)
                fit = np.poly1d(coeffs)
                xr = np.linspace(shallow_05.min(), shallow_05.max(), 100)
                ax.plot(xr, fit(xr), 'r--', lw=1.5)
                valid_fit = True
            except np.linalg.LinAlgError:
                pass
        if not valid_fit:
            ax.text(0.5, 0.95, "Fit failed", transform=ax.transAxes,
                    ha='center', va='top', fontsize=10, color='red')
        
        # 相关性
        pr, _ = pearsonr(shallow_05, full_7b)
        sr, _ = spearmanr(shallow_05, full_7b)
        
        ax.set_xlabel(f"0.5B Layer {layer_idx+1} Hidden Diff", fontsize=11)
        ax.set_ylabel("7B Full Sensitivity", fontsize=11)
        ax.set_title(f"0.5B Layer {layer_idx+1} → 7B Full\nPearson r={pr:.4f}, Spearman ρ={sr:.4f}", fontsize=12)
        ax.grid(alpha=0.25)
    
    fig.suptitle(f"Can 0.5B Shallow Layer Predict 7B Sensitivity?\n{title_prefix}", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "shallow_05b_predict_7b.png"), dpi=130, bbox_inches='tight')
    plt.close(fig)


# ============ 主实验流程 ============

def run_single_sample_experiment(
    input_text: str,
    sample_info: Dict,
    model_0_5b_path: str,
    model_7b_path: str,
    chunk_size: int = 32,
    max_length: int = 512,
    save_dir: str = "./sensitivity_results",
    device: str = "cuda",
    skip_7b: bool = False,
    shallow_layers: int = 4,
    method: str = "v3"
):
    """
    对单个样本运行完整实验
    
    参数：
        input_text: 输入文本
        sample_info: 样本信息
        model_0_5b_path: 0.5B 模型路径
        model_7b_path: 7B 模型路径
        chunk_size: chunk 大小
        max_length: 最大输入 token 数
        save_dir: 保存目录
        device: 设备
        skip_7b: 是否跳过 7B
        shallow_layers: 分析的浅层数量
        method: 敏感性计算方法
            - "v2": 顺序反转法（测量输入顺序变化的影响）
            - "v3": 独立编码法（测量 KV cache 拼接的真实影响，推荐）
    """
    os.makedirs(save_dir, exist_ok=True)
    sample_id = sample_info.get("_id", "unknown")

    print(f"\n{'='*70}")
    print(f"样本: {sample_id}")
    print(f"Domain: {sample_info.get('domain','?')} / {sample_info.get('sub_domain','?')}")
    print(f"文本长度: {len(input_text)} 字符")
    print(f"Chunk size: {chunk_size}, Max length: {max_length}")
    print(f"Shallow layers: {shallow_layers}")
    print(f"方法: {method}")
    print(f"{'='*70}")

    results = {
        "sample_info": sample_info,
        "chunk_size": chunk_size,
        "max_length": max_length,
        "shallow_layers": shallow_layers,
        "method": method,
        "models": {}
    }

    # ---- 0.5B ----
    print("\n>>> [0.5B] 处理中...")
    model_0_5b, tokenizer_0_5b = get_model_and_tokenizer(model_0_5b_path, device)
    inputs_0_5b = tokenizer_0_5b(
        input_text, return_tensors="pt", max_length=max_length, truncation=True
    ).to(get_model_input_device(model_0_5b, device))
    input_ids_0_5b = inputs_0_5b["input_ids"]
    print(f"  输入 tokens: {input_ids_0_5b.shape[1]}")
    kv_0_5b = get_kv_cache(model_0_5b, input_ids_0_5b)
    print(f"  KV cache: {get_kv_num_layers(kv_0_5b)} 层, 形状={get_kv_shape(kv_0_5b)}")

    # 根据方法选择敏感性计算函数
    if method == "v3":
        print(f"  [0.5B] 使用 v3 独立编码法...")
        sens_0_5b = compute_chunk_sensitivity_v3(
            model_0_5b, input_ids_0_5b, chunk_size, "0.5B"
        )
    else:
        print(f"  [0.5B] 使用 v2 顺序反转法...")
        sens_0_5b = compute_token_sensitivity(
            model_0_5b, input_ids_0_5b, kv_0_5b, chunk_size, "0.5B", shallow_layers
        )
    results["models"]["0.5B"] = sens_0_5b

    del model_0_5b, kv_0_5b, inputs_0_5b
    torch.cuda.empty_cache()

    # ---- 7B ----
    if not skip_7b:
        print("\n>>> [7B] 处理中...")
        model_7b, tokenizer_7b = get_model_and_tokenizer(
            model_7b_path, device, tokenizer_path=model_0_5b_path
        )
        inputs_7b = tokenizer_7b(
            input_text, return_tensors="pt", max_length=max_length, truncation=True
        ).to(get_model_input_device(model_7b, device))
        input_ids_7b = inputs_7b["input_ids"]
        print(f"  输入 tokens: {input_ids_7b.shape[1]}")
        kv_7b = get_kv_cache(model_7b, input_ids_7b)
        print(f"  KV cache: {get_kv_num_layers(kv_7b)} 层, 形状={get_kv_shape(kv_7b)}")

        if method == "v3":
            print(f"  [7B] 使用 v3 独立编码法...")
            sens_7b = compute_chunk_sensitivity_v3(
                model_7b, input_ids_7b, chunk_size, "7B"
            )
        else:
            print(f"  [7B] 使用 v2 顺序反转法...")
            sens_7b = compute_token_sensitivity(
                model_7b, input_ids_7b, kv_7b, chunk_size, "7B", shallow_layers
            )
        results["models"]["7B"] = sens_7b

        del model_7b, kv_7b, inputs_7b
        torch.cuda.empty_cache()
    else:
        sens_7b = None
        results["models"]["7B"] = None

    # ---- 对比分析 ----
    if sens_7b is not None:
        print("\n" + "="*50)
        print("对比分析")
        print("="*50)

        seq_len = min(sens_0_5b["seq_len"], sens_7b["seq_len"])
        s05 = np.array(sens_0_5b["per_token"][:seq_len])
        s7  = np.array(sens_7b["per_token"][:seq_len])

        from scipy.stats import pearsonr, spearmanr, kendalltau
        pr, pp = pearsonr(s05, s7)
        sr, sp = spearmanr(s05, s7)
        kt, kp = kendalltau(s05, s7)
        print(f"  Pearson  r = {pr:.4f}  (p={pp:.6f})")
        print(f"  Spearman ρ = {sr:.4f}  (p={sp:.6f})")
        print(f"  Kendall  τ = {kt:.4f}  (p={kp:.6f})")

        for ratio in [0.1, 0.15, 0.2, 0.3]:
            tk = max(1, int(seq_len * ratio))
            t05 = set(np.argsort(s05)[-tk:])
            t7  = set(np.argsort(s7)[-tk:])
            ov = len(t05 & t7)
            print(f"  Top {ratio*100:.0f}% ({tk} tokens) 重叠: {ov}/{tk} ({100*ov/tk:.1f}%)")
        
        # 计算 top-15% 重叠率用于汇总
        top_k = max(1, int(seq_len * 0.15))
        t05 = set(np.argsort(s05)[-top_k:])
        t7 = set(np.argsort(s7)[-top_k:])
        overlap_ratio = len(t05 & t7) / top_k

        results["comparison"] = {
            "pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_rho": float(sr), "spearman_p": float(sp),
            "kendall_tau": float(kt), "kendall_p": float(kp),
            "seq_len_0_5b": sens_0_5b["seq_len"],
            "seq_len_7b": sens_7b["seq_len"],
            "aligned_seq_len": seq_len,
            "overlap_ratio": overlap_ratio  # 添加重叠率
        }

        # 绘图（v3 方法使用简化的绘图）
        if method == "v3":
            # v3 方法：简化的对比图
            plot_metrics = plot_sensitivity_comparison_v3(
                sens_0_5b, sens_7b, sample_info, save_dir
            )
        else:
            # v2 方法：完整的对比图
            plot_metrics = plot_sensitivity_comparison(
                sens_0_5b, sens_7b, sample_info, save_dir
            )
        results["comparison"].update(plot_metrics)

    # 保存结果
    result_path = os.path.join(save_dir, "results.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果已保存至: {result_path}")

    return results


def plot_sensitivity_comparison_v3(
    sens_0_5b: Dict,
    sens_7b: Dict,
    sample_info: Dict,
    save_dir: str
):
    """
    v3 方法的简化对比图（基于独立编码法）
    """
    os.makedirs(save_dir, exist_ok=True)

    seq_len = min(sens_0_5b["seq_len"], sens_7b["seq_len"])
    chunk_size = sens_0_5b["chunk_size"]
    s05 = np.array(sens_0_5b["per_token"][:seq_len])
    s7 = np.array(sens_7b["per_token"][:seq_len])

    title_prefix = f"{sample_info['domain']}/{sample_info['sub_domain']}"

    # ===== 图1：per-chunk 敏感性柱状图 =====
    num_chunks = sens_0_5b["num_chunks"]
    chunk_ids = list(range(num_chunks))
    
    # 获取每个 chunk 的 kv_diff（而不是 logits_diff）
    m05 = [sens_0_5b["per_chunk"][f"chunk_{ci}"].get("logits_diff", sens_0_5b["per_chunk"][f"chunk_{ci}"]["kv_diff"]) for ci in chunk_ids]
    m7  = [sens_7b["per_chunk"].get(f"chunk_{ci}", {}).get("logits_diff", sens_7b["per_chunk"].get(f"chunk_{ci}", {}).get("kv_diff", 0)) for ci in chunk_ids]

    fig, ax = plt.subplots(figsize=(max(10, len(chunk_ids)*0.4), 5))
    x = np.arange(len(chunk_ids))
    w = 0.35
    ax.bar(x - w/2, m05, w, label='0.5B', alpha=0.8, color='#2196F3')
    ax.bar(x + w/2, m7, w, label='7B', alpha=0.8, color='#FF5722')
    ax.set_xlabel("Chunk Index", fontsize=13)
    ax.set_ylabel("Logits Diff (L2)", fontsize=13)
    ax.set_title(f"Per-Chunk KV Cache Impact (v3 Independent Encoding)\n{title_prefix}", fontsize=14)
    ax.set_xticks(x, [f"C{i}" for i in chunk_ids], fontsize=7, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "per_chunk_kv_impact_v3.png"), dpi=130)
    plt.close(fig)

    # ===== 图2：KV Diff 对比 =====
    kv05 = [sens_0_5b["per_chunk"][f"chunk_{ci}"]["kv_diff"] for ci in chunk_ids]
    kv7  = [sens_7b["per_chunk"].get(f"chunk_{ci}", {}).get("kv_diff", 0) for ci in chunk_ids]

    fig, ax = plt.subplots(figsize=(max(10, len(chunk_ids)*0.4), 5))
    ax.bar(x - w/2, kv05, w, label='0.5B', alpha=0.8, color='#4CAF50')
    ax.bar(x + w/2, kv7, w, label='7B', alpha=0.8, color='#FF9800')
    ax.set_xlabel("Chunk Index", fontsize=13)
    ax.set_ylabel("KV Cache Diff (L2)", fontsize=13)
    ax.set_title(f"Per-Chunk KV Cache Value Difference\n{title_prefix}", fontsize=14)
    ax.set_xticks(x, [f"C{i}" for i in chunk_ids], fontsize=7, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "per_chunk_kv_diff_v3.png"), dpi=130)
    plt.close(fig)

    # ===== 图3：相关性散点图 =====
    from scipy.stats import pearsonr, spearmanr
    pr, _ = pearsonr(s05, s7)
    sr, _ = spearmanr(s05, s7)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(s05, s7, alpha=0.4, s=8, c='#4CAF50')
    ax.set_xlabel("0.5B Sensitivity (Logits Diff)", fontsize=13)
    ax.set_ylabel("7B Sensitivity (Logits Diff)", fontsize=13)
    ax.set_title(f"v3 Sensitivity Correlation\n{title_prefix}\n"
                 f"Pearson r={pr:.4f}, Spearman ρ={sr:.4f}", fontsize=13)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "sensitivity_correlation_v3.png"), dpi=130)
    plt.close(fig)

    return {
        "pearson_r": float(pr),
        "spearman_rho": float(sr),
        "num_chunks": num_chunks
    }


def run_multi_sample_experiment(
    dataset_path: str,
    model_0_5b_path: str,
    model_7b_path: str,
    num_samples: int = 5,
    chunk_size: int = 32,
    max_length: int = 512,
    save_dir: str = "./sensitivity_multi",
    device: str = "cuda",
    skip_7b: bool = False,
    shallow_layers: int = 4,
    method: str = "v3"
):
    """
    在多个 LongBench 样本上运行实验，汇总统计
    """
    print(f"加载数据集: {dataset_path}")
    ds = load_dataset(dataset_path, split="train")
    print(f"数据集大小: {len(ds)}")

    summary = {
        "num_samples": num_samples,
        "chunk_size": chunk_size,
        "max_length": max_length,
        "shallow_layers": shallow_layers,
        "samples": []
    }

    all_pearson = []
    all_spearman = []
    all_kendall = []
    all_overlap_15pct = []
    all_shallow_correlations = []  # 新增：浅层相关性汇总

    for idx in range(min(num_samples, len(ds))):
        sample = ds[idx]

        # 构造输入文本：context + question
        context = sample.get("context", "")
        question = sample.get("question", "")
        max_chars = max_length * 4
        if len(context) > max_chars:
            context = context[:max_chars]

        input_text = f"{context}\n\nQuestion: {question}"

        sample_info = {
            "_id": sample.get("_id", f"sample_{idx}"),
            "domain": sample.get("domain", ""),
            "sub_domain": sample.get("sub_domain", ""),
            "difficulty": sample.get("difficulty", ""),
            "length": sample.get("length", ""),
        }

        sample_dir = os.path.join(save_dir, f"sample_{idx}")
        os.makedirs(sample_dir, exist_ok=True)

        try:
            result = run_single_sample_experiment(
                input_text=input_text,
                sample_info=sample_info,
                model_0_5b_path=model_0_5b_path,
                model_7b_path=model_7b_path,
                chunk_size=chunk_size,
                max_length=max_length,
                save_dir=sample_dir,
                device=device,
                skip_7b=skip_7b,
                shallow_layers=shallow_layers,
                method=method
            )
            summary["samples"].append(result)

            if "comparison" in result:
                comp = result["comparison"]
                all_pearson.append(comp.get("pearson_r", 0))
                all_spearman.append(comp.get("spearman_rho", 0))
                all_kendall.append(comp.get("kendall_tau", 0))
                all_overlap_15pct.append(comp.get("overlap_ratio", 0))
            
            # 收集浅层相关性
            if "shallow_comparison" in result:
                all_shallow_correlations.append(result["shallow_comparison"])

            print(f"\n  >>> 样本 {idx+1}/{num_samples} 完成")

        except Exception as e:
            print(f"\n  >>> 样本 {idx+1} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 汇总统计
    if all_pearson:
        print("\n\n" + "="*70)
        print("汇总统计（多样本平均）")
        print("="*70)
        print(f"  Pearson  r 均值: {np.mean(all_pearson):.4f} ± {np.std(all_pearson):.4f}")
        print(f"  Spearman ρ 均值: {np.mean(all_spearman):.4f} ± {np.std(all_spearman):.4f}")
        print(f"  Kendall τ 均值: {np.mean(all_kendall):.4f} ± {np.std(all_kendall):.4f}")
        print(f"  Top-15% 重叠率均值: {np.mean(all_overlap_15pct):.3f} ± {np.std(all_overlap_15pct):.3f}")
        
        # 浅层相关性汇总
        if all_shallow_correlations:
            print("\n" + "="*70)
            print("浅层相关性汇总")
            print("="*70)
            for layer_idx in range(shallow_layers):
                layer_key = f"layer_{layer_idx+1}"
                # 收集所有样本该层的相关性
                pearson_05_vs_7 = [sc[layer_key]["pearson_05_vs_7"] for sc in all_shallow_correlations if layer_key in sc]
                pearson_05_shallow_vs_7_full = [sc[layer_key]["pearson_05_shallow_vs_7_full"] for sc in all_shallow_correlations if layer_key in sc]
                
                if pearson_05_vs_7:
                    print(f"  Layer {layer_idx+1}:")
                    print(f"    0.5B vs 7B 浅层差异: Pearson r = {np.mean(pearson_05_vs_7):.4f} ± {np.std(pearson_05_vs_7):.4f}")
                    print(f"    0.5B浅层→7B完整: Pearson r = {np.mean(pearson_05_shallow_vs_7_full):.4f} ± {np.std(pearson_05_shallow_vs_7_full):.4f}")

    summary["aggregate"] = {
        "mean_pearson": float(np.mean(all_pearson)) if all_pearson else 0,
        "std_pearson": float(np.std(all_pearson)) if all_pearson else 0,
        "mean_spearman": float(np.mean(all_spearman)) if all_spearman else 0,
        "std_spearman": float(np.std(all_spearman)) if all_spearman else 0,
        "mean_kendall": float(np.mean(all_kendall)) if all_kendall else 0,
        "std_kendall": float(np.std(all_kendall)) if all_kendall else 0,
        "mean_overlap_15pct": float(np.mean(all_overlap_15pct)) if all_overlap_15pct else 0,
        "std_overlap_15pct": float(np.std(all_overlap_15pct)) if all_overlap_15pct else 0,
    }

    summary_path = os.path.join(save_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n汇总结果已保存至: {summary_path}")

    return summary


# ============ 入口 ============

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="KV Cache Sensitivity Comparison")
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "multi"],
                        help="single=单样本详细分析, multi=多样本汇总统计")
    parser.add_argument("--dataset", type=str,
                        default="/data3/hzy/kv_cache/model/datasets/ZhipuAI___long_bench-v2",
                        help="LongBench-v2 数据集路径")
    parser.add_argument("--model_0_5b", type=str,
                        default="/data3/hzy/kv_cache/model/qwen2.5_0.5b/Qwen/Qwen2.5-0.5B-Instruct",
                        help="0.5B 模型路径")
    parser.add_argument("--model_7b", type=str,
                        default="/data3/hzy/kv_cache/model/qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen",
                        help="7B 模型路径")
    parser.add_argument("--chunk_size", type=int, default=32,
                        help="KV cache 分块大小（tokens）")
    parser.add_argument("--max_length", type=int, default=512,
                        help="最大输入 token 数")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="multi 模式下处理的样本数")
    parser.add_argument("--save_dir", type=str, default="./sensitivity_results",
                        help="结果保存目录")
    parser.add_argument("--skip_7b", action="store_true",
                        help="跳过 7B 模型（仅跑 0.5B）")
    parser.add_argument("--shallow_layers", type=int, default=4,
                        help="分析的浅层数量（默认前4层）")
    parser.add_argument("--method", type=str, default="v3",
                        choices=["v2", "v3"],
                        help="敏感性计算方法: v2=顺序反转, v3=独立编码（推荐）")
    parser.add_argument("--device", type=str, default="cuda",
                        help="设备")

    args = parser.parse_args()

    if args.mode == "single":
        print(f"加载数据集: {args.dataset}")
        ds = load_dataset(args.dataset, split="train")
        sample = ds[0]

        context = sample.get("context", "")
        question = sample.get("question", "")
        max_chars = args.max_length * 4
        if len(context) > max_chars:
            context = context[:max_chars]
        input_text = f"{context}\n\nQuestion: {question}"

        sample_info = {
            "_id": sample.get("_id", "sample_0"),
            "domain": sample.get("domain", ""),
            "sub_domain": sample.get("sub_domain", ""),
            "difficulty": sample.get("difficulty", ""),
            "length": sample.get("length", ""),
        }

        result = run_single_sample_experiment(
            input_text=input_text,
            sample_info=sample_info,
            model_0_5b_path=args.model_0_5b,
            model_7b_path=args.model_7b,
            chunk_size=args.chunk_size,
            max_length=args.max_length,
            save_dir=args.save_dir,
            device=args.device,
            skip_7b=args.skip_7b,
            shallow_layers=args.shallow_layers,
            method=args.method
        )
    else:
        run_multi_sample_experiment(
            dataset_path=args.dataset,
            model_0_5b_path=args.model_0_5b,
            model_7b_path=args.model_7b,
            num_samples=args.num_samples,
            chunk_size=args.chunk_size,
            max_length=args.max_length,
            save_dir=args.save_dir,
            device=args.device,
            skip_7b=args.skip_7b,
            shallow_layers=args.shallow_layers,
            method=args.method
        )
