#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化版KV Cache实验示例
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np


def simple_kv_cache_experiment():
    """简化版KV cache实验"""
    
    # 1. 加载模型
    print("加载模型...")
    model_path = "./qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen/Qwen2___5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    
    # 2. 准备输入
    text = "Transformers have revolutionized natural language processing. The attention mechanism is key."
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    
    print(f"\n输入文本: {text}")
    print(f"输入长度: {input_ids.shape[1]} tokens")
    
    # 3. Prefill - 获取KV cache
    print("\n执行 Prefill...")
    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=True, return_dict=True)
    
    past_key_values = outputs.past_key_values
    print(f"KV Cache层数: {len(past_key_values)}")
    print(f"KV Cache形状: Key={past_key_values[0][0].shape}, Value={past_key_values[0][1].shape}")
    
    # 4. 分割成块
    chunk_size = 4
    seq_len = past_key_values[0][0].shape[2]
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    
    print(f"\n分割成 {num_chunks} 个块 (块大小: {chunk_size})")
    
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, seq_len)
        
        chunk = []
        for layer_kv in past_key_values:
            key, value = layer_kv
            chunk.append((key[:, :, start:end, :], value[:, :, start:end, :]))
        chunks.append(tuple(chunk))
    
    # 5. 打乱块顺序
    indices = list(range(len(chunks)))
    np.random.shuffle(indices)
    print(f"\n打乱顺序: {indices}")
    
    shuffled_chunks = [chunks[i] for i in indices]
    
    # 6. 合并块
    merged_kv = []
    for layer_idx in range(len(past_key_values)):
        keys = [chunk[layer_idx][0] for chunk in shuffled_chunks]
        values = [chunk[layer_idx][1] for chunk in shuffled_chunks]
        merged_kv.append((torch.cat(keys, dim=2), torch.cat(values, dim=2)))
    
    shuffled_past_key_values = tuple(merged_kv)
    
    # 7. 使用原始KV cache生成
    print("\n使用原始KV cache生成...")
    with torch.no_grad():
        original_output = model.generate(
            input_ids=input_ids,
            past_key_values=past_key_values,
            max_new_tokens=20,
            do_sample=False
        )
    original_text = tokenizer.decode(original_output[0], skip_special_tokens=True)
    
    # 8. 使用打乱后的KV cache生成
    print("使用打乱后的KV cache生成...")
    with torch.no_grad():
        shuffled_output = model.generate(
            input_ids=input_ids[:, -1:],  # 只用最后一个token
            past_key_values=shuffled_past_key_values,
            max_new_tokens=20,
            do_sample=False
        )
    shuffled_text = tokenizer.decode(shuffled_output[0], skip_special_tokens=True)
    
    # 9. 比对结果
    print("\n" + "="*50)
    print("结果比对")
    print("="*50)
    print(f"\n原始输出:\n{original_text}")
    print(f"\n打乱后输出:\n{shuffled_text}")
    
    # 保存KV cache
    save_path = "./kv_cache_example.pt"
    torch.save({
        "original_kv": [(k.cpu(), v.cpu()) for k, v in past_key_values],
        "shuffled_kv": [(k.cpu(), v.cpu()) for k, v in shuffled_past_key_values],
        "shuffle_indices": indices
    }, save_path)
    print(f"\nKV Cache已保存至: {save_path}")


if __name__ == "__main__":
    simple_kv_cache_experiment()
