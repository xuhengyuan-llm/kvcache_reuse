#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KV Cache Prefill实验：对Qwen2.5-7B进行prefill，保存KV cache，打乱块顺序，比对结果
"""

import os
import torch
import json
import numpy as np
from typing import List, Dict, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from modelscope.msdatasets import MsDataset
import matplotlib.pyplot as plt
from collections import OrderedDict


class KVCacheExperiment:
    """KV Cache实验类"""
    
    def __init__(
        self,
        model_path: str = "./qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen/Qwen2___5-7B-Instruct",
        device: str = "cuda",
        cache_dir: str = "./kv_cache_storage"
    ):
        """
        初始化实验环境
        
        Args:
            model_path: 模型路径
            device: 设备类型
            cache_dir: KV cache存储目录
        """
        self.model_path = model_path
        self.device = device
        self.cache_dir = cache_dir
        
        # 创建存储目录
        os.makedirs(cache_dir, exist_ok=True)
        
        # 加载模型和tokenizer
        print("加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()
        
        print(f"模型加载完成，设备: {self.device}")
    
    def load_dataset(self, dataset_name: str = "ZhipuAI/LongBench-v2", split: str = "train"):
        """
        加载LongBench数据集
        
        Args:
            dataset_name: 数据集名称
            split: 数据集分割
        
        Returns:
            dataset: 数据集对象
        """
        print(f"加载数据集: {dataset_name}")
        dataset = MsDataset.load(
            dataset_name=dataset_name,
            split=split,
            cache_dir="./datasets"
        )
        print(f"数据集大小: {len(dataset)}")
        return dataset
    
    def prepare_input(self, text: str, max_length: int = 2048) -> Dict:
        """
        准备输入数据
        
        Args:
            text: 输入文本
            max_length: 最大长度
        
        Returns:
            inputs: 编码后的输入
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        )
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def prefill_and_cache(self, text: str, save_name: str = None) -> Tuple[Dict, torch.Tensor]:
        """
        执行prefill并保存KV cache
        
        Args:
            text: 输入文本
            save_name: 保存文件名
        
        Returns:
            past_key_values: KV cache
            output: 模型输出
        """
        print(f"\n{'='*50}")
        print("执行 Prefill...")
        print(f"{'='*50}")
        
        # 准备输入
        inputs = self.prepare_input(text)
        input_ids = inputs["input_ids"]
        
        print(f"输入长度: {input_ids.shape[1]} tokens")
        
        # 执行forward pass，获取KV cache
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True
            )
        
        # 提取past_key_values
        past_key_values = outputs.past_key_values
        
        print(f"KV Cache层数: {len(past_key_values)}")
        if len(past_key_values) > 0:
            print(f"每层KV cache形状: Key={past_key_values[0][0].shape}, Value={past_key_values[0][1].shape}")
        
        # 保存KV cache
        if save_name:
            self.save_kv_cache(past_key_values, save_name)
        
        return past_key_values, outputs
    
    def save_kv_cache(self, past_key_values: Tuple, save_name: str):
        """
        保存KV cache到磁盘
        
        Args:
            past_key_values: KV cache
            save_name: 保存文件名
        """
        save_path = os.path.join(self.cache_dir, f"{save_name}.pt")
        
        # 转换为可序列化的格式
        kv_dict = {}
        for layer_idx, layer_kv in enumerate(past_key_values):
            key, value = layer_kv
            kv_dict[f"layer_{layer_idx}_key"] = key.cpu()
            kv_dict[f"layer_{layer_idx}_value"] = value.cpu()
        
        torch.save(kv_dict, save_path)
        print(f"KV Cache已保存至: {save_path}")
        
        # 保存元数据
        meta = {
            "num_layers": len(past_key_values),
            "save_name": save_name,
            "shapes": {
                f"layer_{idx}": {
                    "key": list(layer_kv[0].shape),
                    "value": list(layer_kv[1].shape)
                }
                for idx, layer_kv in enumerate(past_key_values)
            }
        }
        meta_path = os.path.join(self.cache_dir, f"{save_name}_meta.json")
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
    
    def load_kv_cache(self, save_name: str) -> Tuple:
        """
        从磁盘加载KV cache
        
        Args:
            save_name: 保存文件名
        
        Returns:
            past_key_values: KV cache
        """
        save_path = os.path.join(self.cache_dir, f"{save_name}.pt")
        kv_dict = torch.load(save_path)
        
        # 重建past_key_values结构
        num_layers = max([int(k.split('_')[1]) for k in kv_dict.keys() if 'key' in k]) + 1
        
        past_key_values = []
        for layer_idx in range(num_layers):
            key = kv_dict[f"layer_{layer_idx}_key"].to(self.device)
            value = kv_dict[f"layer_{layer_idx}_value"].to(self.device)
            past_key_values.append((key, value))
        
        print(f"KV Cache已从 {save_path} 加载")
        return tuple(past_key_values)
    
    def split_kv_cache_into_chunks(
        self, 
        past_key_values: Tuple, 
        chunk_size: int = 64
    ) -> List[Tuple]:
        """
        将KV cache分割成多个块
        
        Args:
            past_key_values: KV cache
            chunk_size: 每个块的大小
        
        Returns:
            chunks: 分割后的块列表
        """
        print(f"\n将KV cache分割成块，块大小: {chunk_size}")
        
        # 获取序列长度
        seq_len = past_key_values[0][0].shape[2]
        num_chunks = (seq_len + chunk_size - 1) // chunk_size
        
        print(f"序列长度: {seq_len}, 块数量: {num_chunks}")
        
        chunks = []
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = min((chunk_idx + 1) * chunk_size, seq_len)
            
            chunk_kv = []
            for layer_kv in past_key_values:
                key, value = layer_kv
                chunk_key = key[:, :, start:end, :]
                chunk_value = value[:, :, start:end, :]
                chunk_kv.append((chunk_key, chunk_value))
            
            chunks.append(tuple(chunk_kv))
        
        return chunks, num_chunks
    
    def shuffle_chunks(self, chunks: List[Tuple]) -> List[Tuple]:
        """
        打乱块的顺序
        
        Args:
            chunks: 块列表
        
        Returns:
            shuffled_chunks: 打乱后的块列表
        """
        print("\n打乱块顺序...")
        
        # 生成随机排列
        indices = list(range(len(chunks)))
        np.random.shuffle(indices)
        
        print(f"原始顺序: {list(range(len(chunks)))}")
        print(f"打乱后顺序: {indices}")
        
        # 按新顺序重组
        shuffled_chunks = [chunks[i] for i in indices]
        
        return shuffled_chunks, indices
    
    def merge_chunks(self, chunks: List[Tuple]) -> Tuple:
        """
        将多个块合并成完整的KV cache
        
        Args:
            chunks: 块列表
        
        Returns:
            past_key_values: 合并后的KV cache
        """
        print("\n合并块...")
        
        num_layers = len(chunks[0])
        merged_kv = []
        
        for layer_idx in range(num_layers):
            keys = [chunk[layer_idx][0] for chunk in chunks]
            values = [chunk[layer_idx][1] for chunk in chunks]
            
            merged_key = torch.cat(keys, dim=2)
            merged_value = torch.cat(values, dim=2)
            
            merged_kv.append((merged_key, merged_value))
        
        return tuple(merged_kv)
    
    def generate_with_kv_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values: Tuple,
        max_new_tokens: int = 50
    ) -> torch.Tensor:
        """
        使用KV cache进行生成
        
        Args:
            input_ids: 输入token ids
            past_key_values: KV cache
            max_new_tokens: 最大新生成token数
        
        Returns:
            generated_ids: 生成的token ids
        """
        print(f"\n使用KV cache生成，最大新token数: {max_new_tokens}")
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                past_key_values=past_key_values,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return outputs
    
    def compare_outputs(
        self,
        original_output: torch.Tensor,
        shuffled_output: torch.Tensor,
        original_text: str,
        shuffled_text: str
    ):
        """
        比对原始输出和打乱后的输出
        
        Args:
            original_output: 原始输出
            shuffled_output: 打乱后的输出
            original_text: 原始文本
            shuffled_text: 打乱后的文本
        """
        print(f"\n{'='*50}")
        print("结果比对")
        print(f"{'='*50}")
        
        print(f"\n原始输出文本:\n{original_text}")
        print(f"\n打乱后输出文本:\n{shuffled_text}")
        
        # 计算token级别的差异
        min_len = min(original_output.shape[1], shuffled_output.shape[1])
        matches = (original_output[:, :min_len] == shuffled_output[:, :min_len]).sum().item()
        total = min_len
        match_ratio = matches / total if total > 0 else 0
        
        print(f"\nToken匹配率: {match_ratio:.2%} ({matches}/{total})")
        
        return {
            "match_ratio": match_ratio,
            "matches": matches,
            "total": total,
            "original_length": original_output.shape[1],
            "shuffled_length": shuffled_output.shape[1]
        }
    
    def run_experiment(
        self,
        text: str,
        chunk_size: int = 64,
        max_new_tokens: int = 50,
        save_name: str = "experiment_1"
    ):
        """
        运行完整实验
        
        Args:
            text: 输入文本
            chunk_size: 块大小
            max_new_tokens: 最大新生成token数
            save_name: 保存名称
        """
        print(f"\n{'='*80}")
        print(f"开始实验: {save_name}")
        print(f"{'='*80}")
        
        # 1. Prefill并保存KV cache
        past_key_values, outputs = self.prefill_and_cache(text, save_name)
        
        # 2. 分割成块
        chunks, num_chunks = self.split_kv_cache_into_chunks(past_key_values, chunk_size)
        
        # 3. 打乱块顺序
        shuffled_chunks, shuffle_indices = self.shuffle_chunks(chunks)
        
        # 4. 合并打乱后的块
        shuffled_past_key_values = self.merge_chunks(shuffled_chunks)
        
        # 5. 使用原始KV cache生成
        inputs = self.prepare_input(text)
        original_outputs = self.generate_with_kv_cache(
            inputs["input_ids"],
            past_key_values,
            max_new_tokens
        )
        original_text = self.tokenizer.decode(original_outputs[0], skip_special_tokens=True)
        
        # 6. 使用打乱后的KV cache生成
        shuffled_outputs = self.generate_with_kv_cache(
            inputs["input_ids"][:, -1:],  # 只用最后一个token
            shuffled_past_key_values,
            max_new_tokens
        )
        shuffled_text = self.tokenizer.decode(shuffled_outputs[0], skip_special_tokens=True)
        
        # 7. 比对结果
        comparison = self.compare_outputs(
            original_outputs,
            shuffled_outputs,
            original_text,
            shuffled_text
        )
        
        # 8. 保存实验结果
        results = {
            "experiment_name": save_name,
            "chunk_size": chunk_size,
            "num_chunks": num_chunks,
            "shuffle_indices": shuffle_indices,
            "comparison": comparison
        }
        
        result_path = os.path.join(self.cache_dir, f"{save_name}_results.json")
        with open(result_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n实验结果已保存至: {result_path}")
        
        return results


def main():
    """主函数"""
    # 初始化实验
    experiment = KVCacheExperiment(
        model_path="./qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen/Qwen2___5-7B-Instruct",
        cache_dir="./kv_cache_storage"
    )
    
    # 加载数据集
    dataset = experiment.load_dataset()
    
    # 选择一个样本进行实验
    sample = dataset[0]
    text = sample.get('context', sample.get('input', ''))  # 根据实际数据集字段调整
    
    if not text:
        # 如果没有找到文本，使用一个示例文本
        text = """
        Transformers have become the dominant architecture for natural language processing tasks.
        The key innovation is the self-attention mechanism, which allows the model to weigh the
        importance of different parts of the input when making predictions. This enables better
        handling of long-range dependencies compared to previous architectures like RNNs and LSTMs.
        """
    
    print(f"使用文本长度: {len(text)} 字符")
    
    # 运行实验
    results = experiment.run_experiment(
        text=text,
        chunk_size=64,
        max_new_tokens=50,
        save_name="longbench_sample_1"
    )
    
    print(f"\n{'='*80}")
    print("实验完成!")
    print(f"{'='*80}")
    print(f"结果: {results}")


if __name__ == "__main__":
    main()
