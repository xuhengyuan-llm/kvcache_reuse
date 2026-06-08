#!/usr/bin/env python3
"""
AWQ (Activation-aware Weight Quantization) for Qwen2.5-7B-Instruct
使用 AutoAWQ 库进行真正的 AWQ 量化
"""

import os
import json
import logging
from typing import Optional

import torch
from transformers import AutoTokenizer
from awq import AutoAWQForCausalLM

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AWQQuantizer:
    """
    使用 AutoAWQ 库对 LLM 进行 AWQ 量化
    """
    
    def __init__(self, model_path: str, save_path: Optional[str] = None):
        """
        初始化 AWQ 量化器
        
        Args:
            model_path: 原始模型路径
            save_path: 量化后模型的保存路径（可选，默认在 model_path 上添加 -AWQ）
        """
        self.model_path = model_path
        self.save_path = save_path or model_path.rstrip('/') + '-AWQ'
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """加载模型和 tokenizer（使用 AutoAWQ）"""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            self.model = AutoAWQForCausalLM.from_pretrained(
                self.model_path,
                device_map="auto",
                trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
            
            logger.info("Model and tokenizer loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def quantize(
        self,
        w_bit: int = 4,
        q_group_size: int = 128,
        calib_samples: int = 128,
        calib_seq_len: int = 512,
    ):
        """
        执行 AWQ 量化（直接调用 AutoAWQ 的 quantize 方法）
        
        Args:
            w_bit: 量化位数（默认 4-bit）
            q_group_size: 分组量化的组大小（默认 128）
            calib_samples: 校准样本数量
            calib_seq_len: 校准序列长度
        """
        logger.info(
            f"Starting AWQ quantization: w_bit={w_bit}, "
            f"q_group_size={q_group_size}, calib_samples={calib_samples}"
        )
        
        quant_config = {
            "zero_point": True,
            "q_group_size": q_group_size,
            "w_bit": w_bit,
            "version": "GEMM",
        }
        
        # AutoAWQ 的 quantize 会自动收集校准数据并进行量化
        self.model.quantize(
            self.tokenizer,
            quant_config=quant_config,
            calib_data="pileval",
            calib_samples=calib_samples,
            calib_seq_len=calib_seq_len,
        )
        
        logger.info("AWQ quantization completed!")
        
    def save(self):
        """保存量化后的模型"""
        logger.info(f"Saving quantized model to {self.save_path}")
        self.model.save_quantized(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
        logger.info(f"Quantized model saved to {self.save_path}")
        
    def evaluate(self, test_texts):
        """
        评估量化后模型的生成效果
        
        Args:
            test_texts: 测试文本列表
            
        Returns:
            Dict: 评估结果
        """
        logger.info("Evaluating quantized model...")
        
        results = {}
        for i, text in enumerate(test_texts):
            try:
                inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                )
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                results[f"sample_{i}"] = {"input": text, "output": generated_text}
            except Exception as e:
                logger.warning(f"Error evaluating sample {i}: {e}")
                continue
        
        return results


def main():
    """Main function to run AWQ quantization using AutoAWQ."""
    
    # ============ 配置 ============
    model_path = "/data3/hzy/kv_cache/model/qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen/Qwen2___5-7B-Instruct"
    save_path = "/data3/hzy/kv_cache/model/qwen2.5_7b/quantized_models/Qwen2.5-7B-Instruct-AWQ"
    
    # AWQ 量化参数
    w_bit = 4                # 量化位数（4-bit）
    q_group_size = 128       # 分组大小
    calib_samples = 128      # 校准样本数
    
    # ============ 流程 ============
    # 1. 创建量化器
    quantizer = AWQQuantizer(model_path, save_path)
    
    # 2. 加载模型
    if not quantizer.load_model():
        logger.error("Failed to load model")
        return
    
    # 3. 执行 AWQ 量化
    quantizer.quantize(
        w_bit=w_bit,
        q_group_size=q_group_size,
        calib_samples=calib_samples,
    )
    
    # 4. 保存量化模型
    quantizer.save()
    
    # 5. 简单测试生成效果
    test_texts = [
        "The capital of France is",
        "Machine learning is a subset of",
        "The weather today is"
    ]
    
    results = quantizer.evaluate(test_texts)
    
    # 6. 打印结果
    print("\n" + "="*50)
    print("QUANTIZATION RESULTS")
    print("="*50)
    
    for sample_id, result in results.items():
        print(f"\n{sample_id}:")
        print(f"Input: {result['input']}")
        print(f"Output: {result['output']}")
    
    print(f"\nQuantized model saved to: {save_path}")


if __name__ == "__main__":
    main()