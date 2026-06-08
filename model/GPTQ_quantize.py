#!/usr/bin/env python3
"""
4-bit 量化脚本 — 对 Qwen2.5-7B-Instruct 进行量化
使用 bitsandbytes 4-bit 加载并保存模型
输出可独立使用的量化模型
"""

import os
import logging
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class ModelQuantizer:
    """
    使用 bitsandbytes 对模型进行 4-bit 量化并保存
    """

    def __init__(self, model_path: str, save_path: Optional[str] = None):
        self.model_path = model_path
        self.save_path = save_path or model_path.rstrip('/') + '-4bit'
        self.model = None
        self.tokenizer = None

    def quantize_and_save(
        self,
        load_in_4bit: bool = True,
        bnb_4bit_compute_dtype: torch.dtype = torch.float16,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_use_double_quant: bool = True,
    ):
        """
        加载模型并量化为 4-bit，然后保存

        Args:
            load_in_4bit: 是否使用 4-bit 量化
            bnb_4bit_compute_dtype: 计算 dtype
            bnb_4bit_quant_type: 量化类型 (nf4 或 fp4)
            bnb_4bit_use_double_quant: 是否使用双重量化
        """
        logger.info(f"Loading tokenizer from {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )

        # 配置 4-bit 量化
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        )

        logger.info(
            f"Loading model with 4-bit quantization: "
            f"quant_type={bnb_4bit_quant_type}, double_quant={bnb_4bit_use_double_quant}"
        )

        # 加载模型（自动量化为 4-bit）
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )

        logger.info("Model loaded with 4-bit quantization!")

        # 保存量化后的模型
        logger.info(f"Saving quantized model to {self.save_path}")
        os.makedirs(self.save_path, exist_ok=True)
        
        # 保存模型和 tokenizer
        self.model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
        
        logger.info(f"Quantized model saved to {self.save_path}")

    def evaluate(self, test_texts):
        """测试量化后模型的生成效果"""
        logger.info("Evaluating quantized model...")

        results = {}
        for i, text in enumerate(test_texts):
            try:
                inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=False,
                    )
                generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                results[f"sample_{i}"] = {"input": text, "output": generated}
                logger.info(f"Sample {i}: {generated[:80]}...")
            except Exception as e:
                logger.warning(f"Error evaluating sample {i}: {e}")

        return results


def main():
    model_path = "/data3/hzy/kv_cache/model/qwen2.5_7b/models/Qwen2.5-7B-Instruct/qwen/Qwen2___5-7B-Instruct"
    save_path = "/data3/hzy/kv_cache/model/qwen2.5_7b/quantized_models/Qwen2.5-7B-Instruct-4bit"

    # ============ 量化参数 ============
    load_in_4bit = True                    # 4-bit 量化
    bnb_4bit_quant_type = "nf4"            # 量化类型 (nf4 或 fp4)
    bnb_4bit_use_double_quant = True       # 双重量化，更省显存
    # ==================================

    quantizer = ModelQuantizer(model_path, save_path)

    quantizer.quantize_and_save(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
    )

    # 测试生成效果
    test_texts = [
        "The capital of France is",
        "Machine learning is a subset of",
        "The weather today is",
    ]

    results = quantizer.evaluate(test_texts)

    # 打印结果
    print("\n" + "=" * 50)
    print("4-BIT QUANTIZATION RESULTS")
    print("=" * 50)
    for sample_id, result in results.items():
        print(f"\n{sample_id}:")
        print(f"Input:  {result['input']}")
        print(f"Output: {result['output']}")

    # 计算模型大小
    total_size = 0
    for dirpath, _, filenames in os.walk(save_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total_size += os.path.getsize(fp)
            except OSError:
                pass

    print(f"\nQuantized model saved to: {save_path}")
    print(f"Total model size: {total_size / (1024**3):.2f} GB")


if __name__ == "__main__":
    main()