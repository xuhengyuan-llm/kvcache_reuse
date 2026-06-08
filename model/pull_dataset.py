#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从ModelScope下载ZhipuAI/LongBench-v2数据集
"""

import os
from modelscope.msdatasets import MsDataset
from modelscope.utils.logger import get_logger

logger = get_logger()


def pull_dataset(
    dataset_name: str = "ZhipuAI/LongBench-v2",
    save_path: str = "./datasets",
    subset_name: str = None,
    split: str = None
):
    """
    从ModelScope下载数据集
    
    Args:
        dataset_name: 数据集名称，格式为 'owner/dataset_name'
        save_path: 数据集保存路径
        subset_name: 子集名称（如果数据集有多个子集）
        split: 数据集分割，如 'train', 'test', 'validation'等
    
    Returns:
        dataset: 加载的数据集对象
    """
    print(f"开始下载数据集: {dataset_name}")
    print(f"保存路径: {save_path}")
    
    # 确保保存目录存在
    os.makedirs(save_path, exist_ok=True)
    
    try:
        # 下载数据集
        dataset = MsDataset.load(
            dataset_name=dataset_name,
            subset_name=subset_name,
            split=split,
            cache_dir=save_path
        )
        
        print(f"数据集下载完成!")
        print(f"数据集类型: {type(dataset)}")
        
        # 如果是Dataset对象，显示一些基本信息
        if hasattr(dataset, '__len__'):
            print(f"数据集大小: {len(dataset)}")
        
        # 显示数据集的结构信息
        if hasattr(dataset, 'info'):
            print(f"数据集信息: {dataset.info}")
        
        return dataset
        
    except Exception as e:
        print(f"下载数据集时出错: {str(e)}")
        raise


def explore_dataset(dataset):
    """
    探索数据集的结构和内容
    
    Args:
        dataset: 数据集对象
    """
    print("\n" + "="*50)
    print("数据集探索")
    print("="*50)
    
    # 查看数据集类型
    print(f"数据集类型: {type(dataset)}")
    
    # 如果是字典类型（多个split）
    if isinstance(dataset, dict):
        print(f"\n可用的splits: {list(dataset.keys())}")
        for split_name, split_data in dataset.items():
            print(f"\n{split_name} split:")
            print(f"  大小: {len(split_data) if hasattr(split_data, '__len__') else '未知'}")
            if hasattr(split_data, 'column_names'):
                print(f"  列名: {split_data.column_names}")
    else:
        # 单个数据集
        if hasattr(dataset, '__len__'):
            print(f"数据集大小: {len(dataset)}")
        
        if hasattr(dataset, 'column_names'):
            print(f"列名: {dataset.column_names}")
        
        # 显示第一条数据示例
        if hasattr(dataset, '__getitem__') and len(dataset) > 0:
            print("\n第一条数据示例:")
            first_item = dataset[0]
            for key, value in first_item.items():
                if isinstance(value, str) and len(value) > 100:
                    print(f"  {key}: {value[:100]}... (已截断)")
                else:
                    print(f"  {key}: {value}")


def main():
    """主函数"""
    # 下载LongBench-v2数据集
    dataset = pull_dataset(
        dataset_name="ZhipuAI/LongBench-v2",
        save_path="./datasets"
    )
    
    # 探索数据集
    explore_dataset(dataset)
    
    return dataset


if __name__ == "__main__":
    main()
