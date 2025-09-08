#!/usr/bin/env python3
"""
变量标准化分析脚本 - 基于英文缩写列重新标准化变量名
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

def analyze_variable_mapping():
    """分析指标情况文件中的英文缩写列，建立变量名映射关系"""
    
    # 读取指标情况文件
    indicator_file = "/mnt/e/examination/original-files/指标情况_（异常值处理后）.xlsx"
    
    if not os.path.exists(indicator_file):
        print(f"❌ 指标情况文件不存在: {indicator_file}")
        return None
    
    try:
        # 读取Excel文件
        print("📋 正在读取指标情况文件...")
        df_indicator = pd.read_excel(indicator_file)
        
        print("✅ 成功读取指标情况文件")
        print(f"数据形状: {df_indicator.shape}")
        print("\n📊 列名:")
        for i, col in enumerate(df_indicator.columns):
            print(f"{i+1:2d}. {col}")
        
        print("\n📝 前5行数据预览:")
        print(df_indicator.head())
        
        # 检查是否有英文缩写相关的列
        potential_cols = [col for col in df_indicator.columns if any(keyword in col.lower() 
                         for keyword in ['english', '英文', '缩写', 'abbr', 'short'])]
        
        if potential_cols:
            print(f"\n🔍 发现潜在的英文缩写列: {potential_cols}")
        else:
            print("\n⚠️  未发现明显的英文缩写列，显示所有列供分析:")
            
        # 显示详细信息
        print("\n📋 详细数据信息:")
        print(df_indicator.info())
        
        return df_indicator
        
    except Exception as e:
        print(f"❌ 读取指标情况文件时出错: {str(e)}")
        return None

def analyze_current_data():
    """分析当前使用的数据文件变量名"""
    
    data_file = "/mnt/e/examination/data/processed/data_imputed.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        return None
    
    try:
        # 读取数据文件的列名
        print("\n📊 正在分析当前数据文件变量名...")
        df_data = pd.read_csv(data_file, nrows=1)  # 只读取列名
        
        print("✅ 当前数据文件变量名:")
        current_vars = list(df_data.columns)
        
        for i, var in enumerate(current_vars):
            print(f"{i+1:2d}. {var}")
        
        print(f"\n总计: {len(current_vars)} 个变量")
        
        return current_vars
        
    except Exception as e:
        print(f"❌ 读取数据文件时出错: {str(e)}")
        return None

def main():
    """主函数"""
    print("🔬 开始变量标准化分析...\n")
    
    # 分析指标情况文件
    df_indicator = analyze_variable_mapping()
    
    # 分析当前数据文件
    current_vars = analyze_current_data()
    
    print("\n" + "="*60)
    print("📋 变量标准化分析完成")
    print("="*60)

if __name__ == "__main__":
    main()