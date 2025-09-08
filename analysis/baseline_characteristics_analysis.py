#!/usr/bin/env python3
"""
基线特征分析脚本
用于分析处理后数据的基线特征，包括：
1. 数据状态检查
2. 剔除样本vs保留样本对比
3. 按性别分组的基线特征
4. 训练集/验证集基线特征对比
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def analyze_baseline_characteristics():
    """执行完整的基线特征分析"""
    
    # 设置随机种子确保可复现
    np.random.seed(42)
    
    # 创建输出目录
    output_dir = '/mnt/e/examination/results/tables/baseline-characteristics'
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("基线特征分析脚本")
    print("=" * 60)
    print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 1. 读取数据文件
    print("1. 读取数据文件...")
    data_filtered = pd.read_csv('/mnt/e/examination/data/processed/data1000_异常值后.csv')
    data_imputed = pd.read_csv('/mnt/e/examination/data/processed/data_imputed.csv')
    
    # 2. 数据状态检查
    print("2. 数据状态检查...")
    print(f"   异常值处理后数据: {data_filtered.shape[0]}行 {data_filtered.shape[1]}列")
    print(f"   填充后数据: {data_imputed.shape[0]}行 {data_imputed.shape[1]}列")
    print(f"   剔除样本数: {data_imputed.shape[0] - data_filtered.shape[0]}")
    print(f"   剔除率: {(data_imputed.shape[0] - data_filtered.shape[0]) / data_imputed.shape[0] * 100:.2f}%")
    print()
    
    # 3. 性别分布对比
    print("3. 性别分布分析...")
    print("   原始数据性别分布:")
    original_sex_dist = data_imputed['Sex'].value_counts()
    print(f"     男性: {original_sex_dist[1]} ({original_sex_dist[1]/len(data_imputed)*100:.1f}%)")
    print(f"     女性: {original_sex_dist[0]} ({original_sex_dist[0]/len(data_imputed)*100:.1f}%)")
    
    print("   处理后数据性别分布:")
    filtered_sex_dist = data_filtered['Sex'].value_counts()
    print(f"     男性: {filtered_sex_dist[1]} ({filtered_sex_dist[1]/len(data_filtered)*100:.1f}%)")
    print(f"     女性: {filtered_sex_dist[0]} ({filtered_sex_dist[0]/len(data_filtered)*100:.1f}%)")
    print()
    
    # 4. 年龄分布对比
    print("4. 年龄分布分析...")
    print(f"   原始数据年龄: {data_imputed['CA'].mean():.1f}±{data_imputed['CA'].std():.1f}岁 ({data_imputed['CA'].min():.0f}-{data_imputed['CA'].max():.0f}岁)")
    print(f"   处理后数据年龄: {data_filtered['CA'].mean():.1f}±{data_filtered['CA'].std():.1f}岁 ({data_filtered['CA'].min():.0f}-{data_filtered['CA'].max():.0f}岁)")
    print()
    
    # 5. 创建训练集和验证集划分
    print("5. 训练集/验证集划分...")
    train_indices = np.random.choice(data_filtered.index, size=int(0.8*len(data_filtered)), replace=False)
    train_data = data_filtered.loc[train_indices]
    val_data = data_filtered.drop(train_indices)
    print(f"   训练集: {len(train_data)}人 (80%)")
    print(f"   验证集: {len(val_data)}人 (20%)")
    print()
    
    # 6. 核心生物标志物列表（缺失率<50%）
    core_indicators = [
        'CA', 'BMI', 'waist circumference', 'systolic blood pressure', 
        'diastolic blood pressure', 'albumin', 'glutamic pyruvic transaminase',
        'total cholesterol', 'triglycerides', 'high density lipoprotein', 
        'low density lipoprotein', 'creatinine', 'Urate'
    ]
    
    # 7. 基线特征分析
    print("6. 基线特征分析...")
    results_table = []
    
    for indicator in core_indicators:
        if indicator in data_filtered.columns:
            missing_rate = data_filtered[indicator].isnull().sum() / len(data_filtered)
            
            if missing_rate < 0.5:  # 只分析缺失率<50%的指标
                # 全人群
                overall_data = data_filtered[indicator].dropna()
                overall_mean = overall_data.mean()
                overall_std = overall_data.std()
                overall_n = len(overall_data)
                
                # 男性
                male_data_clean = data_filtered[data_filtered['Sex']==1][indicator].dropna()
                male_mean = male_data_clean.mean()
                male_std = male_data_clean.std()
                male_n = len(male_data_clean)
                
                # 女性  
                female_data_clean = data_filtered[data_filtered['Sex']==0][indicator].dropna()
                female_mean = female_data_clean.mean()
                female_std = female_data_clean.std()
                female_n = len(female_data_clean)
                
                # 训练集
                train_clean = train_data[indicator].dropna()
                train_mean = train_clean.mean()
                train_std = train_clean.std()
                train_n = len(train_clean)
                
                # 验证集
                val_clean = val_data[indicator].dropna()
                val_mean = val_clean.mean()
                val_std = val_clean.std()
                val_n = len(val_clean)
                
                results_table.append({
                    '生物标志物': indicator,
                    '全人群': f'{overall_mean:.2f}±{overall_std:.2f} (n={overall_n})',
                    '男性': f'{male_mean:.2f}±{male_std:.2f} (n={male_n})',
                    '女性': f'{female_mean:.2f}±{female_std:.2f} (n={female_n})',
                    '训练集': f'{train_mean:.2f}±{train_std:.2f} (n={train_n})',
                    '验证集': f'{val_mean:.2f}±{val_std:.2f} (n={val_n})',
                    '缺失率': f'{missing_rate*100:.1f}%'
                })
    
    # 8. 保存结果
    baseline_df = pd.DataFrame(results_table)
    output_path = os.path.join(output_dir, 'baseline_characteristics_processed_data.csv')
    baseline_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"   分析了 {len(baseline_df)} 个生物标志物")
    print(f"   结果已保存至: {output_path}")
    print()
    
    # 9. 数据质量总结
    print("7. 数据质量总结...")
    total_missing = data_filtered.isnull().sum().sum()
    high_missing_cols = (data_filtered.isnull().sum() / len(data_filtered) > 0.5).sum()
    
    print(f"   总缺失值: {total_missing}")
    print(f"   缺失率>50%的指标: {high_missing_cols}个")
    print(f"   可用于建模的核心指标: {len(baseline_df)}个")
    
    print()
    print("=" * 60)
    print("基线特征分析完成！")
    print("=" * 60)
    
    return baseline_df

if __name__ == "__main__":
    # 执行分析
    results = analyze_baseline_characteristics()
    
    # 显示基线特征表格
    print("\n基线特征表格:")
    print(results.to_string(index=False))