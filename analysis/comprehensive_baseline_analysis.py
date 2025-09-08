#!/usr/bin/env python3
"""
综合基线特征分析脚本
基于data_imputed.csv进行完整的基线特征分析，包括：
1. 剔除样本vs保留样本特征对比
2. 男性、女性、全人群基线特征
3. 训练集、验证集基线特征对比
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from scipy import stats

def comprehensive_baseline_analysis():
    """执行综合基线特征分析"""
    
    np.random.seed(42)
    
    # 创建输出目录
    output_dir = '/mnt/e/examination/results/tables/baseline-characteristics'
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("综合基线特征分析")
    print("=" * 80)
    print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 1. 读取数据文件
    print("1. 读取数据文件...")
    data_imputed = pd.read_csv('/mnt/e/examination/data/processed/data_imputed.csv')
    
    print(f"   缺失值填充后数据: {data_imputed.shape[0]:,}行 {data_imputed.shape[1]}列")
    print()
    
    # 2. 实施合理的质量筛选（代替严格的异常值剔除）
    print("2. 数据质量筛选...")
    
    # 年龄筛选 (18-90岁)
    age_filter = (data_imputed['CA'] >= 18) & (data_imputed['CA'] <= 90)
    retained_samples = data_imputed[age_filter].copy()
    excluded_samples = data_imputed[~age_filter].copy()
    
    print(f"   年龄筛选 (18-90岁): 保留{len(retained_samples):,}例, 剔除{len(excluded_samples):,}例")
    print(f"   剔除率: {len(excluded_samples) / len(data_imputed) * 100:.2f}%")
    
    print("2. 样本分组统计...")
    print(f"   保留样本: {len(retained_samples):,}例")
    print(f"   剔除样本: {len(excluded_samples):,}例")
    print()
    
    # 3. 核心生物标志物定义（基于25个主要指标）
    biomarkers = [
        'CA', 'BMI', 'waist.circumference', 'systolic.blood.pressure', 
        'diastolic.blood.pressure', 'albumin', 'globulin', 'total.bilirubin',
        'glutamic.pyruvic.transamise', 'total.cholesterol', 'triglycerides',
        'high.density.lipoprotein', 'low.density.lipoprotein', 'creatinine',
        'Urate', 'Urea', 'glutamyl.transpeptidase', 'alkaline.phosphatase',
        'Cystatin.C', 'red.blood.cell.count', 'white.blood.cell.count',
        'hemoglobin', 'platelet.count', 'hematocrit', 'fasting.blood.glucose'
    ]
    
    # 4. 剔除样本vs保留样本特征对比
    print("3. 剔除样本 vs 保留样本特征对比...")
    
    comparison_results = []
    
    for biomarker in biomarkers:
        if biomarker in data_imputed.columns:
            # 保留样本统计
            retained_data = retained_samples[biomarker].dropna()
            excluded_data = excluded_samples[biomarker].dropna()
            
            if len(retained_data) > 0 and len(excluded_data) > 0:
                # 统计描述
                retained_mean = retained_data.mean()
                retained_std = retained_data.std()
                retained_n = len(retained_data)
                
                excluded_mean = excluded_data.mean()
                excluded_std = excluded_data.std()
                excluded_n = len(excluded_data)
                
                # t检验比较两组差异
                try:
                    t_stat, p_value = stats.ttest_ind(retained_data, excluded_data)
                    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                except:
                    p_value = np.nan
                    significance = ""
                
                comparison_results.append({
                    '生物标志物': biomarker,
                    '保留样本': f'{retained_mean:.2f}±{retained_std:.2f} (n={retained_n})',
                    '剔除样本': f'{excluded_mean:.2f}±{excluded_std:.2f} (n={excluded_n})',
                    'P值': f'{p_value:.3f}' if not np.isnan(p_value) else 'NA',
                    '显著性': significance,
                    '保留样本缺失率': f'{(1-retained_n/len(retained_samples))*100:.1f}%',
                    '剔除样本缺失率': f'{(1-excluded_n/len(excluded_samples))*100:.1f}%'
                })
    
    comparison_df = pd.DataFrame(comparison_results)
    print(f"   完成{len(comparison_df)}个生物标志物的对比分析")
    print()
    
    # 5. 基于保留样本进行基线特征分析
    print("4. 保留样本基线特征分析...")
    
    # 训练集/验证集划分
    train_indices = np.random.choice(retained_samples.index, 
                                   size=int(0.8*len(retained_samples)), 
                                   replace=False)
    train_data = retained_samples.loc[train_indices]
    val_data = retained_samples.drop(train_indices)
    
    print(f"   训练集: {len(train_data)}人 (80%)")
    print(f"   验证集: {len(val_data)}人 (20%)")
    print()
    
    # 基线特征统计
    baseline_results = []
    
    for biomarker in biomarkers:
        if biomarker in retained_samples.columns:
            # 计算缺失率
            missing_rate = retained_samples[biomarker].isnull().sum() / len(retained_samples)
            
            if missing_rate < 0.5:  # 只分析缺失率<50%的指标
                # 全人群
                overall_data = retained_samples[biomarker].dropna()
                if len(overall_data) > 0:
                    overall_mean = overall_data.mean()
                    overall_std = overall_data.std()
                    overall_n = len(overall_data)
                    
                    # 男性
                    male_data = retained_samples[retained_samples['Sex']==1][biomarker].dropna()
                    male_mean = male_data.mean() if len(male_data) > 0 else np.nan
                    male_std = male_data.std() if len(male_data) > 0 else np.nan
                    male_n = len(male_data)
                    
                    # 女性
                    female_data = retained_samples[retained_samples['Sex']==0][biomarker].dropna()
                    female_mean = female_data.mean() if len(female_data) > 0 else np.nan
                    female_std = female_data.std() if len(female_data) > 0 else np.nan
                    female_n = len(female_data)
                    
                    # 训练集
                    train_clean = train_data[biomarker].dropna()
                    train_mean = train_clean.mean() if len(train_clean) > 0 else np.nan
                    train_std = train_clean.std() if len(train_clean) > 0 else np.nan
                    train_n = len(train_clean)
                    
                    # 验证集
                    val_clean = val_data[biomarker].dropna()
                    val_mean = val_clean.mean() if len(val_clean) > 0 else np.nan
                    val_std = val_clean.std() if len(val_clean) > 0 else np.nan
                    val_n = len(val_clean)
                    
                    baseline_results.append({
                        '生物标志物': biomarker,
                        '全人群': f'{overall_mean:.2f}±{overall_std:.2f} (n={overall_n})',
                        '男性': f'{male_mean:.2f}±{male_std:.2f} (n={male_n})' if not np.isnan(male_mean) else f'NA (n={male_n})',
                        '女性': f'{female_mean:.2f}±{female_std:.2f} (n={female_n})' if not np.isnan(female_mean) else f'NA (n={female_n})',
                        '训练集': f'{train_mean:.2f}±{train_std:.2f} (n={train_n})' if not np.isnan(train_mean) else f'NA (n={train_n})',
                        '验证集': f'{val_mean:.2f}±{val_std:.2f} (n={val_n})' if not np.isnan(val_mean) else f'NA (n={val_n})',
                        '缺失率': f'{missing_rate*100:.1f}%'
                    })
    
    baseline_df = pd.DataFrame(baseline_results)
    print(f"   分析了{len(baseline_df)}个生物标志物（缺失率<50%）")
    print()
    
    # 6. 保存结果
    print("5. 保存分析结果...")
    
    # 保存剔除vs保留对比
    comparison_path = os.path.join(output_dir, 'excluded_vs_retained_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False, encoding='utf-8-sig')
    
    # 保存基线特征表
    baseline_path = os.path.join(output_dir, 'baseline_characteristics_final.csv')
    baseline_df.to_csv(baseline_path, index=False, encoding='utf-8-sig')
    
    print(f"   剔除vs保留对比: {comparison_path}")
    print(f"   基线特征表: {baseline_path}")
    print()
    
    # 7. 性别和年龄分布总结
    print("6. 人群特征总结...")
    print("   性别分布:")
    sex_dist = retained_samples['Sex'].value_counts()
    print(f"     男性: {sex_dist[1]}例 ({sex_dist[1]/len(retained_samples)*100:.1f}%)")
    print(f"     女性: {sex_dist[0]}例 ({sex_dist[0]/len(retained_samples)*100:.1f}%)")
    
    print("   年龄分布:")
    age_stats = retained_samples['CA'].describe()
    print(f"     年龄: {age_stats['mean']:.1f}±{age_stats['std']:.1f}岁")
    print(f"     范围: {age_stats['min']:.0f}-{age_stats['max']:.0f}岁")
    print(f"     中位数: {age_stats['50%']:.1f}岁")
    print()
    
    print("=" * 80)
    print("综合基线特征分析完成！")
    print("=" * 80)
    
    return comparison_df, baseline_df

if __name__ == "__main__":
    # 执行综合分析
    comparison_results, baseline_results = comprehensive_baseline_analysis()
    
    # 显示关键结果
    print("\n=== 基线特征表 ===")
    print(baseline_results.to_string(index=False))
    
    print("\n=== 剔除vs保留样本差异（前10个指标）===")
    print(comparison_results.head(10).to_string(index=False))