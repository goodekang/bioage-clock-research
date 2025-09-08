# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# 项目概述

这是一个生物年龄时钟构建与验证的研究项目，使用四种建模方法：KDM（经典统计）、XGBoost、ElasticNet、DNN（深度学习）。基于医院体检数据（2007-2024年）构建生物年龄预测模型。

# 核心建模方法

## 1. KDM (Klemera-Doubal Method)
- **配置文件**: `config/model-configs/kdm-config.yaml`
- **参数文件**: `models/kdm/implementation/kdm-parameters/` (按性别分组)
- **特征选择**: 相关系数|r|>0.1, p<0.05, VIF<2

## 2. XGBoost系列
- **配置文件**: `config/model-configs/xgboost-config.yaml`
- **三种变体**: Ensemble XGBoost, Stacking Ensemble, XGBoost+ElasticNet
- **特征选择**: Pearson/Spearman相关性，缺失率阈值

## 3. ElasticNet回归
- **配置文件**: `config/model-configs/elasticnet-config.yaml`
- **正则化**: L1/L2混合，10折交叉验证
- **稳定性选择**: 选择比例>80%的特征

## 4. DNN (深度神经网络)
- **配置文件**: `config/model-configs/dnn-config.yaml`
- **架构**: 3-5层隐藏层，Dropout正则化
- **特征重要性**: 排列特征重要性(PFI)分析

# 数据结构

## 生物标志物规范
- **血液指标**: 16项 (白蛋白、ALT、AST、GGT等)
- **身体测量**: 9项 (血压、心率、腰围、BMI等)
- **规范文档**: `data/metadata/biomarkers-specification.md`

## 数据流转
```
raw/ → scripts/data-preprocessing/ → processed/ → models/ → results/
```

## 数据加密
- **工具**: `scripts/data-preprocessing/encryption-utility.R`
- **加密文件**: `data/raw/encrypted/data_encrypted.bin`
- **解密文件**: `data/raw/encrypted/data_decrypted.csv`

# 目录架构

## 数据目录
- `data/raw/medical-examination/`: 原始体检数据
- `data/processed/`: 异常值处理、缺失值填充后数据
- `data/raw/external-validation/chns/`: CHNS外部验证数据

## 模型目录
- `models/kdm/`: KDM模型参数和文献
- `machine-learning/xgboost/`: XGBoost实现和文献
- `machine-learning/elasticnet/`: ElasticNet实现和文献
- `machine-learning/deep-learning/`: DNN实现和文献

## 分析目录
- `analysis/feature-selection/`: 特征选择分析
- `analysis/model-comparison/`: 模型性能比较
- `analysis/interpretability/`: SHAP可解释性分析
- `analysis/association-studies/`: 衰老与疾病关联性

## 结果目录
- `results/figures/`: 图表可视化
- `results/tables/`: 表格化结果
- `results/reports/`: 分析报告

# 技术栈

- **R语言**: KDM统计分析，数据加密/解密
- **Python**: 机器学习模型实现（scikit-learn, XGBoost, TensorFlow/PyTorch）
- **SHAP**: 模型可解释性分析
- **数据处理**: pandas, numpy
- **可视化**: matplotlib, seaborn, plotly

# 项目状态

- ✅ 数据收集和预处理完成
- ✅ 配置文件和文档完整
- 🔄 特征选择阈值优化进行中
- ⏳ 模型实现代码待开发
- ⏳ 性能评估和SHAP分析待开始

# 文档参考

- `docs/research-proposal.md`: 完整研究方案
- `docs/methodology.md`: 方法学详细说明
- `docs/feature-selection-thresholds.md`: 各方法特征选择对比
- `docs/project-structure.md`: 项目结构说明