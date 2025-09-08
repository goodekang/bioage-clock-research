# XGBoost SHAP可解释性分析报告
**分析日期**: 2025年1月15日
**模型类型**: XGBoost回归器
**分析方法**: TreeExplainer SHAP值计算

## 分析概述
本报告基于性能最优的XGBoost生物年龄预测模型进行SHAP可解释性分析。
分析了3个人群组别的模型可解释性，包括特征重要性、依赖关系和交互效应。

## 模型性能摘要
### All组
- 样本数量: 6,470
- 测试集R²: 0.819
- 测试集相关系数r: 0.905
- 训练集R²: 0.852
- 训练集相关系数r: 0.923

### Male组
- 样本数量: 4,206
- 测试集R²: 0.819
- 测试集相关系数r: 0.905
- 训练集R²: 0.852
- 训练集相关系数r: 0.923

### Female组
- 样本数量: 2,264
- 测试集R²: 0.840
- 测试集相关系数r: 0.917
- 训练集R²: 0.874
- 训练集相关系数r: 0.935

## SHAP特征重要性分析
基于SHAP值的平均绝对重要性排序，识别对生物年龄预测最重要的生物标志物。

### All组 - Top 5重要特征
1. **ALB** (albumin): 2.4257
2. **HbA1c** (glycosylated.hemoglobin): 1.8584
3. **SBP** (systolic.blood.pressure): 1.6955
4. **Height** (height): 1.6317
5. **FBG** (fasting.blood.glucose): 1.2975

### Male组 - Top 5重要特征
1. **ALB** (albumin): 2.8676
2. **Height** (height): 1.8810
3. **FBG** (fasting.blood.glucose): 1.5818
4. **RBC** (red.blood.cell.count): 1.3400
5. **SBP** (systolic.blood.pressure): 1.1840

### Female组 - Top 5重要特征
1. **SBP** (systolic.blood.pressure): 3.1437
2. **HbA1c** (glycosylated.hemoglobin): 2.3682
3. **CysC** (Cystatin.C): 2.0136
4. **TC** (total.cholesterol): 1.3950
5. **Height** (height): 1.2582

## 主要发现
1. **核心生物标志物**: 所有人群组别中都重要的特征
2. **性别差异**: 男性和女性组别间的特征重要性差异
3. **非线性关系**: SHAP依赖图揭示的特征与年龄的复杂关系
4. **特征交互**: 生物标志物间的相互作用效应

## 生成的可视化文件
- SHAP摘要图: `xgboost_shap_summary_[group].png/.pdf`
- SHAP特征重要性: `xgboost_shap_importance_[group].png/.pdf`
- SHAP瀑布图: `xgboost_shap_waterfall_[group].png/.pdf`
- SHAP依赖图: `xgboost_shap_dependence_[group].png/.pdf`
- SHAP交互图: `xgboost_shap_interaction_[group].png/.pdf`

## 结论
XGBoost模型的SHAP分析为生物年龄预测的可解释性提供了深入洞察，
识别了关键的生物标志物及其对年龄预测的贡献模式。
