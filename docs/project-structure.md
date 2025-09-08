# 项目结构说明

## 目录组织原则

本项目按照标准的机器学习研究项目结构组织，遵循以下原则：
1. **功能分离**：按功能模块划分目录
2. **方法分类**：不同建模方法独立组织  
3. **数据管理**：原始数据与处理数据分离
4. **结果追溯**：完整的分析流程可追溯

## 主要目录说明

### `/docs` - 项目文档
- `research-proposal.md`: 完整研究方案
- `methodology.md`: 方法学详细说明
- `feature-selection-thresholds.md`: 特征选择阈值对比
- `project-structure.md`: 本文档

### `/data` - 数据管理
- `raw/`: 原始数据，只读，不修改
  - `medical-examination/`: 医院体检数据
  - `external-validation/chns/`: CHNS外部验证数据
  - `encrypted/`: 加密数据文件
- `processed/`: 清洗和预处理后的数据
- `metadata/`: 数据说明和生物标志物规范

### `/models` - 建模方法
- `kdm/`: KDM经典统计方法
  - `implementation/`: 模型参数和权重文件
  - `literature/`: KDM相关研究文献
  - `validation/`: 模型验证结果

### `/machine-learning` - 机器学习方法
按算法类型组织：
- `xgboost/`: XGBoost及其变体
- `elasticnet/`: ElasticNet及其变体  
- `deep-learning/`: DNN及集成学习

### `/analysis` - 分析脚本
- `feature-selection/`: 特征选择分析
- `model-comparison/`: 模型性能比较
- `interpretability/`: 可解释性分析(SHAP)
- `association-studies/`: 疾病关联性研究

### `/results` - 结果输出
- `figures/`: 图表可视化结果
- `tables/`: 表格化结果
- `reports/`: 分析报告

### `/scripts` - 执行脚本
- `data-preprocessing/`: 数据预处理脚本
- `modeling/`: 建模执行脚本
- `evaluation/`: 模型评估脚本

### `/tools` - 应用工具
- `clinical-calculator/`: 临床应用计算器
- `utilities/`: 通用工具函数

### `/config` - 配置管理
- `model-configs/`: 各模型参数配置
- `analysis-configs/`: 分析流程配置

## 数据流转路径

```
原始数据(raw/) → 预处理(scripts/data-preprocessing/) → 
处理数据(processed/) → 建模(models/ & machine-learning/) → 
分析(analysis/) → 结果(results/) → 应用工具(tools/)
```

## 文件命名规范

1. **配置文件**: `模型名-config.yaml`
2. **脚本文件**: `功能描述-处理对象.扩展名`
3. **数据文件**: `数据描述_处理状态.扩展名`
4. **文档文件**: `内容描述.md`
5. **结果文件**: `结果类型-分析对象.扩展名`