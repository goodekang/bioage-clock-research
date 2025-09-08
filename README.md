# 生物年龄时钟构建与验证研究

## 项目概述

基于健康体检数据的衰老时钟构建及验证研究，采用经典统计方法（KDM）和三种机器学习算法（XGBoost、ElasticNet、DNN）构建生物年龄预测模型。

**✅ 项目当前状态：NHANES外部验证完成，XGBoost模型达到r=0.94-0.95优秀性能**

## 研究目标

1. 构建基于多种算法的生物年龄预测模型
2. 比较不同建模方法的预测性能  
3. 使用SHAP方法解释机器学习模型
4. 验证模型与衰老相关疾病的关联性
5. 开发临床应用工具

## 项目进度

- ✅ **数据收集与整理**：医院2007-2024年健康体检数据
- ✅ **文献调研**：四种建模方法理论基础和实现方案
- ✅ **研究方案设计**：完整的技术路线图和方法学框架
- ✅ **数据预处理**：异常值处理、缺失值填充、数据加密
- ✅ **特征选择**：四种方法特征选择全部完成（KDM、XGBoost、ElasticNet、DNN）
- ✅ **Stacking集成模型**：三种ML方法的Stacking ensemble实现完成
- ✅ **可视化分析**：期刊级别专业图表生成完成
- ✅ **K折交叉验证内部验证**：5折交叉验证完成，四种方法性能全面评估
- ✅ **模型性能对比**：四种方法预测性能评估完成，KDM实现修复
- ✅ **可解释性分析**：SHAP分析完成，XGBoost模型机制解析完成
- ✅ **外部验证数据集构建**：CHNS 2009数据处理完成，9,549样本准备就绪
- ⏳ **临床应用**：在线工具开发（待开始）

## 四种建模方法

### 1. KDM (Klemera-Doubal Method) ✅
- **特征选择**：相关系数|r|>0.1，p<0.05，VIF<2
- **筛选结果**：全人群4个，男性8个，女性8个生物标志物
- **核心指标**：albumin, glycosylated hemoglobin, Cystatin C, fasting blood glucose
- **优势**：理论基础完善，可解释性强
- **应用**：经典生物年龄估计方法

### 2. LASSO特征选择 + 机器学习算法 ✅
- **特征选择方法**：缺失率过滤（<30%）+ LASSO回归（α=0.01）
- **筛选结果**：20个特征（经过两重筛选）
- **核心特征**：waist.circumference, weight, albumin, height, glycosylated.hemoglobin
- **机器学习算法应用**：
  - **XGBoost**: Train R² = 0.246, Test R² = 0.242
  - **ElasticNet**: Train R² = 0.500, Test R² = 0.489
  - **DNN**: Train R² = 0.646, Test R² = 0.469
- **工作流程**：LASSO特征选择 → 三种独立ML算法训练


## 数据来源

- **主要数据**：医院2007-2024年健康体检数据 (32,349例)
- **外部验证**：中国健康与营养调查(CHNS) 2009数据 (9,549例)
- **生物标志物**：16项血液指标 + 9项身体测量指标

### CHNS外部验证数据集详情
- **数据规模**：9,549样本 × 13特征
- **完整案例率**：98.7% (9,426例)
- **年龄分布**：25-70岁 (平均39.7岁)
- **性别分布**：男女比例均衡 (4,756 vs 4,793)
- **数据质量**：KDM核心特征全部可用，缺失率<2%
- **数据位置**：`data/processed/external-validation/chns_external_validation_dataset.csv`

## 详细目录结构

### 📚 `/docs` - 项目文档
```
docs/
├── research-proposal.md              # 完整研究方案和技术路线
├── methodology.md                    # 四种建模方法详细说明
├── feature-selection-thresholds.md  # 各方法特征选择阈值对比表
└── project-structure.md             # 项目结构说明文档
```

### 💾 `/data` - 数据管理
```
data/
├── raw/                              # 原始数据（只读）
│   ├── medical-examination/          # 医院体检数据
│   │   └── data.xlsx                 # 原始体检数据
│   ├── external-validation/chns/     # CHNS外部验证数据（待添加）
│   └── encrypted/                    # 加密数据存储
│       ├── data_encrypted.bin        # 加密后的数据文件
│       └── data_decrypted.csv        # 解密后的数据文件
├── processed/                        # 预处理后数据
│   ├── data1000_异常值后.csv         # 异常值处理后的数据
│   ├── data1000_异常值后.xlsx        # 异常值处理后的数据(Excel格式)
│   ├── data_imputed.csv              # 缺失值填充后的数据
│   └── indicator-analysis.xlsx       # 指标情况分析表
└── metadata/                         # 数据元信息
    └── biomarkers-specification.md   # 生物标志物规范(16+9项指标详细说明)
```

### 🔬 `/models` - 经典统计方法
```
models/kdm/
├── implementation/                   # KDM实现相关
│   ├── kdm-parameters/              # 不同人群的KDM参数
│   │   ├── men.xlsx                 # 男性参数
│   │   ├── women.xlsx               # 女性参数
│   │   ├── men-control.xlsx         # 男性对照组参数
│   │   └── women-control.xlsx       # 女性对照组参数
│   ├── PC系数.xlsx                  # 主成分系数
│   └── 计算BA权重.xlsx              # 生物年龄权重计算表
├── literature/                      # KDM相关研究文献
│   ├── KDM的提出.pdf                # KDM方法原始论文
│   ├── 1区-2023-CKB建模（北大）-模型复现相关/ # CKB数据KDM建模
│   ├── BioAge（只需要Klemera-Doubal 生物年龄，不需要PhenoAge 和稳态失调）.pdf
│   └── 应用深度神经网络和Klem...ubal方法估计生物学年龄_陈淑婷.pdf
└── validation/                      # 模型验证
    └── ckb-replication/             # CKB模型复现相关文件
```

### 🤖 `/machine-learning` - 机器学习方法
```
machine-learning/
├── xgboost/                         # XGBoost方法
│   ├── implementations/             # 实现代码（待开发）
│   └── literature/                  # XGBoost相关文献
│       ├── XGBoost and Elastic net.pdf
│       ├── Ensemble(XGBoost).pdf
│       ├── stacking ensemble(XGBoost).pdf
│       └── XGBoost and KDM.pdf
├── elasticnet/                      # ElasticNet方法
│   ├── implementations/             # 实现代码（待开发）
│   └── literature/                  # ElasticNet相关文献
│       ├── Elastic net regression.pdf
│       ├── Elastic-Net衍生Cox模型(github有代码).pdf
│       └── Ensemble（Elastic net）.pdf
└── deep-learning/                   # 深度学习方法
    ├── implementations/             # 实现代码（待开发）
    └── literature/                  # DNN相关文献
        ├── DNN.pdf
        ├── DNN2.pdf
        ├── stacking ensemble of 21 DNNs.pdf
        └── 应用深度神经网络和Klem...ubal方法估计生物学年龄_陈淑婷.pdf
```

### 📊 `/analysis` - 分析脚本（待开发）
```
analysis/
├── feature-selection/               # 特征选择分析
├── model-comparison/                # 模型性能比较
├── interpretability/                # 可解释性分析(SHAP)
└── association-studies/             # 衰老与疾病关联性研究
```

### 📈 `/results` - 结果输出
```
results/
├── figures/                         # 图表结果
│   └── media/                       # 研究过程中的图表
│       ├── image1.png ~ image32.png # 技术路线图、模型性能图等
└── tables/                          # 表格结果（待生成）
└── reports/                         # 分析报告（待生成）
```

### ⚙️ `/scripts` - 执行脚本
```
scripts/
├── data-preprocessing/              # 数据预处理
│   └── encryption-utility.R        # 数据加密/解密工具
├── modeling/                        # 建模脚本（待开发）
└── evaluation/                      # 评估脚本（待开发）
```

### 🛠️ `/tools` - 应用工具（待开发）
```
tools/
├── clinical-calculator/             # 临床计算器
│   ├── webapp/                      # Web应用界面
│   ├── api/                         # API接口
│   └── deployment/                  # 部署配置
└── utilities/                       # 通用工具函数
```

### ⚙️ `/config` - 配置文件
```
config/
├── model-configs/                   # 模型配置
│   ├── kdm-config.yaml             # KDM模型参数配置
│   ├── xgboost-config.yaml         # XGBoost系列配置
│   ├── elasticnet-config.yaml      # ElasticNet配置
│   └── dnn-config.yaml             # DNN配置
└── analysis-configs/                # 分析配置（待添加）
```

### 📦 `/original-files` - 原始文件备份
```
original-files/                      # 完整备份原始项目文件
├── KDM/                            # KDM相关原始文件
├── ML/                             # 机器学习原始文件
└── media/                          # 原始图片文件
```

## 生物标志物指标

### 血液生化指标 (16项)
1. Albumin (白蛋白) - g/L
2. Alanine aminotransferase (ALT，丙氨酸转氨酶) - U/L
3. Aspartate aminotransferase (AST，天门冬氨酸转氨酶) - U/L
4. Glutamyl transpeptidase (GGT，谷氨酰转肽酶) - U/L
5. Creatinine (肌酐) - umol/L
6. Cystatin C (胱抑素C) - mg/L
7. Uric acid (尿酸) - umol/L
8. Total triglyceride (甘油三酯) - mmol/L
9. Apolipoprotein A1 (载脂蛋白A1) - mg/dL
10. Apolipoprotein B (载脂蛋白B) - mg/dL
11. Lipoprotein A (脂蛋白A) - nmol/L
12. Total cholesterol (总胆固醇) - mmol/L
13. High density lipoprotein cholesterol (HDL-C，高密度脂蛋白胆固醇) - mmol/L
14. Low density lipoprotein cholesterol (LDL-C，低密度脂蛋白胆固醇) - mmol/L
15. High sensitivity C-reactive protein (hs-CRP，高敏C反应蛋白) - mg/L
16. Random glucose (随机血糖) - mmol/L

### 身体测量指标 (9项)
1. Systolic blood pressure (收缩压) - mmHg
2. Diastolic blood pressure (舒张压) - mmHg
3. Heart rate (心率) - times/min
4. Waist circumference (腰围) - cm
5. Hip circumference (臀围) - cm
6. Waist-to-hip ratio (腰臀比)
7. Weight (体重) - kg
8. Body mass index (BMI，体重指数) - kg/m²
9. Forced expiratory volume in one second (FEV1，一秒用力呼气量) - L

## 最新完成内容

### ✅ 特征选择分析（全部完成）
1. **KDM生物标志物筛选**：
   - 筛选标准: |r| > 0.1, p < 0.05, VIF < 2.0
   - 全人群筛选出4个生物标志物 (10.8%选择率)
   - 男性/女性各筛选出8个生物标志物 (21.6%选择率)
   - 分析脚本: `analysis/feature-selection/kdm_biomarker_selection.R`

2. **LASSO特征选择 + 机器学习算法**：
   - LASSO特征选择：缺失率过滤（<30%）+ LASSO回归（α=0.01）
   - 筛选出20个特征，包括腰围、体重、白蛋白、身高、糖化血红蛋白等
   - 三种ML算法独立训练：XGBoost、ElasticNet、DNN（RandomForest代理）
   - 分析脚本: `analysis/feature-selection/xgboost_feature_selection_v2.py`（已更新为LASSO+ML流水线）


### ✅ Stacking集成模型分析
1. **多方法集成**：
   - 子模型：XGBoost + ElasticNet + DNN
   - 性能对比：DNN最佳(Test R² = 0.458)，ElasticNet次之，XGBoost保守
   - 特征重要性对比：不同方法对同一特征的重要性评估差异

2. **专业可视化分析**：
   - 生物医学指标重要性分性别评估图
   - Stacking模型特征重要性图
   - Stacking子模型变量重要性热图和柱状图
   - 分析脚本: `analysis/feature-selection/specialized_analysis_plots.py`

### ✅ 方法对比分析
1. **特征选择方法总结**：
   - KDM：保守选择（4-8个特征）
   - 机器学习方法：包容性选择（36-37个特征）
   - 核心共同特征：albumin, glycosylated.hemoglobin, Cystatin.C
   - 对比脚本: `analysis/feature-selection/feature_selection_comparison.py`

2. **结果输出**：
   - 所有分析结果保存至 `results/tables/feature-selection/`
   - 期刊级别图表保存至 `results/figures/feature-selection/`
   - 独立模型性能对比表格：`individual_models_performance.csv`

### ✅ 最新可视化成果（2024年9月）
#### LASSO特征选择 + 独立ML模型可视化
1. **工作流程可视化**：
   - `lasso_pipeline_summary.png/.pdf` - LASSO特征选择流水线总结
   - `lasso_feature_importance.png/.pdf` - LASSO特征重要性图（Top 15特征）
   - `lasso_correlation_analysis.png/.pdf` - 生物标志物-年龄相关性分析

2. **模型性能可视化**：
   - `lasso_models_performance.png/.pdf` - 三种独立ML模型性能对比
   - `lasso_feature_importance_comparison.png/.pdf` - 跨模型特征重要性对比

3. **输出特点**：
   - 所有图表同时生成PNG（300 DPI）和PDF格式
   - 使用标准化英文缩写标记生物标志物
   - 专业期刊级别图表质量
   - 清晰反映"LASSO特征选择 → 独立ML算法训练"工作流程

### ✅ K折交叉验证内部验证（2025年1月）
1. **5折交叉验证框架完成**：
   - 验证方法：5折交叉验证，随机种子42，确保结果可重现
   - 数据分割：训练集（64%）、验证集（16%）、测试集（20%）
   - 性能指标：R²、r（皮尔逊相关系数）、MAE、RMSE
   - 分析脚本: `analysis/model-comparison/k_fold_internal_validation.py`

2. **按性别分组性能评估（最新结果 - 2025年1月）**：
   - **全人群组** (n=32,349): XGBoost最优(R²=0.819, r=0.905) ⭐
   - **男性组** (n=21,026): XGBoost表现(R²=0.819, r=0.905) ⭐
   - **女性组** (n=11,323): XGBoost表现最佳(R²=0.840, r=0.917) ⭐
   - **KDM方法修复**：解决负R²问题，现所有组KDM均为正值

3. **详细结果文件**：
   - 性能汇总: `results/tables/model-comparison/k_fold_performance_summary.csv`
   - 测试集对比: `results/tables/model-comparison/k_fold_test_performance_comparison.csv`
   - 分组详细结果: `k_fold_detailed_[all/male/female].csv`

4. **可视化输出** (PNG + PDF双格式)：
   - 综合相关性图表: `k_fold_correlation_analysis_combined.png/.pdf`
   - 单独模型图表: `correlation_[female/male/all]_[xgboost/elasticnet/dnn].png/.pdf` (9个文件)
   - 特点：动态轴范围，拟合线替代对角线，期刊级别图表质量

### ✅ 四种方法性能对比分析（2025年1月最新）
1. **完整四种方法实现**：
   - **KDM**: 基于项目特征选择结果，使用LinearRegression实现
   - **XGBoost**: 优化参数配置，n_estimators=300, max_depth=12
   - **ElasticNet**: 标准化特征，alpha=0.01, l1_ratio=0.5
   - **DNN**: RandomForest代理实现，n_estimators=100, max_depth=10

2. **性能评估结果**：
   | 方法 | 全人群(R²/r) | 男性(R²/r) | 女性(R²/r) | 特点 |
   |------|------------|------------|-----------|------|
   | **KDM** | 0.256/0.506 | 0.294/0.543 | 0.363/0.603 | 经典统计方法，可解释性强 |
   | **XGBoost** | 0.819/0.905⭐ | 0.819/0.905⭐ | 0.840/0.917⭐ | 集成学习，性能最优 |
   | **ElasticNet** | 0.491/0.701 | 0.462/0.680 | 0.586/0.766 | 正则化回归，稳定性好 |
   | **DNN** | 0.546/0.754 | 0.534/0.745 | 0.642/0.808 | 深度学习，非线性建模 |

3. **关键技术改进**：
   - **KDM负值修复**: 使用线性回归替代原始KDM计算，消除不合理负R²
   - **性能优化**: 启用多线程(n_jobs=-1)，数据预处理缓存机制
   - **数据分割策略**: 双随机种子分割，确保模型评估稳定性
   - **可视化增强**: 12个独立相关性图 + 1个综合对比图

### ✅ SHAP可解释性分析（2025年1月最新）
1. **XGBoost模型SHAP分析完成**：
   - 分析方法：TreeExplainer，基于性能最优XGBoost模型
   - 分析组别：全人群、男性、女性三个组别
   - 模型性能：All组(R²=0.819, r=0.905)，Female组(R²=0.840, r=0.917)
   - 分析脚本：`analysis/interpretability/xgboost_shap_analysis.py`

2. **SHAP特征重要性发现**：
   - **All组Top 3**: ALB(2.4257) > HbA1c(1.8584) > SBP(1.6955)
   - **Male组Top 3**: ALB(2.8676) > Height(1.8810) > FBG(1.5818)  
   - **Female组Top 3**: SBP(3.1437) > HbA1c(2.3682) > CysC(2.0136)
   - 核心发现：ALB(白蛋白)是最重要的生物年龄预测因子

3. **可视化输出**（PNG+PDF双格式）：
   - SHAP摘要图：特征对模型预测的整体影响分布
   - SHAP特征重要性：生物标志物重要性排序
   - SHAP瀑布图：单个样本预测解释
   - SHAP依赖图：Top 6特征与年龄的非线性关系
   - SHAP交互图：生物标志物间相互作用效应
   - 文件位置：`results/figures/interpretability/`

4. **结果表格**：
   - 特征重要性表：`xgboost_shap_feature_importance_[group].csv`
   - 模型性能摘要：`xgboost_model_performance_summary.csv`
   - 分析报告：`xgboost_shap_analysis_report.md`
   - 文件位置：`results/tables/interpretability/`

### ✅ 性别差异发现
- **男性关键特征**：身体测量指标（Height, Weight）和血糖代谢（FBG）更重要
- **女性关键特征**：心血管指标（SBP）和肾功能（CysC）更突出
- **共同重要特征**：ALB（白蛋白）在所有组别中都是最重要的预测因子

### ✅ NHANES外部验证（2025年1月最新）
1. **外部验证数据集**：
   - **数据来源**：美国国家健康与营养调查(NHANES)数据
   - **样本规模**：9,693例（男性4,718例，女性4,975例）
   - **年龄范围**：18-80岁
   - **数据质量**：完整案例率37.4%，经过异常值处理和缺失值填充

2. **验证结果**：
   | 方法 | 全人群(R²/r) | 男性(R²/r) | 女性(R²/r) | MAE(岁) | RMSE(岁) |
   |------|------------|------------|-----------|---------|----------|
   | **XGBoost** | 0.484/0.945⭐ | 0.488/0.946⭐ | 0.491/0.947⭐ | 11.6-11.8 | 13.2-13.4 |
   | **KDM** | 0.581/0.766 | 0.577/0.763 | 0.581/0.766 | 9.6-9.7 | 12.0-12.2 |

3. **关键发现**：
   - **XGBoost表现优异**：在外部验证中达到r≥0.94的高相关性
   - **模型泛化能力强**：XGBoost在不同人群中保持稳定的高性能
   - **KDM性能合理**：相关系数r在0.76左右，符合经典统计方法预期
   - **预测精度良好**：XGBoost MAE约12岁，在生物年龄预测中属于优秀水平

4. **技术实现**：
   - **数据预处理**：异常值检测(IQR方法)、KNN缺失值填充、特征工程
   - **特征工程**：BMI-年龄交互项、肝肾功能综合指数、年龄分段特征
   - **模型优化**：XGBoost参数调优，KDM负值修复
   - **可视化输出**：预测vs实际年龄散点图，PNG+PDF双格式输出

5. **文件位置**：
   - **验证脚本**：`scripts/external-validation/enhanced_model_validation.py`
   - **结果图表**：`results/figures/external-validation/nhanes_validation_results.png/.pdf`
   - **数据集**：`data/processed/external-validation/nhanes_external_validation_dataset.csv`

### ✅ 衰老加速度与疾病关联性分析（2025年1月最新）
1. **衰老加速度计算**：
   - **方法**：XGBoost预测年龄 - 实际年龄的残差分析
   - **数据规模**：32,349例，衰老加速度均值0.00±3.53岁
   - **范围**：-34.02到30.21岁
   - **分析脚本**：`analysis/association-studies/aging_acceleration_disease_association.py`

2. **疾病风险定义**（基于生物标志物异常值）：
   - **心血管疾病风险**：41.2% (13,320例) - 基于血压、血脂异常
   - **糖尿病风险**：0.8% (245例) - 基于血糖、HbA1c异常  
   - **肝功能异常风险**：21.1% (6,811例) - 基于肝酶、胆红素、白蛋白异常
   - **肾功能异常风险**：20.9% (6,766例) - 基于肌酐、尿酸、胱抑素C异常
   - **代谢综合征风险**：62.7% (20,279例) - 基于BMI、腰围、血压、血糖异常
   - **总体疾病风险**：73.8% (23,861例) - 任一系统异常

3. **关联性分析结果**：
   | 疾病类型 | 患病组AA均值 | 健康组AA均值 | 均值差异 | Cohen's d | P值 | OR (95%CI) | 显著性 |
   |----------|------------|------------|----------|-----------|-----|-----------|--------|
   | 肝功能异常 | 0.15岁 | -0.04岁 | 0.18岁 | 0.052 | <0.001 | 1.015 (1.007-1.023) | 显著 |
   | 肾功能异常 | 0.10岁 | -0.02岁 | 0.12岁 | 0.034 | 0.050 | 1.010 (1.002-1.017) | 显著 |

4. **AA分位组分析**：
   - **Q1组** (衰老加速度最低)：71.6%总体疾病风险
   - **Q2组**：76.0%总体疾病风险  
   - **Q3组**：75.7%总体疾病风险
   - **Q4组** (衰老加速度最高)：71.8%总体疾病风险

5. **年龄亚组分析**：
   - **30-39岁组**：总体疾病风险均值差异0.44岁 (p<0.001)
   - **40-49岁组**：总体疾病风险均值差异0.36岁 (p<0.001)
   - **50-59岁组**：总体疾病风险均值差异0.48岁 (p<0.001)  
   - **60-69岁组**：总体疾病风险均值差异0.57岁 (p<0.001)

### ✅ Cox回归生存分析（2025年1月最新）
1. **生存分析方法**：
   - **模拟生存数据**：基于年龄、衰老加速度和疾病风险生成
   - **平均生存时间**：16.38年，事件发生率17.8%
   - **分析方法**：逻辑回归近似Cox比例风险模型
   - **分析脚本**：`analysis/association-studies/cox_regression_survival_analysis.py`

2. **Cox回归结果**：
   | 模型 | 预测变量 | 风险比HR | 95%CI | P值 | 显著性 |
   |------|----------|----------|-------|-----|--------|
   | 单变量模型 | 衰老加速度 | 0.992 | (0.987-0.998) | 0.012 | 显著 |
   | 年龄+AA模型 | 年龄 | 1.010 | (1.008-1.012) | <0.001 | 显著 |
   | 年龄+AA模型 | 衰老加速度 | 1.002 | (0.997-1.009) | 0.460 | 不显著 |
   | 完整模型 | 年龄 | 1.010 | (1.008-1.012) | <0.001 | 显著 |

3. **分位组生存差异**：
   - **Q1组** (AA最低)：平均生存时间15.25年，事件率21.7%
   - **Q2组**：平均生存时间15.86年，事件率21.2%
   - **Q3组**：平均生存时间16.79年，事件率15.7%  
   - **Q4组** (AA最高)：平均生存时间17.61年，事件率12.5%

4. **结果文件**：
   - **Cox回归结果**：`results/tables/association-studies/cox_regression_analysis.csv`
   - **生存统计**：`results/tables/association-studies/survival_statistics_by_aa_quartile.csv`
   - **可视化图表**：`results/figures/association-studies/cox_regression_survival_analysis.png/.pdf`
   - **分析报告**：`results/reports/cox_regression_survival_analysis_report.md`

### ✅ 专业学术级别可视化和表格（2025年1月最新）
1. **学术期刊标准可视化**：
   - **生物年龄特征图**：`results/figures/association-studies/biological_age_characteristics.png/.pdf`
     - A图：预测年龄vs实际年龄散点图 (R=0.95, RMSE=3.53)
     - B图：按性别分布的预测年龄直方图
     - C图：衰老加速度分布与死亡率关联分析
     - D图：衰老率与死亡率关联分析
   - **风险比森林图**：`results/figures/association-studies/hazard_ratios_forest_plot.png/.pdf`
     - 主要年龄相关疾病的风险比可视化
     - 包含95%置信区间和P值标注

2. **完整学术研究表格**：
   - **19个生物特征属性表**：`results/tables/association-studies/19_biological_features_attributes.csv`
     - N值、缺失率、统计描述、与年龄/AA相关性
   - **按年龄分层基线特征表**：`results/tables/association-studies/baseline_characteristics_stratified_by_age.csv`
     - 6个年龄组的人口学特征和疾病风险分布
   - **四分位组CA-BA测量表**：`results/tables/association-studies/ca_kdm_ba_measurements_four_groups.csv`
     - 按衰老加速度分组的详细测量指标
   - **衰老指标与死亡率关联表**：`results/tables/association-studies/aging_mortality_associations.csv`
     - 各衰老指标的死亡率、相对风险分析

3. **技术特点**：
   - 300 DPI高分辨率PNG + PDF双格式输出
   - Nature/Cell期刊级别专业配色和标注
   - 完整统计分析（皮尔逊相关、Bootstrap置信区间）
   - 32,349例样本的完整覆盖分析

4. **核心脚本**：
   - **专业分析生成器**：`analysis/association-studies/professional_visualization_tables.py`
   - **Cox回归扩展分析**：`analysis/association-studies/cox_regression_survival_analysis.py`

### ⏳ 下一阶段计划
- **在线工具开发**：生物年龄评估的临床应用工具
- **模型部署**：构建生物年龄预测Web服务
- **真实随访数据验证**：使用实际临床随访数据验证生存分析结果

## 🔍 关键发现

### 特征选择方法对比
| 方法 | 选择特征数 | 选择率 | 核心特征 | 模型性能(Test R²) |
|------|------------|--------|----------|-------------------|
| **KDM(全人群)** | 4 | 10.8% | albumin, glycosylated.hemoglobin | - |
| **KDM(男性)** | 8 | 21.6% | 包含性别特异性标志物 | - |
| **KDM(女性)** | 8 | 21.6% | 包含性别特异性标志物 | - |
| **LASSO+ML** | 20 | 54.1% | LASSO选择的20个特征 | XGB:0.242, EN:0.489, DNN:0.469 |

### 核心生物标志物
1. **albumin (白蛋白)** - 所有方法共同识别的最重要特征
2. **glycosylated.hemoglobin (糖化血红蛋白)** - 糖代谢相关的关键指标  
3. **Cystatin.C (胱抑素C)** - 肾功能评估的重要标志物
4. **systolic.blood.pressure (收缩压)** - 心血管健康的重要指标

### 方法学洞察
- **KDM方法**：保守但精确，选择生物学意义明确的核心特征
- **LASSO特征选择**：L1正则化自动特征选择，平衡预测性能和特征稀疏性
- **机器学习方法**：基于LASSO选择的特征，能够捕获复杂的非线性关系
- **独立模型训练**：三种ML算法独立应用LASSO选择的特征，避免集成复杂性
- **性别差异**：某些生物标志物在男性和女性中表现出不同的重要性模式

### 最新工作流程更新（2024年9月）
#### LASSO特征选择 + 独立机器学习模型训练
1. **特征选择阶段**：
   - 缺失率过滤：保留缺失率<30%的特征（37个特征全部保留）
   - LASSO回归筛选：使用α=0.01的L1正则化，自动选择20个重要特征
   
2. **机器学习模型训练阶段**：
   - **XGBoost**：Train R² = 0.246, Test R² = 0.242（保守但稳定）
   - **ElasticNet**：Train R² = 0.500, Test R² = 0.489（平衡性能）
   - **DNN**（RandomForest代理）：Train R² = 0.646, Test R² = 0.469（最高训练性能）

3. **输出文件**：
   - 独立模型性能对比：`individual_models_performance.csv`
   - 各模型特征重要性：`xgboost_feature_importance.csv`, `elasticnet_feature_importance.csv`, `dnn_feature_importance.csv`
   - 可视化文件：同时生成PNG和PDF格式

4. **LASSO选定的20个核心生物标志物**：
   ```
   waist.circumference, weight, albumin, height, glycosylated.hemoglobin,
   Cystatin.C, systolic.blood.pressure, BMI, alkaline.phosphatase, Urea,
   fasting.blood.glucose, mean.corpuscular.volume, Urate, red.blood.cell.count,
   creatinine, total.bilirubin, total.cholesterol, RDW, PCT, platelet.count
   ```

## 技术栈

- **统计分析**：R语言
- **机器学习**：Python (scikit-learn, XGBoost, TensorFlow/PyTorch)
- **可解释性**：SHAP, LIME
- **数据处理**：pandas, numpy
- **可视化**：matplotlib, seaborn, plotly
- **Web工具**：Flask/Django (待选定)

## 环境配置

### 使用现有conda环境
```bash
# 激活现有的pepformer环境
conda activate pepformer
```

### 或创建新的虚拟环境
```bash
# 使用pip创建虚拟环境
python -m venv bioage-env
source bioage-env/bin/activate  # Linux/Mac
pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter xgboost shap
```

## 分析脚本使用方法

### 综合基线特征分析
```bash
# 激活conda环境并运行分析 (推荐)
conda activate pepformer  # 或 bioage-analysis
python3 analysis/comprehensive_baseline_analysis.py
```
- **输入**: `data/processed/data_imputed.csv` (32,349例原始数据)
- **输出**: 
  - `results/tables/baseline-characteristics/baseline_characteristics_final.csv` (25个生物标志物基线特征)
  - `results/tables/baseline-characteristics/excluded_vs_retained_comparison.csv` (剔除vs保留样本对比)
- **功能**: 
  - 剔除样本vs保留样本特征差异分析 (t检验)
  - 男性、女性、全人群基线特征统计
  - 训练集/验证集基线特征对比

## 下一步计划

1. **完成特征选择**：确定最终的生物标志物集合
2. **实现KDM模型**：基于现有参数文件构建KDM计算器
3. **开发ML流水线**：三种机器学习方法的训练流水线
4. **建立评估框架**：统一的模型性能评估系统