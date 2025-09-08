#!/usr/bin/env python3
"""
NHANES数据处理器 - 构建适合生物年龄验证的外部数据库
整理已下载的NHANES数据文件，提取匹配本项目的生物标志物

Author: Biological Age Clock Research Team
Date: 2025-01-15
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class NHANESProcessor:
    def __init__(self):
        """初始化NHANES数据处理器"""
        self.data_dir = Path('data/raw/external-validation/nhanes')
        self.output_dir = Path('data/processed/external-validation')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # NHANES文件映射 (基于新下载的正确文件)
        self.nhanes_files = {
            'demographics': 'P_DEMO.xpt',       # 人口统计学: 年龄、性别
            'body_measures': 'P_BMX.xpt',       # 身体测量: 身高、体重、BMI、腰围
            'blood_pressure': 'P_BPXO.xpt',     # 血压测量
            'complete_blood_count': 'P_CBC.xpt', # 血常规: 血红蛋白、红细胞、血小板等
            'biochemistry_profile': 'P_BIOPRO.xpt', # 标准生化profile: 白蛋白、肌酐、尿素氮、尿酸、胆红素、ALP等
            'cholesterol': 'P_TCHOL.xpt',       # 总胆固醇
            'hdl_cholesterol': 'P_HDL.xpt',     # HDL胆固醇
            'triglycerides': 'P_TRIGLY.xpt',    # 甘油三酯和LDL
            'glucose': 'P_GLU.xpt',             # 血糖
            'glycohemoglobin': 'P_GHB.xpt',     # 糖化血红蛋白
            'crp': 'P_HSCRP.xpt',               # C反应蛋白
            'insulin': 'P_INS.xpt',             # 胰岛素
            'ferritin': 'P_FERTIN.xpt',         # 铁蛋白
        }
        
        # 项目所需的20个LASSO特征
        self.target_features = [
            'waist.circumference', 'weight', 'albumin', 'height', 'glycosylated.hemoglobin',
            'Cystatin.C', 'systolic.blood.pressure', 'BMI', 'alkaline.phosphatase', 'Urea',
            'fasting.blood.glucose', 'mean.corpuscular.volume', 'Urate', 'red.blood.cell.count',
            'creatinine', 'total.bilirubin', 'total.cholesterol', 'RDW', 'PCT', 'platelet.count'
        ]
        
        # NHANES变量名到项目特征名的映射
        self.feature_mapping = {
            # 基本信息 (P_DEMO)
            'SEQN': 'ID',
            'RIDAGEYR': 'Age',
            'RIAGENDR': 'Sex',  # 1=Male, 2=Female
            
            # 身体测量 (P_BMX)
            'BMXWT': 'weight',                    # Weight (kg)
            'BMXHT': 'height',                    # Height (cm)
            'BMXBMI': 'BMI',                      # BMI (kg/m²)
            'BMXWAIST': 'waist.circumference',    # Waist circumference (cm)
            
            # 血压 (P_BPXO)
            'BPXOSY1': 'systolic.blood.pressure',    # Systolic BP
            'BPXODI1': 'diastolic.blood.pressure',   # Diastolic BP
            
            # 血常规 (P_CBC)
            'LBXHGB': 'hemoglobin',                 # Hemoglobin (g/dL)
            'LBXRBCSI': 'red.blood.cell.count',     # RBC count (million cells/uL)
            'LBXPLTSI': 'platelet.count',           # Platelet count (1000 cells/uL)
            'LBXMCVSI': 'mean.corpuscular.volume',  # MCV (fL)
            'LBXRDW': 'RDW',                        # RDW (%)
            'LBXMPSI': 'PCT',                       # Mean Platelet Volume (可作为PCT替代)
            'LBXHCT': 'hematocrit',                 # Hematocrit (%)
            
            # 生化指标 (P_BIOPRO) - 这里是关键的新增内容!
            'LBXSAL': 'albumin',                    # 白蛋白 (g/dL)
            'LBXSCR': 'creatinine',                 # 肌酐 (mg/dL) 
            'LBXSBU': 'Urea',                       # 尿素氮/BUN (mg/dL)
            'LBXSUA': 'Urate',                      # 尿酸 (mg/dL)
            'LBXSTB': 'total.bilirubin',           # 总胆红素 (mg/dL)
            'LBXSAPSI': 'alkaline.phosphatase',     # 碱性磷酸酶 (U/L)
            'LBXSGL': 'fasting.blood.glucose',      # 血糖 (mg/dL) - 来自BIOPRO
            'LBXSASSI': 'AST',                      # AST (U/L)
            'LBXSGTSI': 'GGT',                      # GGT (U/L)
            
            # 胆固醇 (P_TCHOL)
            'LBXTC': 'total.cholesterol',           # Total cholesterol (mg/dL)
            
            # HDL胆固醇 (P_HDL)
            'LBDHDD': 'high.density.lipoprotein',   # HDL-C (mg/dL)
            
            # 甘油三酯和LDL (P_TRIGLY)
            'LBXTR': 'triglycerides',               # 甘油三酯 (mg/dL)
            'LBDLDL': 'low.density.lipoprotein',    # LDL-C (mg/dL)
            
            # 血糖 (P_GLU) - 如果BIOPRO中没有的话使用这个
            'LBXGLU': 'fasting.blood.glucose.alt',  # Glucose (mg/dL)
            
            # 糖化血红蛋白 (P_GHB)
            'LBXGH': 'glycosylated.hemoglobin',     # HbA1c (%)
            
            # C反应蛋白 (P_HSCRP)
            'LBXHSCRP': 'C.reactive.protein',       # hs-CRP (mg/L)
            
            # 胰岛素 (P_INS)
            'LBXIN': 'insulin',                     # Insulin (uU/mL)
            
            # 铁蛋白 (P_FERTIN)
            'LBXFER': 'ferritin',                   # Ferritin (ng/mL)
        }
        
        # 单位转换函数 (NHANES -> 项目标准单位)
        self.unit_conversions = {
            # 胆固醇: mg/dL -> mmol/L
            'total.cholesterol': lambda x: x / 38.67,
            'high.density.lipoprotein': lambda x: x / 38.67,
            'low.density.lipoprotein': lambda x: x / 38.67,
            
            # 甘油三酯: mg/dL -> mmol/L
            'triglycerides': lambda x: x / 88.57,
            
            # 血糖: mg/dL -> mmol/L  
            'fasting.blood.glucose': lambda x: x / 18.0182,
            'fasting.blood.glucose.alt': lambda x: x / 18.0182,
            
            # 血红蛋白: g/dL -> g/L
            'hemoglobin': lambda x: x * 10,
            
            # 血小板: 1000 cells/uL -> cells/uL
            'platelet.count': lambda x: x * 1000,
            
            # 生化指标单位转换 (保持医学标准单位)
            # 白蛋白: g/dL -> g/L
            'albumin': lambda x: x * 10,
            
            # 肌酐: mg/dL -> umol/L 
            'creatinine': lambda x: x * 88.4,
            
            # 尿素氮: mg/dL -> mmol/L
            'Urea': lambda x: x / 2.8,
            
            # 尿酸: mg/dL -> umol/L
            'Urate': lambda x: x * 59.48,
            
            # 总胆红素: mg/dL -> umol/L
            'total.bilirubin': lambda x: x * 17.1,
            
            # 其他指标保持原单位 (ALP: U/L, AST: U/L, GGT: U/L 等)
        }
        
        self.loaded_data = {}
        
    def load_nhanes_file(self, filepath):
        """加载单个NHANES XPT文件"""
        try:
            data = pd.read_sas(filepath, format='xport')
            print(f"  ✅ Loaded {filepath.name}: {len(data)} records, {len(data.columns)} columns")
            return data
        except Exception as e:
            print(f"  ❌ Failed to load {filepath.name}: {e}")
            return None
    
    def load_all_data(self):
        """加载所有NHANES数据文件"""
        print("📖 Loading NHANES Data Files...")
        print("="*40)
        
        for category, filename in self.nhanes_files.items():
            filepath = self.data_dir / filename
            
            if filepath.exists():
                print(f"\\n📊 Loading {category} ({filename})...")
                data = self.load_nhanes_file(filepath)
                if data is not None:
                    self.loaded_data[category] = data
            else:
                print(f"⚠️  {category} file not found: {filename}")
        
        print(f"\\n✅ Successfully loaded {len(self.loaded_data)} data files")
        return len(self.loaded_data) > 0
    
    def explore_data_structure(self):
        """探索数据结构，寻找项目需要的特征"""
        print("\\n🔍 Exploring Data Structure...")
        print("="*35)
        
        all_columns = {}
        
        for category, data in self.loaded_data.items():
            print(f"\\n📁 {category}:")
            print(f"   Records: {len(data):,}")
            print(f"   Columns: {len(data.columns)}")
            
            # 显示前10个列名
            cols = list(data.columns)[:10]
            print(f"   Sample columns: {cols}")
            
            # 寻找可能匹配的特征
            matching_cols = []
            for col in data.columns:
                if col in self.feature_mapping:
                    matching_cols.append(f"{col} -> {self.feature_mapping[col]}")
            
            if matching_cols:
                print(f"   🎯 Matching features: {matching_cols[:5]}...")
                all_columns[category] = matching_cols
        
        return all_columns
    
    def merge_datasets(self):
        """合并所有数据集"""
        print("\\n🔗 Merging NHANES Datasets...")
        print("="*30)
        
        if 'demographics' not in self.loaded_data:
            print("❌ Demographics data required but not available")
            return None
        
        # 从人口统计学数据开始
        merged = self.loaded_data['demographics'].copy()
        print(f"Starting with demographics: {len(merged):,} records")
        
        # 逐一合并其他数据集
        for category, data in self.loaded_data.items():
            if category == 'demographics':
                continue
                
            before_count = len(merged)
            
            # 处理重复列名，只保留SEQN和数据列
            data_cols = [col for col in data.columns if col != 'SEQN']
            data_clean = data[['SEQN'] + data_cols].copy()
            
            # 使用suffixes处理潜在的列名冲突
            merged = merged.merge(data_clean, on='SEQN', how='left', suffixes=('', f'_{category}'))
            after_count = len(merged)
            
            print(f"  + {category}: {before_count:,} -> {after_count:,} records")
        
        print(f"\\n✅ Final merged dataset: {len(merged):,} records, {len(merged.columns)} columns")
        return merged
    
    def extract_project_features(self, merged_data):
        """提取项目所需特征"""
        print("\\n🎯 Extracting Project Features...")
        print("="*32)
        
        project_data = pd.DataFrame()
        mapped_features = []
        missing_features = []
        
        # 特征映射
        for nhanes_col, project_col in self.feature_mapping.items():
            if nhanes_col in merged_data.columns:
                project_data[project_col] = merged_data[nhanes_col]
                mapped_features.append(f"{nhanes_col} -> {project_col}")
                print(f"  ✅ {nhanes_col} -> {project_col}")
            else:
                missing_features.append(f"{nhanes_col} -> {project_col}")
                print(f"  ⚠️  Missing: {nhanes_col} -> {project_col}")
        
        print(f"\\n📊 Mapping Summary:")
        print(f"  ✅ Mapped: {len(mapped_features)} features")
        print(f"  ⚠️  Missing: {len(missing_features)} features")
        
        return project_data, mapped_features, missing_features
    
    def convert_units_and_encodings(self, project_data):
        """单位转换和编码转换"""
        print("\\n🔄 Converting Units and Encodings...")
        print("="*37)
        
        converted_data = project_data.copy()
        
        # 性别编码转换: 1=Male, 2=Female -> 1=Male, 0=Female
        if 'Sex' in converted_data.columns:
            converted_data['Sex'] = converted_data['Sex'].map({1: 1, 2: 0})
            print("  ✅ Gender encoding: NHANES(1=M,2=F) -> Project(1=M,0=F)")
        
        # 单位转换
        for feature, conversion_func in self.unit_conversions.items():
            if feature in converted_data.columns:
                # 只转换非空值
                mask = converted_data[feature].notna()
                if mask.any():
                    old_values = converted_data.loc[mask, feature].copy()
                    converted_data.loc[mask, feature] = conversion_func(old_values)
                    print(f"  ✅ Converted {feature} units")
        
        return converted_data
    
    def filter_and_clean_data(self, converted_data):
        """数据过滤和清理"""
        print("\\n🧹 Filtering and Cleaning Data...")
        print("="*32)
        
        # 年龄过滤 (18-80岁)
        if 'Age' in converted_data.columns:
            before_count = len(converted_data)
            converted_data = converted_data[
                (converted_data['Age'] >= 18) & (converted_data['Age'] <= 80)
            ]
            after_count = len(converted_data)
            print(f"  ✅ Age filtering (18-80): {before_count:,} -> {after_count:,}")
        
        # 移除全部为空的特征
        before_cols = len(converted_data.columns)
        converted_data = converted_data.dropna(axis=1, how='all')
        after_cols = len(converted_data.columns)
        
        if before_cols > after_cols:
            print(f"  ✅ Removed empty columns: {before_cols} -> {after_cols}")
        
        return converted_data
    
    def analyze_feature_coverage(self, final_data):
        """分析特征覆盖率"""
        print("\\n📈 Feature Coverage Analysis...")
        print("="*30)
        
        # 项目目标特征覆盖率
        available_target_features = [f for f in self.target_features if f in final_data.columns]
        coverage_rate = len(available_target_features) / len(self.target_features) * 100
        
        print(f"\\n🎯 Target Feature Coverage: {len(available_target_features)}/{len(self.target_features)} ({coverage_rate:.1f}%)")
        print("\\nAvailable target features:")
        for feature in available_target_features:
            missing_rate = final_data[feature].isnull().mean() * 100
            print(f"  ✅ {feature}: {missing_rate:.1f}% missing")
        
        print("\\nMissing target features:")
        missing_target_features = [f for f in self.target_features if f not in final_data.columns]
        for feature in missing_target_features:
            print(f"  ❌ {feature}")
        
        # 数据质量统计
        print(f"\\n📊 Data Quality Statistics:")
        print(f"  Total samples: {len(final_data):,}")
        print(f"  Total features: {len(final_data.columns)}")
        print(f"  Complete cases: {final_data.dropna().shape[0]:,}")
        
        if 'Age' in final_data.columns:
            print(f"  Age range: {final_data['Age'].min():.0f}-{final_data['Age'].max():.0f} years")
            print(f"  Mean age: {final_data['Age'].mean():.1f} years")
        
        if 'Sex' in final_data.columns:
            male_count = (final_data['Sex'] == 1).sum()
            female_count = (final_data['Sex'] == 0).sum()
            print(f"  Gender: Male {male_count:,} ({male_count/len(final_data)*100:.1f}%), Female {female_count:,} ({female_count/len(final_data)*100:.1f}%)")
        
        return coverage_rate, available_target_features, missing_target_features
    
    def save_external_validation_dataset(self, final_data):
        """保存外部验证数据集"""
        print("\\n💾 Saving External Validation Dataset...")
        print("="*38)
        
        # 保存主数据集
        output_path = self.output_dir / 'nhanes_external_validation_dataset.csv'
        final_data.to_csv(output_path, index=False)
        print(f"✅ Dataset saved: {output_path}")
        
        # 保存特征映射文件
        mapping_path = self.output_dir / 'nhanes_feature_mapping.csv'
        mapping_df = pd.DataFrame([
            {'NHANES_Variable': nhanes_col, 'Project_Feature': project_col, 
             'Available': project_col in final_data.columns}
            for nhanes_col, project_col in self.feature_mapping.items()
        ])
        mapping_df.to_csv(mapping_path, index=False)
        print(f"✅ Feature mapping saved: {mapping_path}")
        
        # 保存数据摘要
        summary_path = self.output_dir / 'nhanes_validation_summary.csv'
        summary_data = {
            'Metric': [
                'Total_Samples', 'Total_Features', 'Complete_Cases',
                'Age_Available', 'Sex_Available', 'Min_Age', 'Max_Age', 'Mean_Age',
                'Male_Count', 'Female_Count', 'Target_Features_Available', 'Coverage_Rate'
            ],
            'Value': [
                len(final_data),
                len(final_data.columns),
                final_data.dropna().shape[0],
                final_data['Age'].count() if 'Age' in final_data.columns else 0,
                final_data['Sex'].count() if 'Sex' in final_data.columns else 0,
                final_data['Age'].min() if 'Age' in final_data.columns else 0,
                final_data['Age'].max() if 'Age' in final_data.columns else 0,
                final_data['Age'].mean() if 'Age' in final_data.columns else 0,
                (final_data['Sex'] == 1).sum() if 'Sex' in final_data.columns else 0,
                (final_data['Sex'] == 0).sum() if 'Sex' in final_data.columns else 0,
                len([f for f in self.target_features if f in final_data.columns]),
                len([f for f in self.target_features if f in final_data.columns]) / len(self.target_features) * 100
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(summary_path, index=False)
        print(f"✅ Summary saved: {summary_path}")
        
        return output_path
    
    def process_nhanes_data(self):
        """完整的NHANES数据处理流程"""
        print("🏥 NHANES External Validation Dataset Builder")
        print("="*50)
        
        # 步骤1: 加载数据
        if not self.load_all_data():
            print("❌ No data files could be loaded")
            return None
        
        # 步骤2: 探索数据结构
        matching_cols = self.explore_data_structure()
        
        # 步骤3: 合并数据集
        merged_data = self.merge_datasets()
        if merged_data is None:
            return None
        
        # 步骤4: 提取项目特征
        project_data, mapped_features, missing_features = self.extract_project_features(merged_data)
        
        # 步骤5: 单位转换和编码
        converted_data = self.convert_units_and_encodings(project_data)
        
        # 步骤6: 数据过滤和清理
        final_data = self.filter_and_clean_data(converted_data)
        
        # 步骤7: 分析特征覆盖率
        coverage_rate, available_features, missing_features = self.analyze_feature_coverage(final_data)
        
        # 步骤8: 保存数据集
        output_path = self.save_external_validation_dataset(final_data)
        
        return output_path, final_data, coverage_rate

def main():
    """主函数"""
    processor = NHANESProcessor()
    
    result = processor.process_nhanes_data()
    
    if result is None:
        print("\\n❌ NHANES data processing failed")
        return
    
    output_path, final_data, coverage_rate = result
    
    print("\\n" + "="*50)
    print("✅ NHANES External Validation Dataset Ready!")
    print("="*50)
    print(f"📁 Location: {output_path}")
    print(f"📊 Samples: {len(final_data):,}")
    print(f"🎯 Feature Coverage: {coverage_rate:.1f}%")
    
    if coverage_rate >= 80:
        print("🎉 Excellent coverage! Ready for high-quality external validation!")
    elif coverage_rate >= 60:
        print("✅ Good coverage! Suitable for external validation!")
    else:
        print("⚠️  Limited coverage. Consider supplementing with additional features.")
    
    print("="*50)

if __name__ == "__main__":
    main()