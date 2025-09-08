#!/usr/bin/env python3
"""
NHANES 2017-March 2020 Prepandemic Data Downloader (Fixed Version)
基于正确的CDC NHANES数据页面下载生物年龄验证需要的数据

数据来源: https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx
"""

import pandas as pd
import numpy as np
import requests
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class NHANESDownloaderFixed:
    def __init__(self):
        """初始化NHANES下载器"""
        self.base_url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018"
        self.output_dir = Path('data/raw/external-validation/nhanes')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 基于CDC官网的正确数据文件 (2017-March 2020 Prepandemic)
        self.data_files = {
            # 人口统计学数据 (年龄、性别等)
            'demographics': {
                'file': 'P_DEMO.XPT',
                'url': f'{self.base_url}/P_DEMO.XPT',
                'description': 'Demographics - age, gender, race'
            },
            
            # 身体测量数据 (身高、体重、BMI、腰围)
            'body_measures': {
                'file': 'P_BMX.XPT',
                'url': f'{self.base_url}/P_BMX.XPT', 
                'description': 'Body Measures - height, weight, BMI, waist circumference'
            },
            
            # 血压数据 (收缩压、舒张压)
            'blood_pressure': {
                'file': 'P_BPXO.XPT',
                'url': f'{self.base_url}/P_BPXO.XPT',
                'description': 'Blood Pressure - oscillometric measurement'
            },
            
            # 标准生化指标 (白蛋白、血糖、肌酐、尿酸等)
            'biochemistry': {
                'file': 'P_BIOPRO.XPT',
                'url': f'{self.base_url}/P_BIOPRO.XPT',
                'description': 'Standard Biochemistry Profile'
            },
            
            # 血脂指标 (总胆固醇、甘油三酯、HDL、LDL)
            'lipids': {
                'file': 'P_TRIGLY.XPT',
                'url': f'{self.base_url}/P_TRIGLY.XPT',
                'description': 'Cholesterol - Total & HDL'
            },
            
            # 血常规 (血红蛋白、红细胞、血小板等)
            'complete_blood_count': {
                'file': 'P_CBC.XPT',
                'url': f'{self.base_url}/P_CBC.XPT',
                'description': 'Complete Blood Count'
            },
            
            # 糖化血红蛋白
            'glycohemoglobin': {
                'file': 'P_GHB.XPT',
                'url': f'{self.base_url}/P_GHB.XPT',
                'description': 'Glycohemoglobin (HbA1c)'
            },
            
            # C反应蛋白
            'crp': {
                'file': 'P_HSCRP.XPT',
                'url': f'{self.base_url}/P_HSCRP.XPT',
                'description': 'High-Sensitivity C-Reactive Protein'
            }
        }
        
        # 生物年龄相关特征映射
        self.feature_mapping = {
            # 基本信息
            'SEQN': 'ID',
            'RIDAGEYR': 'Age',
            'RIAGENDR': 'Sex',  # 1=Male, 2=Female -> 转换为 1=Male, 0=Female
            
            # 身体测量 (P_BMX)
            'BMXWT': 'weight',                    # Weight (kg)
            'BMXHT': 'height',                    # Height (cm)
            'BMXBMI': 'BMI',                      # BMI (kg/m²)
            'BMXWAIST': 'waist.circumference',    # Waist circumference (cm)
            
            # 血压 (P_BPXO) - 取第一次测量值
            'BPXOSY1': 'systolic.blood.pressure',   # Systolic BP (mmHg)
            'BPXODI1': 'diastolic.blood.pressure',  # Diastolic BP (mmHg)
            
            # 生化指标 (P_BIOPRO)
            'LBXSALB': 'albumin',                    # Albumin (g/dL) -> g/L
            'LBXSGL': 'fasting.blood.glucose',      # Glucose (mg/dL) -> mmol/L
            'LBXSCR': 'creatinine',                 # Creatinine (mg/dL) -> umol/L
            'LBXSUA': 'Urate',                      # Uric acid (mg/dL) -> umol/L
            'LBXSTB': 'total.bilirubin',           # Total bilirubin (mg/dL) -> umol/L
            'LBXSAPB': 'alkaline.phosphatase',      # Alkaline phosphatase (U/L)
            'LBXSBU': 'Urea',                       # BUN (mg/dL) -> mmol/L
            
            # 血脂 (P_TRIGLY)
            'LBXTC': 'total.cholesterol',           # Total cholesterol (mg/dL) -> mmol/L
            'LBXTR': 'triglycerides',               # Triglycerides (mg/dL) -> mmol/L
            'LBDHDD': 'high.density.lipoprotein',   # HDL (mg/dL) -> mmol/L
            'LBDLDL': 'low.density.lipoprotein',    # LDL (mg/dL) -> mmol/L
            
            # 血常规 (P_CBC)
            'LBXHGB': 'hemoglobin',                 # Hemoglobin (g/dL) -> g/L
            'LBXRBC': 'red.blood.cell.count',       # RBC count (million cells/uL)
            'LBXPLTSI': 'platelet.count',           # Platelet count (1000 cells/uL) -> cells/uL
            'LBXMCVSI': 'mean.corpuscular.volume',  # MCV (fL)
            'LBXRDW': 'RDW',                        # RDW (%)
            'LBXPCR': 'PCT',                        # Plateletcrit (%)
            
            # 糖化血红蛋白 (P_GHB)
            'LBXGH': 'glycosylated.hemoglobin',     # HbA1c (%)
            
            # C反应蛋白 (P_HSCRP)
            'LBXHSCRP': 'C.reactive.protein',       # hs-CRP (mg/L)
        }
    
    def download_file(self, url, filename):
        """下载单个文件"""
        filepath = self.output_dir / filename
        
        if filepath.exists():
            file_size = filepath.stat().st_size
            if file_size > 50000:  # 大于50KB说明是真实数据文件
                print(f"  ✅ {filename} already exists ({file_size:,} bytes)")
                return True
            else:
                print(f"  🔄 {filename} exists but too small, re-downloading...")
                filepath.unlink()
        
        try:
            print(f"  📥 Downloading {filename}...")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=120)
            response.raise_for_status()
            
            # 检查是否是HTML页面（404错误页面）
            if response.headers.get('content-type', '').startswith('text/html'):
                print(f"  ❌ {filename}: Received HTML page instead of data file")
                return False
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            file_size = len(response.content)
            if file_size > 50000:
                print(f"  ✅ {filename} downloaded successfully ({file_size:,} bytes)")
                return True
            else:
                print(f"  ❌ {filename}: File too small ({file_size} bytes), likely error page")
                return False
                
        except Exception as e:
            print(f"  ❌ Failed to download {filename}: {e}")
            return False
    
    def download_all_files(self):
        """下载所有必要的NHANES文件"""
        print("🔽 Downloading NHANES 2017-March 2020 Prepandemic Data...")
        print("="*60)
        
        success_count = 0
        failed_files = []
        
        for category, file_info in self.data_files.items():
            print(f"\\n📁 {category}: {file_info['description']}")
            success = self.download_file(file_info['url'], file_info['file'])
            if success:
                success_count += 1
            else:
                failed_files.append((category, file_info['file']))
        
        total_files = len(self.data_files)
        print(f"\\n📊 Download Summary: {success_count}/{total_files} files successful")
        
        if failed_files:
            print("\\n❌ Failed downloads:")
            for category, filename in failed_files:
                print(f"  - {category}: {filename}")
        
        return success_count >= total_files // 2  # 至少一半文件成功
    
    def load_xpt_data(self):
        """加载所有XPT数据文件"""
        print("\\n📖 Loading NHANES Data Files...")
        print("="*40)
        
        dataframes = {}
        
        for category, file_info in self.data_files.items():
            filepath = self.output_dir / file_info['file']
            
            if not filepath.exists():
                print(f"  ⚠️  {category}: File not found")
                continue
            
            try:
                print(f"  📊 Loading {category}...")
                df = pd.read_sas(filepath, format='xport')
                dataframes[category] = df
                print(f"     ✅ {len(df)} records, {len(df.columns)} columns")
                
            except Exception as e:
                print(f"     ❌ Failed to load: {e}")
        
        return dataframes
    
    def merge_and_process_data(self, dataframes):
        """合并和处理NHANES数据"""
        print("\\n🔗 Merging and Processing Data...")
        print("="*35)
        
        if 'demographics' not in dataframes:
            print("❌ Demographics data required but not available")
            return None
        
        # 从人口统计学数据开始
        merged_data = dataframes['demographics'].copy()
        print(f"Starting with demographics: {len(merged_data)} records")
        
        # 合并其他数据
        for category, df in dataframes.items():
            if category == 'demographics':
                continue
                
            before_count = len(merged_data)
            merged_data = merged_data.merge(df, on='SEQN', how='left')
            after_count = len(merged_data)
            
            print(f"  + {category}: {before_count} -> {after_count} records")
        
        print(f"\\nMerged dataset: {len(merged_data)} records, {len(merged_data.columns)} columns")
        
        # 单位转换
        converted_data = self.convert_units(merged_data)
        
        # 特征映射
        project_data = self.map_features(converted_data)
        
        return project_data
    
    def convert_units(self, data):
        """单位转换"""
        print("\\n🔄 Converting Units...")
        
        converted = data.copy()
        
        conversions = {
            # 白蛋白: g/dL -> g/L
            'LBXSALB': lambda x: x * 10,
            # 血糖: mg/dL -> mmol/L
            'LBXSGL': lambda x: x / 18.0182,
            # 肌酐: mg/dL -> umol/L
            'LBXSCR': lambda x: x * 88.4,
            # 尿酸: mg/dL -> umol/L
            'LBXSUA': lambda x: x * 59.48,
            # 总胆红素: mg/dL -> umol/L
            'LBXSTB': lambda x: x * 17.1,
            # BUN: mg/dL -> mmol/L
            'LBXSBU': lambda x: x / 2.8,
            # 胆固醇: mg/dL -> mmol/L
            'LBXTC': lambda x: x / 38.67,
            'LBDHDD': lambda x: x / 38.67,
            'LBDLDL': lambda x: x / 38.67,
            # 甘油三酯: mg/dL -> mmol/L
            'LBXTR': lambda x: x / 88.57,
            # 血红蛋白: g/dL -> g/L
            'LBXHGB': lambda x: x * 10,
            # 血小板: 1000 cells/uL -> cells/uL
            'LBXPLTSI': lambda x: x * 1000,
        }
        
        for col, func in conversions.items():
            if col in converted.columns:
                mask = converted[col].notna()
                if mask.any():
                    converted.loc[mask, col] = func(converted.loc[mask, col])
                    print(f"  ✅ Converted {col}")
        
        return converted
    
    def map_features(self, data):
        """特征映射"""
        print("\\n🗺️  Mapping Features...")
        
        project_data = pd.DataFrame()
        mapped_count = 0
        
        for nhanes_col, project_col in self.feature_mapping.items():
            if nhanes_col in data.columns:
                project_data[project_col] = data[nhanes_col]
                mapped_count += 1
                print(f"  ✅ {nhanes_col} -> {project_col}")
            else:
                print(f"  ⚠️  Missing: {nhanes_col} -> {project_col}")
        
        # 性别转换: 1=Male, 2=Female -> 1=Male, 0=Female
        if 'Sex' in project_data.columns:
            project_data['Sex'] = project_data['Sex'].map({1: 1, 2: 0})
            print("  ✅ Gender encoding converted")
        
        # 年龄过滤
        if 'Age' in project_data.columns:
            before = len(project_data)
            project_data = project_data[(project_data['Age'] >= 18) & (project_data['Age'] <= 80)]
            after = len(project_data)
            print(f"  ✅ Age filtering: {before} -> {after} (18-80 years)")
        
        print(f"\\nMapped {mapped_count} features successfully")
        return project_data
    
    def save_dataset(self, project_data):
        """保存数据集"""
        print("\\n💾 Saving NHANES External Validation Dataset...")
        
        # 保存主数据集
        output_path = Path('data/processed/external-validation/nhanes_external_validation_dataset.csv')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        project_data.to_csv(output_path, index=False)
        print(f"✅ Dataset saved: {output_path}")
        
        # 数据质量报告
        print("\\n📊 Dataset Quality Report:")
        print(f"  Total samples: {len(project_data):,}")
        print(f"  Total features: {len(project_data.columns)}")
        
        if 'Age' in project_data.columns:
            print(f"  Age range: {project_data['Age'].min():.0f}-{project_data['Age'].max():.0f} years")
        
        if 'Sex' in project_data.columns:
            male_count = (project_data['Sex'] == 1).sum()
            female_count = (project_data['Sex'] == 0).sum()
            print(f"  Gender: Male {male_count:,}, Female {female_count:,}")
        
        # 特征可用性
        print("\\n📈 Feature Availability:")
        missing_rates = project_data.isnull().mean() * 100
        good_features = missing_rates[missing_rates < 20].sort_values()
        
        for feature, missing_rate in good_features.items():
            print(f"  {feature}: {missing_rate:.1f}% missing")
        
        return output_path

def main():
    """主函数"""
    print("🏥 NHANES 2017-March 2020 External Validation Dataset Builder")
    print("="*65)
    
    downloader = NHANESDownloaderFixed()
    
    # 步骤1: 下载数据
    if not downloader.download_all_files():
        print("\\n❌ Download failed or insufficient files downloaded")
        print("💡 Continuing with available files...")
    
    # 步骤2: 加载数据
    dataframes = downloader.load_xpt_data()
    
    if not dataframes:
        print("\\n❌ No data files could be loaded")
        return
    
    # 步骤3: 合并和处理
    project_data = downloader.merge_and_process_data(dataframes)
    
    if project_data is None or len(project_data) == 0:
        print("\\n❌ Data processing failed")
        return
    
    # 步骤4: 保存数据集
    output_path = downloader.save_dataset(project_data)
    
    print("\\n" + "="*65)
    print("✅ NHANES External Validation Dataset Created!")
    print(f"📁 Location: {output_path}")
    print("🎯 Ready for high-coverage external validation!")
    print("="*65)

if __name__ == "__main__":
    main()