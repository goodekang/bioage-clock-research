#!/usr/bin/env python3
"""
生物标志物英文缩写映射表
将当前使用的变量名映射为标准英文缩写
"""

# 生物标志物英文缩写映射表
BIOMARKER_ABBREVIATIONS = {
    # 基本信息
    'ID': 'ID',
    'CA': 'Age',  # Chronological Age 
    'Sex': 'Sex',
    
    # 身体测量指标
    'weight': 'Weight',
    'height': 'Height', 
    'BMI': 'BMI',
    'waist.circumference': 'WC',  # Waist Circumference
    'systolic.blood.pressure': 'SBP',  # Systolic Blood Pressure
    'diastolic.blood.pressure': 'DBP',  # Diastolic Blood Pressure
    
    # 核心血液生化指标 - 使用标准医学缩写
    'albumin': 'ALB',  # Albumin
    'glutamic.pyruvic.transamise': 'ALT',  # Alanine Aminotransferase
    'glutamyl.transpeptidase': 'GGT',  # Gamma-Glutamyl Transferase
    'creatinine': 'CREA',  # Creatinine
    'Cystatin.C': 'CysC',  # Cystatin C
    'Urate': 'UA',  # Uric Acid
    'triglycerides': 'TG',  # Triglycerides
    'total.cholesterol': 'TC',  # Total Cholesterol
    'high.density.lipoprotein': 'HDL-C',  # HDL Cholesterol
    'low.density.lipoprotein': 'LDL-C',  # LDL Cholesterol
    'glycosylated.hemoglobin': 'HbA1c',  # Glycosylated Hemoglobin
    'fasting.blood.glucose': 'FBG',  # Fasting Blood Glucose
    
    # 其他血液指标
    'globulin': 'GLOB',  # Globulin
    'total.bilirubin': 'TBIL',  # Total Bilirubin
    'red.blood.cell.count': 'RBC',  # Red Blood Cell Count
    'white.blood.cell.count': 'WBC',  # White Blood Cell Count
    'hemoglobin': 'HGB',  # Hemoglobin
    'mean.corpuscular.volume': 'MCV',  # Mean Corpuscular Volume
    'neutrophil.count': 'NEU#',  # Neutrophil Count
    'lymphocyte': 'LYM%',  # Lymphocyte Percentage
    'lymphocyte.count': 'LYM#',  # Lymphocyte Count
    'MCHC': 'MCHC',  # Mean Corpuscular Hemoglobin Concentration
    'platelet.count': 'PLT',  # Platelet Count
    'neutrophils': 'NEU%',  # Neutrophil Percentage
    'RDW': 'RDW',  # Red Cell Distribution Width
    'hematocrit': 'HCT',  # Hematocrit
    'monocytes': 'MONO%',  # Monocyte Percentage
    'monocyte.count': 'MONO#',  # Monocyte Count
    'PCT': 'PCT',  # Plateletcrit
    'Urea': 'UREA',  # Urea
    'alkaline.phosphatase': 'ALP'  # Alkaline Phosphatase
}

# 创建反向映射（从缩写到全名）
ABBREVIATIONS_TO_FULL = {v: k for k, v in BIOMARKER_ABBREVIATIONS.items()}

# 核心生物标志物列表（用于重点分析）
CORE_BIOMARKERS = [
    'ALB',      # albumin
    'HbA1c',    # glycosylated.hemoglobin  
    'CysC',     # Cystatin.C
    'SBP',      # systolic.blood.pressure
    'ALT',      # glutamic.pyruvic.transamise
    'GGT',      # glutamyl.transpeptidase
    'CREA',     # creatinine
    'UA',       # Urate
    'TG',       # triglycerides
    'TC',       # total.cholesterol
    'HDL-C',    # high.density.lipoprotein
    'LDL-C',    # low.density.lipoprotein
    'FBG'       # fasting.blood.glucose
]

def get_abbreviation(variable_name):
    """获取变量的标准英文缩写"""
    return BIOMARKER_ABBREVIATIONS.get(variable_name, variable_name)

def get_full_name(abbreviation):
    """从缩写获取完整变量名"""
    return ABBREVIATIONS_TO_FULL.get(abbreviation, abbreviation)

def is_core_biomarker(variable_name):
    """判断是否为核心生物标志物"""
    abbrev = get_abbreviation(variable_name)
    return abbrev in CORE_BIOMARKERS

def get_biomarker_category(variable_name):
    """获取生物标志物类别"""
    abbrev = get_abbreviation(variable_name)
    
    basic_info = ['ID', 'Age', 'Sex']
    physical = ['Weight', 'Height', 'BMI', 'WC', 'SBP', 'DBP']
    core_blood = ['ALB', 'ALT', 'GGT', 'CREA', 'CysC', 'UA', 'TG', 'TC', 'HDL-C', 'LDL-C', 'HbA1c', 'FBG']
    
    if abbrev in basic_info:
        return 'Basic Info'
    elif abbrev in physical:
        return 'Physical Measurements'
    elif abbrev in core_blood:
        return 'Core Blood Biomarkers'
    else:
        return 'Additional Blood Parameters'

if __name__ == "__main__":
    print("生物标志物英文缩写映射表")
    print("=" * 50)
    
    categories = {}
    for var, abbrev in BIOMARKER_ABBREVIATIONS.items():
        category = get_biomarker_category(var)
        if category not in categories:
            categories[category] = []
        categories[category].append((var, abbrev))
    
    for category, items in categories.items():
        print(f"\n{category}:")
        for var, abbrev in items:
            print(f"  {var:30} -> {abbrev}")
    
    print(f"\n总变量数: {len(BIOMARKER_ABBREVIATIONS)}")
    print(f"核心生物标志物数: {len(CORE_BIOMARKERS)}")