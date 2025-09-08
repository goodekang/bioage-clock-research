# =============================================================================
# 生物标志物英文缩写映射表 (R版本)
# 将当前使用的变量名映射为标准英文缩写
# =============================================================================

# 生物标志物英文缩写映射表
biomarker_abbreviations <- list(
  # 基本信息
  'ID' = 'ID',
  'CA' = 'Age',  # Chronological Age 
  'Sex' = 'Sex',
  
  # 身体测量指标
  'weight' = 'Weight',
  'height' = 'Height', 
  'BMI' = 'BMI',
  'waist.circumference' = 'WC',  # Waist Circumference
  'systolic.blood.pressure' = 'SBP',  # Systolic Blood Pressure
  'diastolic.blood.pressure' = 'DBP',  # Diastolic Blood Pressure
  
  # 核心血液生化指标 - 使用标准医学缩写
  'albumin' = 'ALB',  # Albumin
  'glutamic.pyruvic.transamise' = 'ALT',  # Alanine Aminotransferase
  'glutamyl.transpeptidase' = 'GGT',  # Gamma-Glutamyl Transferase
  'creatinine' = 'CREA',  # Creatinine
  'Cystatin.C' = 'CysC',  # Cystatin C
  'Urate' = 'UA',  # Uric Acid
  'triglycerides' = 'TG',  # Triglycerides
  'total.cholesterol' = 'TC',  # Total Cholesterol
  'high.density.lipoprotein' = 'HDL-C',  # HDL Cholesterol
  'low.density.lipoprotein' = 'LDL-C',  # LDL Cholesterol
  'glycosylated.hemoglobin' = 'HbA1c',  # Glycosylated Hemoglobin
  'fasting.blood.glucose' = 'FBG',  # Fasting Blood Glucose
  
  # 其他血液指标
  'globulin' = 'GLOB',  # Globulin
  'total.bilirubin' = 'TBIL',  # Total Bilirubin
  'red.blood.cell.count' = 'RBC',  # Red Blood Cell Count
  'white.blood.cell.count' = 'WBC',  # White Blood Cell Count
  'hemoglobin' = 'HGB',  # Hemoglobin
  'mean.corpuscular.volume' = 'MCV',  # Mean Corpuscular Volume
  'neutrophil.count' = 'NEU#',  # Neutrophil Count
  'lymphocyte' = 'LYM%',  # Lymphocyte Percentage
  'lymphocyte.count' = 'LYM#',  # Lymphocyte Count
  'MCHC' = 'MCHC',  # Mean Corpuscular Hemoglobin Concentration
  'platelet.count' = 'PLT',  # Platelet Count
  'neutrophils' = 'NEU%',  # Neutrophil Percentage
  'RDW' = 'RDW',  # Red Cell Distribution Width
  'hematocrit' = 'HCT',  # Hematocrit
  'monocytes' = 'MONO%',  # Monocyte Percentage
  'monocyte.count' = 'MONO#',  # Monocyte Count
  'PCT' = 'PCT',  # Plateletcrit
  'Urea' = 'UREA',  # Urea
  'alkaline.phosphatase' = 'ALP'  # Alkaline Phosphatase
)

# 获取生物标志物英文缩写的函数
get_biomarker_abbreviation <- function(variable_name) {
  abbrev <- biomarker_abbreviations[[variable_name]]
  if (is.null(abbrev)) {
    return(variable_name)  # 如果没有找到映射，返回原名称
  }
  return(abbrev)
}

# 批量转换生物标志物名称
apply_abbreviations <- function(variable_names) {
  sapply(variable_names, get_biomarker_abbreviation)
}

# 核心生物标志物列表
core_biomarkers <- c(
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
)

# 判断是否为核心生物标志物
is_core_biomarker <- function(variable_name) {
  abbrev <- get_biomarker_abbreviation(variable_name)
  return(abbrev %in% core_biomarkers)
}

# 获取生物标志物类别
get_biomarker_category <- function(variable_name) {
  abbrev <- get_biomarker_abbreviation(variable_name)
  
  basic_info <- c('ID', 'Age', 'Sex')
  physical <- c('Weight', 'Height', 'BMI', 'WC', 'SBP', 'DBP')
  core_blood <- c('ALB', 'ALT', 'GGT', 'CREA', 'CysC', 'UA', 'TG', 'TC', 'HDL-C', 'LDL-C', 'HbA1c', 'FBG')
  
  if (abbrev %in% basic_info) {
    return('Basic Info')
  } else if (abbrev %in% physical) {
    return('Physical Measurements')
  } else if (abbrev %in% core_blood) {
    return('Core Blood Biomarkers')
  } else {
    return('Additional Blood Parameters')
  }
}

# 测试函数（可选）
if (FALSE) {  # 设置为TRUE来运行测试
  cat("生物标志物英文缩写映射表\n")
  cat("=", rep("=", 49), "\n")
  
  # 显示所有映射
  for (i in 1:length(biomarker_abbreviations)) {
    var_name <- names(biomarker_abbreviations)[i]
    abbrev <- biomarker_abbreviations[[i]]
    category <- get_biomarker_category(var_name)
    cat(sprintf("  %-30s -> %-10s [%s]\n", var_name, abbrev, category))
  }
  
  cat(sprintf("\n总变量数: %d\n", length(biomarker_abbreviations)))
  cat(sprintf("核心生物标志物数: %d\n", length(core_biomarkers)))
}