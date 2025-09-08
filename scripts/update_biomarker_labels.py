#!/usr/bin/env python3
"""
更新可视化代码中的生物标志物标签为英文缩写
"""

import os
import re
import sys
import shutil
from pathlib import Path

# 添加config目录到路径
sys.path.append('/mnt/e/examination/config')
from biomarker_abbreviations_mapping import BIOMARKER_ABBREVIATIONS, get_abbreviation

def update_variable_labels_in_code(file_path):
    """更新Python代码中的变量标签"""
    
    print(f"🔧 正在更新: {file_path}")
    
    # 备份原文件
    backup_path = file_path + '.label_backup'
    shutil.copy2(file_path, backup_path)
    
    # 读取文件内容
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    replacements_made = 0
    
    # 替换策略1: 在图表标签中替换变量名
    for original_var, abbreviation in BIOMARKER_ABBREVIATIONS.items():
        if original_var == abbreviation:
            continue
            
        # 替换在列表中的变量名
        # 例如: ['albumin', 'creatinine'] -> ['ALB', 'CREA']
        pattern1 = rf"(['\"]){re.escape(original_var)}(['\"])"
        replacement1 = f"\\1{abbreviation}\\2"
        new_content = re.sub(pattern1, replacement1, content)
        if new_content != content:
            content = new_content
            replacements_made += len(re.findall(pattern1, original_content))
        
        # 替换在轴标签和标题中的变量名
        # 例如: set_xticklabels([...]) 中的标签
        pattern2 = rf"\b{re.escape(original_var)}\b"
        
        # 只在特定上下文中替换，避免误替换代码逻辑
        contexts = [
            r'set_xticklabels\([^)]*\)',
            r'set_yticklabels\([^)]*\)',  
            r'xlabel\([^)]*\)',
            r'ylabel\([^)]*\)',
            r'title\([^)]*\)',
            r'legend\([^)]*\)',
            r'text\([^)]*\)',
            r'annotate\([^)]*\)'
        ]
        
        for context_pattern in contexts:
            context_matches = re.finditer(context_pattern, content)
            for match in context_matches:
                context_text = match.group(0)
                if original_var in context_text:
                    new_context = re.sub(pattern2, abbreviation, context_text)
                    content = content.replace(context_text, new_context)
                    if new_context != context_text:
                        replacements_made += 1
    
    # 特殊处理: 更新数据框列名显示
    # 将数据框的列名映射为缩写显示
    abbreviation_mapping_code = """
# 生物标志物英文缩写映射
def get_biomarker_abbreviation(var_name):
    abbreviations = {
"""
    
    for original_var, abbreviation in BIOMARKER_ABBREVIATIONS.items():
        abbreviation_mapping_code += f"        '{original_var}': '{abbreviation}',\n"
    
    abbreviation_mapping_code += """    }
    return abbreviations.get(var_name, var_name)

def apply_abbreviations_to_labels(labels):
    \"\"\"将标签列表转换为缩写形式\"\"\"
    return [get_biomarker_abbreviation(label) for label in labels]
"""
    
    # 在imports后添加映射函数
    import_pattern = r'(import.*\n)(\n*)(class|def|\w+\s*=)'
    if re.search(import_pattern, content):
        content = re.sub(import_pattern, f'\\1\n{abbreviation_mapping_code}\n\n\\3', content, count=1)
    else:
        content = abbreviation_mapping_code + "\n\n" + content
    
    # 添加标签转换调用
    # 查找设置标签的地方并添加缩写转换
    label_patterns = [
        (r'(set_xticklabels\()([^)]+)(\))', r'\1apply_abbreviations_to_labels(\2)\3'),
        (r'(set_yticklabels\()([^)]+)(\))', r'\1apply_abbreviations_to_labels(\2)\3'),
    ]
    
    for pattern, replacement in label_patterns:
        new_content = re.sub(pattern, replacement, content)
        if new_content != content:
            content = new_content
            replacements_made += 1
    
    # 写入更新后的内容
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ 更新完成: {replacements_made} 处替换")
    return replacements_made

def update_all_visualization_scripts():
    """更新所有可视化脚本"""
    
    print("🔧 开始更新所有可视化脚本的生物标志物标签...")
    
    # 查找所有可视化Python脚本
    script_paths = []
    
    for root, dirs, files in os.walk('/mnt/e/examination/analysis'):
        for file in files:
            if file.endswith('.py') and not file.endswith('.backup'):
                file_path = os.path.join(root, file)
                # 检查是否包含可视化代码
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        if any(keyword in content for keyword in ['plt.', 'matplotlib', 'seaborn', 'set_xticklabels', 'set_yticklabels']):
                            script_paths.append(file_path)
                except:
                    continue
    
    print(f"🔍 发现 {len(script_paths)} 个可视化脚本:")
    for script in script_paths:
        print(f"  • {script}")
    
    # 更新每个脚本
    total_replacements = 0
    success_count = 0
    
    for script_path in script_paths:
        try:
            replacements = update_variable_labels_in_code(script_path)
            total_replacements += replacements
            success_count += 1
        except Exception as e:
            print(f"❌ 更新失败 {script_path}: {str(e)}")
    
    print(f"\n✅ 生物标志物标签更新完成!")
    print(f"📊 成功更新: {success_count}/{len(script_paths)} 个脚本")
    print(f"🔄 总替换次数: {total_replacements}")
    
    return success_count, total_replacements

def main():
    """主函数"""
    
    print("🔬 开始更新生物标志物标签为英文缩写...")
    
    # 显示映射表
    print("\n📋 生物标志物英文缩写映射:")
    categories = {
        'Core Blood Biomarkers': ['albumin', 'glycosylated.hemoglobin', 'Cystatin.C', 'creatinine', 'Urate'],
        'Physical Measurements': ['systolic.blood.pressure', 'diastolic.blood.pressure', 'BMI', 'waist.circumference'],
        'Lipid Profile': ['total.cholesterol', 'triglycerides', 'high.density.lipoprotein', 'low.density.lipoprotein'],
        'Liver Function': ['glutamic.pyruvic.transamise', 'glutamyl.transpeptidase']
    }
    
    for category, variables in categories.items():
        print(f"\n{category}:")
        for var in variables:
            if var in BIOMARKER_ABBREVIATIONS:
                print(f"  {var:30} -> {BIOMARKER_ABBREVIATIONS[var]}")
    
    # 更新所有脚本
    print("\n" + "="*60)
    success_count, total_replacements = update_all_visualization_scripts()
    
    print(f"\n🎯 任务完成!")
    print(f"现在所有图表将使用标准英文缩写显示生物标志物名称")

if __name__ == "__main__":
    main()