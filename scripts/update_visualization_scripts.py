#!/usr/bin/env python3
"""
更新可视化脚本 - 统一变量名并添加PDF导出功能
"""

import os
import re
import shutil
from pathlib import Path

def create_universal_visualization_updater():
    """创建通用的可视化更新脚本"""
    
    # 定义需要替换的变量名映射（根据常见错误的变量名）
    variable_corrections = {
        # 常见的变量名问题
        'glycated_hemoglobin': 'glycosylated.hemoglobin',
        'glucose': 'fasting.blood.glucose',
        'ALT': 'glutamic.pyruvic.transamise',
        'GGT': 'glutamyl.transpeptidase',
        'HDL': 'high.density.lipoprotein',
        'LDL': 'low.density.lipoprotein',
        'triglyceride': 'triglycerides',
        'uric_acid': 'Urate',
        'cystatin_c': 'Cystatin.C',
        'age': 'CA',
        'chronological_age': 'CA'
    }
    
    # 定义中文显示名称映射
    chinese_display_names = {
        'albumin': '白蛋白',
        'glycosylated.hemoglobin': '糖化血红蛋白', 
        'Cystatin.C': '胱抑素C',
        'systolic.blood.pressure': '收缩压',
        'diastolic.blood.pressure': '舒张压',
        'fasting.blood.glucose': '空腹血糖',
        'total.cholesterol': '总胆固醇',
        'triglycerides': '甘油三酯',
        'high.density.lipoprotein': '高密度脂蛋白',
        'low.density.lipoprotein': '低密度脂蛋白',
        'creatinine': '肌酐',
        'Urate': '尿酸',
        'glutamic.pyruvic.transamise': '丙氨酸转氨酶',
        'glutamyl.transpeptidase': 'γ-谷氨酰转肽酶',
        'weight': '体重',
        'height': '身高',
        'BMI': '体重指数',
        'waist.circumference': '腰围',
        'CA': '实际年龄',
        'Sex': '性别'
    }
    
    return variable_corrections, chinese_display_names

def add_pdf_export_function():
    """添加PDF导出功能的代码片段"""
    
    pdf_export_code = '''
def save_plot_as_pdf(fig, filename, output_dir):
    """保存图表为PDF格式"""
    import matplotlib.backends.backend_pdf as pdf_backend
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存PNG版本
    png_path = os.path.join(output_dir, f"{filename}.png")
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    
    # 保存PDF版本  
    pdf_path = os.path.join(output_dir, f"{filename}.pdf")
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    
    print(f"✅ 图表已保存: {png_path}")
    print(f"✅ PDF已保存: {pdf_path}")
    
    return png_path, pdf_path
'''
    
    return pdf_export_code

def update_visualization_script(script_path):
    """更新单个可视化脚本"""
    
    print(f"\n🔧 正在更新脚本: {script_path}")
    
    # 读取原始脚本
    with open(script_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份原始文件
    backup_path = script_path + '.backup'
    shutil.copy2(script_path, backup_path)
    print(f"📝 原始文件已备份: {backup_path}")
    
    # 获取变量映射
    variable_corrections, chinese_names = create_universal_visualization_updater()
    
    # 更新变量名
    original_content = content
    for old_var, new_var in variable_corrections.items():
        # 替换字符串中的变量名
        content = re.sub(rf'\b{re.escape(old_var)}\b', new_var, content)
    
    # 添加PDF导出功能
    pdf_code = add_pdf_export_function()
    
    # 在导入部分后添加PDF导出函数
    import_pattern = r'(import.*\n)(\n*)(class|def|\w+\s*=)'
    if re.search(import_pattern, content):
        content = re.sub(import_pattern, rf'\1\n{pdf_code}\n\n\3', content, count=1)
    else:
        # 如果没有找到合适位置，在文件开头添加
        content = pdf_code + "\n\n" + content
    
    # 修改所有plt.savefig调用以同时保存PDF
    savefig_pattern = r'plt\.savefig\(["\']([^"\']+)["\']([^)]*)\)'
    
    def replace_savefig(match):
        filename = match.group(1)
        params = match.group(2)
        
        # 提取目录和文件名
        if '/' in filename:
            dir_path = os.path.dirname(filename)
            base_name = os.path.splitext(os.path.basename(filename))[0]
        else:
            dir_path = '.'
            base_name = os.path.splitext(filename)[0]
            
        return f'''# 保存PNG和PDF版本
    png_path = "{filename}"
    pdf_path = "{dir_path}/{base_name}.pdf"
    
    plt.savefig(png_path{params})
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    
    print(f"✅ 图表已保存: {{png_path}}")
    print(f"✅ PDF已保存: {{pdf_path}}")'''
    
    content = re.sub(savefig_pattern, replace_savefig, content)
    
    # 同样处理fig.savefig
    fig_savefig_pattern = r'fig\.savefig\(["\']([^"\']+)["\']([^)]*)\)'
    content = re.sub(fig_savefig_pattern, replace_savefig, content)
    
    # 写入更新后的内容
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    # 统计更改
    changes_made = len([1 for old_var in variable_corrections.keys() if old_var in original_content])
    
    print(f"✅ 脚本更新完成")
    print(f"📊 变量名更正: {changes_made}处")
    print(f"📄 已添加PDF导出功能")
    
    return True

def main():
    """主函数 - 更新所有可视化脚本"""
    
    print("🔧 开始更新所有可视化脚本...")
    
    # 找到所有可视化脚本
    visualization_scripts = []
    
    # 搜索包含可视化代码的Python文件
    for root, dirs, files in os.walk('/mnt/e/examination/analysis'):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                # 检查文件是否包含可视化代码
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        if any(keyword in content for keyword in ['plt.', 'matplotlib', 'seaborn', 'savefig']):
                            visualization_scripts.append(file_path)
                except:
                    continue
    
    print(f"🔍 发现 {len(visualization_scripts)} 个可视化脚本:")
    for script in visualization_scripts:
        print(f"  • {script}")
    
    # 更新每个脚本
    success_count = 0
    for script_path in visualization_scripts:
        try:
            update_visualization_script(script_path)
            success_count += 1
        except Exception as e:
            print(f"❌ 更新失败 {script_path}: {str(e)}")
    
    print(f"\n✅ 可视化脚本更新完成!")
    print(f"📊 成功更新: {success_count}/{len(visualization_scripts)} 个脚本")
    print(f"📄 所有脚本现在都支持PNG + PDF双格式输出")

if __name__ == "__main__":
    main()