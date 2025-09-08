
# 生物标志物英文缩写映射
def get_biomarker_abbreviation(var_name):
    abbreviations = {
        'ID': 'ID',
        'CA': 'Age',
        'Sex': 'Sex',
        'weight': 'Weight',
        'height': 'Height',
        'BMI': 'BMI',
        'waist.circumference': 'WC',
        'systolic.blood.pressure': 'SBP',
        'diastolic.blood.pressure': 'DBP',
        'albumin': 'ALB',
        'glutamic.pyruvic.transamise': 'ALT',
        'glutamyl.transpeptidase': 'GGT',
        'creatinine': 'CREA',
        'Cystatin.C': 'CysC',
        'Urate': 'UA',
        'triglycerides': 'TG',
        'total.cholesterol': 'TC',
        'high.density.lipoprotein': 'HDL-C',
        'low.density.lipoprotein': 'LDL-C',
        'glycosylated.hemoglobin': 'HbA1c',
        'fasting.blood.glucose': 'FBG',
        'globulin': 'GLOB',
        'total.bilirubin': 'TBIL',
        'red.blood.cell.count': 'RBC',
        'white.blood.cell.count': 'WBC',
        'hemoglobin': 'HGB',
        'mean.corpuscular.volume': 'MCV',
        'neutrophil.count': 'NEU#',
        'lymphocyte': 'LYM%',
        'lymphocyte.count': 'LYM#',
        'MCHC': 'MCHC',
        'platelet.count': 'PLT',
        'neutrophils': 'NEU%',
        'RDW': 'RDW',
        'hematocrit': 'HCT',
        'monocytes': 'MONO%',
        'monocyte.count': 'MONO#',
        'PCT': 'PCT',
        'Urea': 'UREA',
        'alkaline.phosphatase': 'ALP',
    }
    return abbreviations.get(var_name, var_name)

def apply_abbreviations_to_labels(labels):
    """将标签列表转换为缩写形式"""
    return [get_biomarker_abbreviation(label) for label in labels]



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


#!/usr/bin/env python3
"""
Specialized Analysis Plots for Biological Age Clock Project
Author: Biological Age Clock Research Team
Date: 2025-01-15
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import os
import yaml
import warnings
warnings.filterwarnings('ignore')

class SpecializedAnalysisPlots:
    def __init__(self):
        """Initialize specialized analysis plots"""
        self.viz_config = self._load_viz_config()
        
    def _load_viz_config(self):
        """Load visualization configuration"""
        try:
            with open('/mnt/e/examination/config/analysis-configs/visualization-style-guide.yaml', 'r') as f:
                return yaml.safe_load(f)
        except:
            return None
    
    def _setup_plot_style(self):
        """Setup plot style based on visualization config"""
        plt.style.use('default')
        
        if self.viz_config:
            plt.rcParams.update({
                'font.size': self.viz_config['axis_formatting']['axis_labels']['font_size'],
                'axes.titlesize': self.viz_config['axis_formatting']['axis_titles']['font_size'],
                'axes.labelsize': self.viz_config['axis_formatting']['axis_titles']['font_size'],
                'axes.titleweight': self.viz_config['axis_formatting']['axis_titles']['font_weight'],
                'axes.labelweight': self.viz_config['axis_formatting']['axis_titles']['font_weight'],
                'figure.facecolor': self.viz_config['background_settings']['figure_background'],
                'axes.facecolor': self.viz_config['background_settings']['plot_background'],
                'axes.linewidth': self.viz_config['axis_formatting']['axis_lines']['line_width'],
                'axes.edgecolor': self.viz_config['axis_formatting']['axis_lines']['color'],
                'axes.spines.top': self.viz_config['background_settings']['spines']['top'],
                'axes.spines.right': self.viz_config['background_settings']['spines']['right'],
                'axes.grid': self.viz_config['background_settings']['grid']['major_grid']['show'],
                'grid.color': self.viz_config['background_settings']['grid']['major_grid']['color'],
                'grid.linewidth': self.viz_config['background_settings']['grid']['major_grid']['line_width'],
                'grid.alpha': self.viz_config['background_settings']['grid']['major_grid']['alpha']
            })
    
    def _get_colors(self, palette_name='nature_classic'):
        """Get color palette from config"""
        if self.viz_config and 'color_palettes' in self.viz_config:
            return self.viz_config['color_palettes'][palette_name]['primary']
        return ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F']
    
    def create_gender_specific_biomarker_importance_plot(self):
        """Create biomarker importance by gender plot"""
        print("Creating gender-specific biomarker importance plot...")
        
        # Load data
        data_path = "/mnt/e/examination/data/processed/data_imputed.csv"
        data = pd.read_csv(data_path)
        
        # Prepare data
        age_col = 'CA'  # 使用实际的年龄列名
        biomarker_cols = [col for col in data.columns if col not in ['CA', 'Sex', 'ID', 'id']]
        
        # Calculate importance for each gender
        male_importance = {}
        female_importance = {}
        
        # Male data
        male_data = data[data['Sex'] == 1]  # Assuming 1 = Male
        if len(male_data) == 0:
            male_data = data[data['Sex'] == 'Male']  # Alternative encoding
        
        # Female data  
        female_data = data[data['Sex'] == 0]  # Assuming 0 = Female
        if len(female_data) == 0:
            female_data = data[data['Sex'] == 'Female']  # Alternative encoding
        
        # If gender encoding is unclear, use a different approach
        if len(male_data) == 0 and len(female_data) == 0:
            # Try different gender encodings
            unique_sex = data['Sex'].unique()
            if len(unique_sex) == 2:
                male_data = data[data['Sex'] == unique_sex[0]]
                female_data = data[data['Sex'] == unique_sex[1]]
        
        # Calculate correlations for males
        if len(male_data) > 100:
            for biomarker in biomarker_cols:
                clean_data = male_data[[biomarker, age_col]].dropna()
                if len(clean_data) > 10:
                    corr, p_val = pearsonr(clean_data[biomarker], clean_data[age_col])
                    male_importance[biomarker] = abs(corr) if p_val < 0.05 else 0
        
        # Calculate correlations for females
        if len(female_data) > 100:
            for biomarker in biomarker_cols:
                clean_data = female_data[[biomarker, age_col]].dropna()
                if len(clean_data) > 10:
                    corr, p_val = pearsonr(clean_data[biomarker], clean_data[age_col])
                    female_importance[biomarker] = abs(corr) if p_val < 0.05 else 0
        
        # Create comparison plot
        self._setup_plot_style()
        
        # Get top 15 biomarkers (union of both genders)
        all_biomarkers = set(male_importance.keys()) | set(female_importance.keys())
        top_biomarkers = sorted(all_biomarkers, 
                               key=lambda x: max(male_importance.get(x, 0), female_importance.get(x, 0)), 
                               reverse=True)[:15]
        
        # Prepare data for plotting
        male_scores = [male_importance.get(b, 0) for b in top_biomarkers]
        female_scores = [female_importance.get(b, 0) for b in top_biomarkers]
        
        # Create grouped bar plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(top_biomarkers))
        width = 0.35
        
        colors = self._get_colors()
        
        bars1 = ax.bar(x - width/2, male_scores, width, label='Male', 
                      color=colors[0], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, female_scores, width, label='Female', 
                      color=colors[1], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_xlabel('Biomarkers', fontweight='bold')
        ax.set_ylabel('Importance Score (|Correlation with Age|)', fontweight='bold')
        ax.set_title('Biomarker Importance by Gender', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(apply_abbreviations_to_labels(top_biomarkers), rotation=45, ha='right')
        ax.legend()
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                           f'{height:.3f}', ha='center', va='bottom', 
                           fontweight='bold', fontsize=8)
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/biomarker_importance_by_gender.png'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Gender-specific biomarker importance plot saved: {output_path}")
        plt.close()
    
    def create_stacking_feature_importance_plot(self):
        """Create Stacking model feature importance plot"""
        print("Creating Stacking model feature importance plot...")
        
        # Load stacking model importance data
        stacking_file = "/mnt/e/examination/results/tables/feature-selection/stacking_model_importance_values.csv"
        
        if not os.path.exists(stacking_file):
            print(f"Stacking model file not found: {stacking_file}")
            return
        
        stacking_data = pd.read_csv(stacking_file)
        
        # Calculate average importance across all sub-models
        avg_importance = stacking_data.groupby('Feature')['Importance_Value'].mean().sort_values(ascending=False)
        
        # Get top 15 features
        top_features = avg_importance.head(15)
        
        # Create plot
        self._setup_plot_style()
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = self._get_colors()
        bars = ax.barh(range(len(top_features)), top_features.values, 
                      color=colors[2], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(apply_abbreviations_to_labels(top_features.index))
        ax.set_xlabel('Average Feature Importance Value', fontweight='bold')
        ax.set_title('Feature Importance Values in the Stacking Model', fontweight='bold')
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, top_features.values)):
            ax.text(value + 0.003, i, f'{value:.3f}', va='center', ha='left', 
                   fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/stacking_feature_importance.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Stacking feature importance plot saved: {output_path}")
        plt.close()
    
    def create_stacking_submodels_importance_plot(self):
        """Create Stacking sub-models variable importance plot"""
        print("Creating Stacking sub-models variable importance plot...")
        
        # Load stacking model importance data
        stacking_file = "/mnt/e/examination/results/tables/feature-selection/stacking_model_importance_values.csv"
        
        if not os.path.exists(stacking_file):
            print(f"Stacking model file not found: {stacking_file}")
            return
        
        stacking_data = pd.read_csv(stacking_file)
        
        # Get top features overall
        avg_importance = stacking_data.groupby('Feature')['Importance_Value'].mean().sort_values(ascending=False)
        top_features = avg_importance.head(12).index.tolist()  # Top 12 for better visualization
        
        # Filter data for top features
        filtered_data = stacking_data[stacking_data['Feature'].isin(top_features)]
        
        # Pivot data for heatmap
        heatmap_data = filtered_data.pivot(index='Feature', columns='Sub_Model', values='Importance_Value')
        
        # Reorder features by average importance
        heatmap_data = heatmap_data.loc[top_features]
        
        # Create plot
        self._setup_plot_style()
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        colors = self._get_colors('cell_modern')
        
        # Create custom colormap
        from matplotlib.colors import LinearSegmentedColormap
        custom_cmap = LinearSegmentedColormap.from_list("custom", ["white", colors[0]], N=100)
        
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap=custom_cmap,
                   ax=ax, cbar_kws={'label': 'Importance Value'},
                   linewidths=0.5, linecolor='black')
        
        # Customize plot
        ax.set_xlabel('Sub-Models in Stacking Ensemble', fontweight='bold')
        ax.set_ylabel('Variables (Features)', fontweight='bold')
        ax.set_title('Variable Importance Values of Sub-Models in Stacking Model', fontweight='bold')
        
        # Rotate labels
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/stacking_submodels_importance.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Stacking sub-models importance plot saved: {output_path}")
        plt.close()
        
        # Also create a grouped bar chart version
        self.create_stacking_submodels_bar_plot(filtered_data, top_features)
    
    def create_stacking_submodels_bar_plot(self, data, top_features):
        """Create grouped bar plot for sub-models importance"""
        print("Creating Stacking sub-models bar plot...")
        
        # Prepare data
        models = data['Sub_Model'].unique()
        
        self._setup_plot_style()
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Set up the plot
        x = np.arange(len(top_features))
        width = 0.25
        colors = self._get_colors()
        
        # Plot bars for each sub-model
        for i, model in enumerate(models):
            model_data = data[data['Sub_Model'] == model].set_index('Feature')
            values = [model_data.loc[feature, 'Importance_Value'] if feature in model_data.index else 0 
                     for feature in top_features]
            
            bars = ax.bar(x + i * width, values, width, label=model, 
                         color=colors[i], alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, value in zip(bars, values):
                if value > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                           f'{value:.3f}', ha='center', va='bottom', 
                           fontweight='bold', fontsize=7, rotation=90)
        
        # Customize plot
        ax.set_xlabel('Variables (Features)', fontweight='bold')
        ax.set_ylabel('Importance Value', fontweight='bold')
        ax.set_title('Variable Importance Values Comparison Across Sub-Models', fontweight='bold')
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(apply_abbreviations_to_labels(top_features), rotation=45, ha='right')
        ax.legend()
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/stacking_submodels_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Stacking sub-models comparison plot saved: {output_path}")
        plt.close()
    
    def run_all_specialized_plots(self):
        """Run all specialized analysis plots"""
        print("=== Creating Specialized Analysis Plots ===")
        
        # 1. Gender-specific biomarker importance
        self.create_gender_specific_biomarker_importance_plot()
        
        # 2. Stacking feature importance
        self.create_stacking_feature_importance_plot()
        
        # 3. Stacking sub-models importance
        self.create_stacking_submodels_importance_plot()
        
        print("\nAll specialized plots created successfully!")

def main():
    """Main function"""
    
    # Initialize analyzer
    analyzer = SpecializedAnalysisPlots()
    
    # Create all plots
    analyzer.run_all_specialized_plots()

if __name__ == "__main__":
    main()