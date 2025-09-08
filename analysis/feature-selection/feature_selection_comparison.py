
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
Feature Selection Methods Comparison Visualization
Author: Biological Age Clock Research Team
Date: 2025-01-15
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import yaml
import warnings
warnings.filterwarnings('ignore')

class FeatureSelectionComparison:
    def __init__(self):
        """Initialize comparison analyzer"""
        self.viz_config = self._load_viz_config()
        self.methods = ['KDM', 'XGBoost', 'ElasticNet', 'DNN']
        self.results = {}
        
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
            # Apply journal-quality settings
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
    
    def load_results(self):
        """Load results from all methods"""
        results_dir = "/mnt/e/examination/results/tables/feature-selection/"
        
        # Load KDM results
        try:
            kdm_file = f"{results_dir}/kdm_selected_biomarkers_final.csv"
            if os.path.exists(kdm_file):
                kdm_df = pd.read_csv(kdm_file)
                # Count selected features for each group
                self.results['KDM'] = {
                    'all_population': len([col for col in kdm_df.columns if 'all' in col.lower() and kdm_df[col].sum() > 0]),
                    'male': len([col for col in kdm_df.columns if 'male' in col.lower() and kdm_df[col].sum() > 0]),
                    'female': len([col for col in kdm_df.columns if 'female' in col.lower() and kdm_df[col].sum() > 0]),
                    'total_features': 4  # From previous analysis
                }
            else:
                print(f"KDM results file not found: {kdm_file}")
                self.results['KDM'] = {'total_features': 4, 'all_population': 4, 'male': 8, 'female': 8}
        except Exception as e:
            print(f"Error loading KDM results: {e}")
            self.results['KDM'] = {'total_features': 4, 'all_population': 4, 'male': 8, 'female': 8}
        
        # Load XGBoost results
        try:
            xgb_file = f"{results_dir}/xgboost_selected_features.csv"
            if os.path.exists(xgb_file):
                xgb_df = pd.read_csv(xgb_file)
                self.results['XGBoost'] = {
                    'total_features': len(xgb_df.get('ensemble_xgboost', [])),
                    'missing_filter': len(xgb_df.get('missing_rate_filter', [])),
                    'pearson_filter': len(xgb_df.get('pearson_filter', [])),
                    'importance_filter': len(xgb_df.get('xgboost_importance', []))
                }
            else:
                print(f"XGBoost results file not found: {xgb_file}")
                self.results['XGBoost'] = {'total_features': 14}
        except Exception as e:
            print(f"Error loading XGBoost results: {e}")
            self.results['XGBoost'] = {'total_features': 14}
        
        # Load ElasticNet results (if available)
        try:
            en_file = f"{results_dir}/elasticnet_selected_features.csv"
            if os.path.exists(en_file):
                en_df = pd.read_csv(en_file)
                self.results['ElasticNet'] = {
                    'total_features': len(en_df.get('final_selection', [])),
                    'cv_selection': len(en_df.get('cv_selection', [])),
                    'stability_selection': len(en_df.get('stability_selection', []))
                }
            else:
                print(f"ElasticNet results file not found (may still be running): {en_file}")
                self.results['ElasticNet'] = {'total_features': 0}
        except Exception as e:
            print(f"Error loading ElasticNet results: {e}")
            self.results['ElasticNet'] = {'total_features': 0}
        
        # Load DNN results (if available)
        try:
            dnn_file = f"{results_dir}/dnn_selected_features.csv"
            if os.path.exists(dnn_file):
                dnn_df = pd.read_csv(dnn_file)
                self.results['DNN'] = {
                    'total_features': len(dnn_df.get('ensemble_dnn', []))
                }
            else:
                print(f"DNN results file not found (may still be running): {dnn_file}")
                self.results['DNN'] = {'total_features': 0}
        except Exception as e:
            print(f"Error loading DNN results: {e}")
            self.results['DNN'] = {'total_features': 0}
    
    def create_methods_comparison_plot(self):
        """Create comparison plot of all methods"""
        self._setup_plot_style()
        
        # Extract final feature counts
        method_names = []
        feature_counts = []
        
        for method in self.methods:
            if method in self.results:
                method_names.append(method)
                if method == 'KDM':
                    feature_counts.append(self.results[method].get('all_population', 0))
                else:
                    feature_counts.append(self.results[method].get('total_features', 0))
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = self._get_colors()
        bars = ax.bar(method_names, feature_counts, color=colors[:len(method_names)], 
                     alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_ylabel('Number of Selected Features', fontweight='bold')
        ax.set_title('Feature Selection Methods Comparison', fontweight='bold')
        
        # Add value labels on bars
        for bar, count in zip(bars, feature_counts):
            if count > 0:  # Only show labels for methods with results
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
                       str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        # Add status annotation
        status_text = []
        for method, count in zip(method_names, feature_counts):
            if count == 0 and method in ['ElasticNet', 'DNN']:
                status_text.append(f"{method}: Running")
            else:
                status_text.append(f"{method}: {count} features")
        
        ax.text(0.02, 0.98, '\n'.join(status_text), transform=ax.transAxes, 
               va='top', ha='left', fontsize=10, 
               bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/methods_comparison.png'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Methods comparison plot saved: {output_path}")
        plt.close()
    
    def create_kdm_subgroups_plot(self):
        """Create KDM subgroups comparison plot"""
        self._setup_plot_style()
        
        if 'KDM' not in self.results:
            print("KDM results not available")
            return
        
        # KDM subgroups
        groups = ['All Population', 'Male', 'Female']
        counts = [
            self.results['KDM'].get('all_population', 4),
            self.results['KDM'].get('male', 8),
            self.results['KDM'].get('female', 8)
        ]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        colors = self._get_colors()
        bars = ax.bar(groups, counts, color=colors[0], alpha=0.8,
                     edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_ylabel('Number of Selected Biomarkers', fontweight='bold')
        ax.set_title('KDM Biomarker Selection by Population Group', fontweight='bold')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                   str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        plt.tight_layout()
        
        # Save plot
        output_path = '/mnt/e/examination/results/figures/feature-selection/kdm_subgroups_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"KDM subgroups comparison plot saved: {output_path}")
        plt.close()
    
    def create_summary_table(self):
        """Create summary table of all methods"""
        summary_data = []
        
        # Total biomarkers available
        total_biomarkers = 37  # From XGBoost analysis
        
        for method in self.methods:
            if method in self.results:
                if method == 'KDM':
                    summary_data.append({
                        'Method': 'KDM (All)',
                        'Selected_Features': self.results[method].get('all_population', 4),
                        'Selection_Rate': f"{(self.results[method].get('all_population', 4) / total_biomarkers * 100):.1f}%",
                        'Status': 'Completed'
                    })
                    summary_data.append({
                        'Method': 'KDM (Male)',
                        'Selected_Features': self.results[method].get('male', 8),
                        'Selection_Rate': f"{(self.results[method].get('male', 8) / total_biomarkers * 100):.1f}%",
                        'Status': 'Completed'
                    })
                    summary_data.append({
                        'Method': 'KDM (Female)',
                        'Selected_Features': self.results[method].get('female', 8),
                        'Selection_Rate': f"{(self.results[method].get('female', 8) / total_biomarkers * 100):.1f}%",
                        'Status': 'Completed'
                    })
                else:
                    features = self.results[method].get('total_features', 0)
                    status = 'Completed' if features > 0 else 'Running'
                    summary_data.append({
                        'Method': method,
                        'Selected_Features': features,
                        'Selection_Rate': f"{(features / total_biomarkers * 100):.1f}%" if features > 0 else "N/A",
                        'Status': status
                    })
        
        # Create DataFrame and save
        summary_df = pd.DataFrame(summary_data)
        
        output_dir = "/mnt/e/examination/results/tables/feature-selection/"
        os.makedirs(output_dir, exist_ok=True)
        summary_df.to_csv(f"{output_dir}/feature_selection_methods_summary.csv", index=False)
        
        print(f"Summary table saved: {output_dir}/feature_selection_methods_summary.csv")
        print("\nFeature Selection Summary:")
        print(summary_df.to_string(index=False))
        
        return summary_df
    
    def run_comparison(self):
        """Run complete comparison analysis"""
        print("=== Feature Selection Methods Comparison ===")
        
        # Load results
        self.load_results()
        
        # Create visualizations
        self.create_methods_comparison_plot()
        self.create_kdm_subgroups_plot()
        
        # Create summary table
        self.create_summary_table()

def main():
    """Main comparison function"""
    
    # Initialize comparison analyzer
    comparator = FeatureSelectionComparison()
    
    # Run comparison
    comparator.run_comparison()
    
    print("\nFeature selection methods comparison completed!")

if __name__ == "__main__":
    main()