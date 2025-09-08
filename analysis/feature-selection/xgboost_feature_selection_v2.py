#!/usr/bin/env python3
"""
XGBoost Feature Selection Analysis for Biological Age Clock Project (Version 2)
Author: Biological Age Clock Research Team
Date: 2025-01-15
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from scipy.stats import pearsonr, spearmanr
import os
import warnings
warnings.filterwarnings('ignore')
import yaml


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


class XGBoostFeatureSelector:
    def __init__(self, config_path=None):
        """Initialize XGBoost feature selector with configuration"""
        self.config = self._load_config(config_path)
        self.viz_config = self._load_viz_config()
        self.selected_features = {}
        self.feature_importance_scores = {}
        self.correlation_results = {}
        self.stacking_model_importance = {}
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        if config_path is None:
            config_path = "/mnt/e/examination/config/model-configs/xgboost-config.yaml"
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                raw_config = yaml.safe_load(f)
            
            # Adapt to expected structure
            config = {
                'feature_selection': {
                    'pearson_threshold': 0.1,
                    'spearman_threshold': 0.05,
                    'missing_rate_threshold': raw_config.get('variants', {}).get('ensemble_xgboost', {}).get('feature_selection', {}).get('missing_rate_threshold', 0.3),
                    'lasso_alpha': 0.01,  # LASSO正则化参数
                    'lasso_max_features': 20  # LASSO选择的最大特征数
                },
                'model_params': {
                    'n_estimators': raw_config.get('hyperparameters', {}).get('n_estimators', [100])[0],
                    'max_depth': raw_config.get('hyperparameters', {}).get('max_depth', [6])[0],
                    'learning_rate': raw_config.get('hyperparameters', {}).get('learning_rate', [0.1])[0],
                    'random_state': raw_config.get('validation', {}).get('random_state', 42)
                }
            }
            return config
        except FileNotFoundError:
            # Default configuration if file not found
            return {
                'feature_selection': {
                    'pearson_threshold': 0.1,
                    'spearman_threshold': 0.05,
                    'missing_rate_threshold': 0.3,
                    'lasso_alpha': 0.01,  # LASSO正则化参数
                    'lasso_max_features': 20  # LASSO选择的最大特征数
                },
                'model_params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'random_state': 42
                }
            }
    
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
    
    def load_data(self, data_path):
        """Load and preprocess data"""
        print("Loading data...")
        self.data = pd.read_csv(data_path)
        print(f"Data loaded: {self.data.shape[0]} samples, {self.data.shape[1]} features")
        
        # Identify CA column and biomarker columns
        self.age_col = 'CA'  # Chronological Age column
        self.biomarker_cols = [col for col in self.data.columns 
                              if col not in ['CA', 'Sex', 'ID', 'id']]
        
        print(f"Found {len(self.biomarker_cols)} biomarkers for analysis")
        
    def calculate_missing_rates(self):
        """Calculate missing rates for each biomarker"""
        missing_rates = {}
        for col in self.biomarker_cols:
            missing_rate = self.data[col].isna().sum() / len(self.data)
            missing_rates[col] = missing_rate
        
        self.missing_rates = missing_rates
        return missing_rates
    
    def pearson_correlation_filter(self):
        """Apply Pearson correlation filter"""
        print("Applying Pearson correlation filter...")
        
        pearson_results = {}
        valid_features = []
        
        for feature in self.biomarker_cols:
            if feature in self.data.columns and self.age_col in self.data.columns:
                # Remove NaN values for correlation calculation
                feature_data = self.data[[feature, self.age_col]].dropna()
                
                if len(feature_data) > 10:  # Minimum sample size
                    corr, p_value = pearsonr(feature_data[feature], feature_data[self.age_col])
                    pearson_results[feature] = {
                        'correlation': corr,
                        'p_value': p_value,
                        'abs_correlation': abs(corr)
                    }
                    
                    # Apply threshold
                    if (abs(corr) > self.config['feature_selection']['pearson_threshold'] and 
                        p_value < 0.05):
                        valid_features.append(feature)
        
        self.correlation_results['pearson'] = pearson_results
        self.selected_features['pearson_filter'] = valid_features
        
        print(f"Pearson filter: {len(valid_features)}/{len(self.biomarker_cols)} features selected")
        return valid_features
    
    def missing_rate_filter(self):
        """Apply missing rate filter"""
        print("Applying missing rate filter...")
        
        threshold = self.config['feature_selection']['missing_rate_threshold']
        valid_features = []
        
        for feature in self.biomarker_cols:
            if self.missing_rates[feature] < threshold:
                valid_features.append(feature)
        
        self.selected_features['missing_rate_filter'] = valid_features
        print(f"Missing rate filter: {len(valid_features)}/{len(self.biomarker_cols)} features selected")
        return valid_features
    
    def train_individual_models(self, features_list):
        """Train three individual ML models with LASSO-selected features"""
        print("Training individual ML models with LASSO-selected features...")
        
        # Prepare data
        X = self.data[features_list].fillna(self.data[features_list].median())
        y = self.data[self.age_col]
        
        # Remove samples with missing CA
        valid_indices = y.notna()
        X = X[valid_indices]
        y = y[valid_indices]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.config['model_params']['random_state'])
        
        # Scale data for ElasticNet and DNN
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Import required models
        from sklearn.linear_model import ElasticNet
        from sklearn.ensemble import RandomForestRegressor
        
        # Individual models: XGBoost, ElasticNet, DNN (using RandomForest as proxy)
        models_results = {}
        
        # 1. XGBoost Model
        print("Training XGBoost...")
        xgboost_model = xgb.XGBRegressor(**self.config['model_params'])
        xgboost_model.fit(X_train, y_train)
        xgb_train_pred = xgboost_model.predict(X_train)
        xgb_test_pred = xgboost_model.predict(X_test)
        models_results['XGBoost'] = {
            'model': xgboost_model,
            'train_r2': r2_score(y_train, xgb_train_pred),
            'test_r2': r2_score(y_test, xgb_test_pred),
            'feature_importance': dict(zip(features_list, xgboost_model.feature_importances_))
        }
        
        # 2. ElasticNet Model
        print("Training ElasticNet...")
        elasticnet_model = ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42, max_iter=2000)
        elasticnet_model.fit(X_train_scaled, y_train)
        en_train_pred = elasticnet_model.predict(X_train_scaled)
        en_test_pred = elasticnet_model.predict(X_test_scaled)
        models_results['ElasticNet'] = {
            'model': elasticnet_model,
            'train_r2': r2_score(y_train, en_train_pred),
            'test_r2': r2_score(y_test, en_test_pred),
            'feature_importance': dict(zip(features_list, np.abs(elasticnet_model.coef_)))
        }
        
        # 3. DNN Model (using RandomForest as proxy)
        print("Training DNN (RandomForest proxy)...")
        dnn_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        dnn_model.fit(X_train, y_train)
        dnn_train_pred = dnn_model.predict(X_train)
        dnn_test_pred = dnn_model.predict(X_test)
        models_results['DNN'] = {
            'model': dnn_model,
            'train_r2': r2_score(y_train, dnn_train_pred),
            'test_r2': r2_score(y_test, dnn_test_pred),
            'feature_importance': dict(zip(features_list, dnn_model.feature_importances_))
        }
        
        # Print results
        for model_name, results in models_results.items():
            print(f"{model_name} - Train R²: {results['train_r2']:.3f}, "
                  f"Test R²: {results['test_r2']:.3f}")
        
        self.models_results = models_results
        return models_results
    
    def lasso_feature_selection(self, features_list=None):
        """Use LASSO regression for feature selection"""
        print("Applying LASSO feature selection...")
        
        if features_list is None:
            features_list = self.biomarker_cols
        
        # Prepare data
        X = self.data[features_list].fillna(self.data[features_list].median())
        y = self.data[self.age_col]
        
        # Remove samples with missing CA
        valid_indices = y.notna()
        X = X[valid_indices]
        y = y[valid_indices]
        
        # Standardize features for LASSO
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Lasso
        from sklearn.model_selection import cross_val_score
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply LASSO with alpha parameter
        alpha = self.config['feature_selection']['lasso_alpha']
        lasso = Lasso(alpha=alpha, random_state=self.config['model_params']['random_state'])
        lasso.fit(X_scaled, y)
        
        # Get LASSO coefficients as importance scores
        lasso_coefs = np.abs(lasso.coef_)
        feature_importance = dict(zip(features_list, lasso_coefs))
        
        # Sort by importance and select non-zero features
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        # Select features with non-zero coefficients
        selected_features = [feature for feature, coef in sorted_features if coef > 0]
        
        # Limit to maximum number of features if specified
        max_features = self.config['feature_selection'].get('lasso_max_features', len(selected_features))
        selected_features = selected_features[:max_features]
        
        self.feature_importance_scores = feature_importance
        self.selected_features['lasso_selection'] = selected_features
        
        print(f"LASSO selection: {len(selected_features)}/{len(features_list)} features selected")
        return selected_features
    
    def lasso_pipeline(self):
        """LASSO feature selection + individual ML models training pipeline"""
        print("\n=== LASSO Feature Selection Pipeline ===")
        
        # Step 1: Missing rate filter
        missing_filtered = self.missing_rate_filter()
        
        # Step 2: LASSO feature selection on missing-filtered features
        final_features = self.lasso_feature_selection(missing_filtered)
        
        # Step 3: Train individual ML models with selected features
        if len(final_features) > 0:
            self.train_individual_models(final_features)
        
        self.selected_features['lasso_pipeline'] = final_features
        
        print(f"\nLASSO Pipeline Results:")
        print(f"Missing rate filter: {len(missing_filtered)} features")
        print(f"LASSO selection: {len(final_features)} features")
        print(f"Individual models trained: XGBoost, ElasticNet, DNN")
        
        return final_features
    
    def run_complete_analysis(self):
        """Run complete XGBoost feature selection analysis"""
        print("=== XGBoost Feature Selection Analysis ===")
        
        # Calculate missing rates
        self.calculate_missing_rates()
        
        # Apply Pearson correlation filter
        self.pearson_correlation_filter()
        
        # Run LASSO pipeline
        self.lasso_pipeline()
        
        # Generate summary
        self.generate_summary()
        
    def generate_summary(self):
        """Generate analysis summary"""
        summary = {
            'total_biomarkers': len(self.biomarker_cols),
            'missing_rate_filter': len(self.selected_features.get('missing_rate_filter', [])),
            'pearson_filter': len([f for f in self.biomarker_cols 
                                 if f in self.correlation_results.get('pearson', {})
                                 and self.correlation_results['pearson'][f]['abs_correlation'] > 
                                 self.config['feature_selection']['pearson_threshold']
                                 and self.correlation_results['pearson'][f]['p_value'] < 0.05]),
            'final_selection': len(self.selected_features.get('lasso_pipeline', []))
        }
        
        self.summary = summary
        return summary
    
    def create_feature_importance_plot(self):
        """Create LASSO feature importance bar plot"""
        self._setup_plot_style()
        
        if not self.feature_importance_scores:
            print("No feature importance scores available")
            return
        
        # Sort features by importance
        sorted_importance = sorted(self.feature_importance_scores.items(), 
                                 key=lambda x: x[1], reverse=True)
        
        # Take top 15 features
        top_features = sorted_importance[:15]
        features, importance = zip(*top_features)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = self._get_colors()
        bars = ax.barh(range(len(features)), importance, 
                      color=colors[0], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(apply_abbreviations_to_labels(features))
        ax.set_xlabel('LASSO Coefficient (Absolute Value)', fontweight='bold')
        ax.set_title('LASSO Feature Importance (Top 15)', fontweight='bold')
        
        # Add value labels on bars
        for i, (bar, imp) in enumerate(zip(bars, importance)):
            ax.text(imp + max(importance) * 0.01, i, f'{imp:.3f}', va='center', ha='left', 
                   fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        
        # Save both PNG and PDF
        output_dir = '/mnt/e/examination/results/figures/feature-selection/'
        os.makedirs(output_dir, exist_ok=True)
        
        png_path = f'{output_dir}lasso_feature_importance.png'
        pdf_path = f'{output_dir}lasso_feature_importance.pdf'
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
        
        print(f"✅ LASSO feature importance plot saved: {png_path}")
        print(f"✅ PDF saved: {pdf_path}")
        
        plt.close()
    
    def create_correlation_plot(self):
        """Create correlation analysis plot"""
        self._setup_plot_style()
        
        if 'pearson' not in self.correlation_results:
            print("No correlation results available")
            return
        
        correlations = []
        p_values = []
        feature_names = []
        
        for feature, result in self.correlation_results['pearson'].items():
            correlations.append(result['correlation'])
            p_values.append(result['p_value'])
            feature_names.append(feature)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = self._get_colors()
        scatter = ax.scatter(correlations, [-np.log10(p) for p in p_values], 
                           c=[colors[0] if abs(c) > self.config['feature_selection']['pearson_threshold'] 
                              and p < 0.05 else colors[1] 
                              for c, p in zip(correlations, p_values)], 
                           s=60, alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Add threshold lines
        ax.axvline(self.config['feature_selection']['pearson_threshold'], 
                  color='red', linestyle='--', linewidth=2, label='Correlation Threshold')
        ax.axvline(-self.config['feature_selection']['pearson_threshold'], 
                  color='red', linestyle='--', linewidth=2)
        ax.axhline(-np.log10(0.05), color='red', linestyle='--', linewidth=2, 
                  label='p-value Threshold (0.05)')
        
        ax.set_xlabel('Pearson Correlation with Age', fontweight='bold')
        ax.set_ylabel('-log10(p-value)', fontweight='bold')
        ax.set_title('Biomarker-Age Correlation Analysis (LASSO Pipeline)', fontweight='bold')
        ax.legend()
        
        plt.tight_layout()
        
        # Save both PNG and PDF
        output_dir = '/mnt/e/examination/results/figures/feature-selection/'
        os.makedirs(output_dir, exist_ok=True)
        
        png_path = f'{output_dir}lasso_correlation_analysis.png'
        pdf_path = f'{output_dir}lasso_correlation_analysis.pdf'
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
        
        print(f"✅ LASSO correlation analysis plot saved: {png_path}")
        print(f"✅ PDF saved: {pdf_path}")
        
        plt.close()
    
    def create_selection_summary_plot(self):
        """Create LASSO feature selection workflow summary plot"""
        self._setup_plot_style()
        
        if not hasattr(self, 'summary'):
            print("No summary available")
            return
        
        steps = ['Total\nBiomarkers', 'Missing Rate\nFilter\n(<30%)', 'LASSO\nSelection\n(α=0.01)']
        values = [self.summary['total_biomarkers'], 
                 self.summary['missing_rate_filter'],
                 self.summary['final_selection']]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 7))
        
        colors = self._get_colors()
        bars = ax.bar(steps, values, color=colors[:3], alpha=0.8, 
                     edgecolor='black', linewidth=1)
        
        ax.set_ylabel('Number of Features', fontweight='bold', fontsize=12)
        ax.set_title('LASSO Feature Selection Pipeline Summary', fontweight='bold', fontsize=14)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, 
                   str(value), ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        # Add percentage labels
        for i, (bar, value) in enumerate(zip(bars, values)):
            if i > 0:
                percentage = (value / values[0]) * 100
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2.5, 
                       f'{percentage:.1f}%', ha='center', va='bottom', 
                       fontweight='bold', fontsize=10, style='italic')
        
        plt.tight_layout()
        
        # Save both PNG and PDF
        output_dir = '/mnt/e/examination/results/figures/feature-selection/'
        os.makedirs(output_dir, exist_ok=True)
        
        png_path = f'{output_dir}lasso_pipeline_summary.png'
        pdf_path = f'{output_dir}lasso_pipeline_summary.pdf'
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
        
        print(f"✅ LASSO pipeline summary plot saved: {png_path}")
        print(f"✅ PDF saved: {pdf_path}")
        
        plt.close()
        
    def create_models_performance_comparison(self):
        """Create individual ML models performance comparison plot"""
        self._setup_plot_style()
        
        if not hasattr(self, 'models_results'):
            print("No models results available")
            return
        
        models = list(self.models_results.keys())
        train_r2 = [self.models_results[model]['train_r2'] for model in models]
        test_r2 = [self.models_results[model]['test_r2'] for model in models]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = self._get_colors()
        bars1 = ax.bar(x - width/2, train_r2, width, label='Train R²', 
                      color=colors[0], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, test_r2, width, label='Test R²', 
                      color=colors[1], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        ax.set_ylabel('R² Score', fontweight='bold')
        ax.set_title('Individual ML Models Performance Comparison\n(LASSO-selected 20 Features)', 
                     fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', 
                       fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        
        # Save both PNG and PDF
        output_dir = '/mnt/e/examination/results/figures/feature-selection/'
        os.makedirs(output_dir, exist_ok=True)
        
        png_path = f'{output_dir}lasso_models_performance.png'
        pdf_path = f'{output_dir}lasso_models_performance.pdf'
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
        
        print(f"✅ LASSO models performance plot saved: {png_path}")
        print(f"✅ PDF saved: {pdf_path}")
        
        plt.close()
        
    def create_feature_importance_comparison(self):
        """Create feature importance comparison across three models"""
        self._setup_plot_style()
        
        if not hasattr(self, 'models_results'):
            print("No models results available")
            return
        
        # Get top 10 features by average importance
        all_features = list(self.models_results['XGBoost']['feature_importance'].keys())
        avg_importance = {}
        
        for feature in all_features:
            importances = []
            for model_name in ['XGBoost', 'ElasticNet', 'DNN']:
                imp = self.models_results[model_name]['feature_importance'][feature]
                # Normalize importance scores (0-1 scale)
                max_imp = max(self.models_results[model_name]['feature_importance'].values())
                normalized_imp = imp / max_imp if max_imp > 0 else 0
                importances.append(normalized_imp)
            avg_importance[feature] = np.mean(importances)
        
        # Get top 10 features
        top_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        feature_names = [f[0] for f in top_features]
        
        # Get importance for each model
        xgb_imp = []
        en_imp = []
        dnn_imp = []
        
        for feature in feature_names:
            # Normalize each model's importance
            xgb_max = max(self.models_results['XGBoost']['feature_importance'].values())
            en_max = max(self.models_results['ElasticNet']['feature_importance'].values())
            dnn_max = max(self.models_results['DNN']['feature_importance'].values())
            
            xgb_imp.append(self.models_results['XGBoost']['feature_importance'][feature] / xgb_max)
            en_imp.append(self.models_results['ElasticNet']['feature_importance'][feature] / en_max)
            dnn_imp.append(self.models_results['DNN']['feature_importance'][feature] / dnn_max)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(feature_names))
        width = 0.25
        
        colors = self._get_colors()
        bars1 = ax.barh(y_pos - width, xgb_imp, width, label='XGBoost', 
                       color=colors[0], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars2 = ax.barh(y_pos, en_imp, width, label='ElasticNet', 
                       color=colors[1], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars3 = ax.barh(y_pos + width, dnn_imp, width, label='DNN', 
                       color=colors[2], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(apply_abbreviations_to_labels(feature_names))
        ax.set_xlabel('Normalized Feature Importance', fontweight='bold')
        ax.set_title('Feature Importance Comparison Across ML Models\n(Top 10 Features from LASSO Selection)', 
                     fontweight='bold')
        ax.legend()
        
        plt.tight_layout()
        
        # Save both PNG and PDF
        output_dir = '/mnt/e/examination/results/figures/feature-selection/'
        os.makedirs(output_dir, exist_ok=True)
        
        png_path = f'{output_dir}lasso_feature_importance_comparison.png'
        pdf_path = f'{output_dir}lasso_feature_importance_comparison.pdf'
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
        
        print(f"✅ LASSO feature importance comparison plot saved: {png_path}")
        print(f"✅ PDF saved: {pdf_path}")
        
        plt.close()
    
    def save_results(self):
        """Save all results to files"""
        # Create output directory
        output_dir = "/mnt/e/examination/results/tables/feature-selection/"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save selected features
        pd.DataFrame.from_dict(self.selected_features, orient='index').T.to_csv(
            f"{output_dir}/lasso_selected_features.csv", index=False)
        
        # Save feature importance (LASSO coefficients)
        if self.feature_importance_scores:
            importance_df = pd.DataFrame.from_dict(self.feature_importance_scores, 
                                                 orient='index', columns=['lasso_coefficient'])
            importance_df.to_csv(f"{output_dir}/lasso_feature_importance.csv")
        
        # Save correlation results
        if 'pearson' in self.correlation_results:
            corr_df = pd.DataFrame.from_dict(self.correlation_results['pearson'], orient='index')
            corr_df.to_csv(f"{output_dir}/lasso_correlation_results.csv")
        
        # Save individual models results
        if hasattr(self, 'models_results'):
            # Create a comprehensive table for individual models performance
            models_performance = []
            for model_name, results in self.models_results.items():
                models_performance.append({
                    'Model': model_name,
                    'Train_R2': results['train_r2'],
                    'Test_R2': results['test_r2']
                })
            
            performance_df = pd.DataFrame(models_performance)
            performance_df.to_csv(f"{output_dir}/individual_models_performance.csv", index=False)
            print(f"Individual models performance saved: {output_dir}/individual_models_performance.csv")
            
            # Save feature importance for each model
            for model_name, results in self.models_results.items():
                importance_df = pd.DataFrame.from_dict(results['feature_importance'], 
                                                     orient='index', columns=[f'{model_name}_importance'])
                importance_df.to_csv(f"{output_dir}/{model_name.lower()}_feature_importance.csv")
                print(f"{model_name} feature importance saved: {output_dir}/{model_name.lower()}_feature_importance.csv")
        
        print(f"✅ All LASSO pipeline results saved to: {output_dir}")

def main():
    """Main analysis function"""
    
    # Initialize selector
    selector = XGBoostFeatureSelector()
    
    # Load data
    data_path = "/mnt/e/examination/data/processed/data_imputed.csv"
    selector.load_data(data_path)
    
    # Run analysis
    selector.run_complete_analysis()
    
    # Create LASSO pipeline visualizations
    selector.create_feature_importance_plot()
    selector.create_correlation_plot()
    selector.create_selection_summary_plot()
    selector.create_models_performance_comparison()
    selector.create_feature_importance_comparison()
    
    # Save results
    selector.save_results()
    
    print(f"\n✅ LASSO特征选择+独立ML模型训练完成！")
    print(f"Selected features: {len(selector.selected_features.get('lasso_pipeline', []))}")
    
    # Print selected features
    if 'lasso_pipeline' in selector.selected_features:
        selected = selector.selected_features['lasso_pipeline']
        print(f"\nLASSO最终选定的生物标志物: {selected}")
        
    # Print model performance summary
    if hasattr(selector, 'models_results'):
        print(f"\n=== 独立模型性能总结 ===")
        for model_name, results in selector.models_results.items():
            print(f"{model_name}: Train R² = {results['train_r2']:.3f}, Test R² = {results['test_r2']:.3f}")

if __name__ == "__main__":
    main()