"""
Advanced Earthquake Prediction Training Pipeline v3.0
======================================================
Features:
- Multiple model strategies (Safety-First vs Balanced)
- Built-in leakage diagnostics
- Class imbalance analysis
- Cost-benefit evaluation
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                             recall_score, precision_score, f1_score)
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# CONFIGURATION
DATA_PATH = 'data/processed/nepal_seismicity_master.csv'
MODEL_DIR = 'models'

FEATURES = [
    'depth_log', 'lat_offset', 'lon_offset',
    'month_sin', 'month_cos', 'hour_sin', 'hour_cos',
    'rolling_count_7d', 'rolling_count_30d', 'rolling_mean_mag_30d', 'days_since_last_major'
]

COST_FN = 10  # Cost of missing a major earthquake
COST_FP = 1   # Cost of false alarm
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def load_data():
    """Load processed data."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Run src/process_data.py first!")
    return pd.read_csv(DATA_PATH)


def check_data_quality(df):
    """Run data quality and leakage checks."""
    print("\n" + "="*60)
    print("DATA QUALITY & LEAKAGE CHECKS")
    print("="*60)
    
    issues = []
    
    # Check 1: Missing values
    missing = df[FEATURES].isnull().sum()
    if missing.sum() > 0:
        print(f"[WARN] Missing values detected:")
        for col, count in missing[missing > 0].items():
            print(f"       {col}: {count} ({count/len(df)*100:.1f}%)")
        issues.append("missing_values")
    else:
        print("[OK] No missing values in features")
    
    # Check 2: Feature correlation with target
    print("\n[CHECK] Feature-Target Correlations:")
    for feat in FEATURES:
        if feat in df.columns:
            corr = df[feat].corr(df['is_major'])
            status = "SUSPICIOUS" if abs(corr) > 0.3 else "OK"
            if abs(corr) > 0.3:
                print(f"  [WARN] {feat}: {corr:+.4f} - HIGH CORRELATION!")
                issues.append(f"high_corr_{feat}")
            else:
                print(f"  [OK]   {feat}: {corr:+.4f}")
    
    # Check 3: Class imbalance
    major_pct = df['is_major'].mean() * 100
    print(f"\n[CHECK] Class Distribution:")
    print(f"  Minor: {(1-df['is_major'].mean())*100:.1f}%")
    print(f"  Major: {major_pct:.1f}%")
    if major_pct < 20:
        print(f"  [INFO] Imbalanced dataset - will use class weighting")
    
    # Check 4: Temporal distribution
    if 'year' in df.columns:
        print(f"\n[CHECK] Temporal Coverage:")
        print(f"  Years: {df['year'].min()} - {df['year'].max()}")
        yearly = df.groupby('year')['is_major'].agg(['count', 'sum', 'mean'])
        for year, row in yearly.iterrows():
            print(f"  {year}: {int(row['count']):4d} events, {int(row['sum']):3d} major ({row['mean']*100:.1f}%)")
    
    return issues


def temporal_split(df, train_end=2020, val_end=2023):
    """3-way temporal split."""
    train = df[df['year'] <= train_end]
    val = df[(df['year'] > train_end) & (df['year'] <= val_end)]
    test = df[df['year'] > val_end]
    return train, val, test


def find_optimal_threshold(y_true, y_proba, strategy='balanced'):
    """
    Find optimal threshold based on strategy.
    - 'safety': Maximize recall (minimize missed events)
    - 'balanced': Maximize F1 score
    - 'cost': Minimize total cost
    """
    results = []
    for thresh in THRESHOLDS:
        y_pred = (y_proba >= thresh).astype(int)
        
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        cost = fn * COST_FN + fp * COST_FP
        
        results.append({
            'threshold': thresh, 'recall': recall, 'precision': precision,
            'f1': f1, 'cost': cost, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
        })
    
    if strategy == 'safety':
        # Max recall, then min FP
        best = max(results, key=lambda x: (x['recall'], -x['fp']))
    elif strategy == 'balanced':
        # Max F1 score
        best = max(results, key=lambda x: x['f1'])
    else:  # cost
        best = min(results, key=lambda x: x['cost'])
    
    return best, results


def train_and_evaluate():
    """Main training pipeline with multiple strategies."""
    print("="*60)
    print("EARTHQUAKE PREDICTION PIPELINE v3.0")
    print("="*60)
    
    # 1. Load Data
    df = load_data()
    print(f"\n[LOAD] {len(df)} samples, {df['is_major'].sum()} major events")
    
    # 2. Data Quality Checks
    issues = check_data_quality(df)
    
    # 3. Temporal Split
    print("\n" + "="*60)
    print("DATA SPLITTING")
    print("="*60)
    train_df, val_df, test_df = temporal_split(df)
    print(f"Train (≤2020): {len(train_df):4d} samples, {train_df['is_major'].sum():3d} major")
    print(f"Val (2021-23): {len(val_df):4d} samples, {val_df['is_major'].sum():3d} major")
    print(f"Test (2024+):  {len(test_df):4d} samples, {test_df['is_major'].sum():3d} major")
    
    X_train, y_train = train_df[FEATURES], train_df['is_major']
    X_val, y_val = val_df[FEATURES], val_df['is_major']
    X_test, y_test = test_df[FEATURES], test_df['is_major']
    
    # 4. Define Models
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    models = {
        'Logistic (Balanced)': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        'Logistic (Unweighted)': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(class_weight=None, max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1))
        ])
    }
    
    if HAS_XGBOOST:
        models['XGBoost'] = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', XGBClassifier(n_estimators=200, scale_pos_weight=scale_pos_weight,
                                  random_state=42, use_label_encoder=False, eval_metric='logloss', verbosity=0))
        ])
    
    # 5. Train and evaluate each model with multiple strategies
    all_results = []
    
    for model_name, pipeline in models.items():
        print(f"\n--- Training: {model_name} ---")
        pipeline.fit(X_train, y_train)
        
        # Get validation probabilities
        y_val_proba = pipeline.predict_proba(X_val)[:, 1]
        
        for strategy in ['safety', 'balanced', 'cost']:
            best, _ = find_optimal_threshold(y_val, y_val_proba, strategy)
            
            # Apply to test set
            y_test_proba = pipeline.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_proba >= best['threshold']).astype(int)
            
            test_recall = recall_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred, zero_division=0)
            test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
            
            # Cost calculation
            fn = ((y_test_pred == 0) & (y_test == 1)).sum()
            fp = ((y_test_pred == 1) & (y_test == 0)).sum()
            cost = fn * COST_FN + fp * COST_FP
            max_cost = y_test.sum() * COST_FN
            cost_reduction = (1 - cost / max_cost) * 100 if max_cost > 0 else 0
            
            all_results.append({
                'model': model_name,
                'strategy': strategy,
                'threshold': best['threshold'],
                'val_recall': best['recall'],
                'val_f1': best['f1'],
                'test_recall': test_recall,
                'test_precision': test_precision,
                'test_f1': test_f1,
                'cost_reduction': cost_reduction,
                'pipeline': pipeline
            })
    
    # 6. Results Summary
    print("\n" + "="*70)
    print("RESULTS COMPARISON")
    print("="*70)
    print(f"{'Model':<22} {'Strategy':<10} {'Thresh':>7} {'Recall':>8} {'Prec':>7} {'F1':>7} {'Cost%':>7}")
    print("-"*70)
    
    for r in sorted(all_results, key=lambda x: (-x['test_f1'], -x['test_recall'])):
        print(f"{r['model']:<22} {r['strategy']:<10} {r['threshold']:>7.1f} "
              f"{r['test_recall']:>7.1%} {r['test_precision']:>6.1%} {r['test_f1']:>6.3f} {r['cost_reduction']:>6.1f}%")
    
    # 7. Recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    # Best for safety
    safety_best = max([r for r in all_results if r['strategy'] == 'safety'], key=lambda x: x['test_recall'])
    print(f"[SAFETY-FIRST] {safety_best['model']} @ {safety_best['threshold']}")
    print(f"  → Recall: {safety_best['test_recall']:.1%} (misses fewest events)")
    
    # Best balanced
    balanced_best = max([r for r in all_results if r['strategy'] == 'balanced'], key=lambda x: x['test_f1'])
    print(f"\n[BALANCED] {balanced_best['model']} @ {balanced_best['threshold']}")
    print(f"  → F1: {balanced_best['test_f1']:.3f} (best precision/recall trade-off)")
    
    # 8. Save Models
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    joblib.dump({
        'model': safety_best['pipeline'],
        'threshold': safety_best['threshold'],
        'strategy': 'safety',
        'features': FEATURES,
        'metrics': safety_best
    }, os.path.join(MODEL_DIR, 'model_safety.pkl'))
    
    joblib.dump({
        'model': balanced_best['pipeline'],
        'threshold': balanced_best['threshold'],
        'strategy': 'balanced',
        'features': FEATURES,
        'metrics': balanced_best
    }, os.path.join(MODEL_DIR, 'model_balanced.pkl'))
    
    print(f"\n[SAVED] models/model_safety.pkl")
    print(f"[SAVED] models/model_balanced.pkl")


if __name__ == "__main__":
    train_and_evaluate()
