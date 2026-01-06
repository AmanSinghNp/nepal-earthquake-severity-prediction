"""
Leakage Diagnostic Script
Checks for remaining data leakage in the pipeline
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import recall_score, confusion_matrix

# Load the processed data
df = pd.read_csv('data/processed/nepal_seismicity_master.csv')

print('='*60)
print('LEAKAGE DIAGNOSTIC')
print('='*60)

# Check 1: Feature correlation with target
features = ['depth_log', 'lat_offset', 'lon_offset', 'rolling_count_7d', 
            'rolling_count_30d', 'rolling_mean_mag_30d', 'days_since_last_major']

print('\n1. FEATURE CORRELATION WITH TARGET (is_major)')
print('-'*50)
for feat in features:
    if feat in df.columns:
        corr = df[feat].corr(df['is_major'])
        flag = ' <-- SUSPICIOUS!' if abs(corr) > 0.3 else ''
        print(f'   {feat:25s}: {corr:+.4f}{flag}')

# Check 2: Test set distribution
print('\n2. TEST SET (2024+) ANALYSIS')
print('-'*50)
test = df[df['year'] > 2023]
print(f'   Total test samples: {len(test)}')
print(f'   Major events: {test["is_major"].sum()}')
print(f'   Major percent: {test["is_major"].mean()*100:.1f}%')

# Check 3: Days since last major for major events
print('\n3. DAYS_SINCE_LAST_MAJOR FOR MAJOR EVENTS')
print('-'*50)
major = df[df['is_major'] == 1]
minor = df[df['is_major'] == 0]
print(f'   For MAJOR events:')
print(f'     Min: {major["days_since_last_major"].min():.1f}')
print(f'     Mean: {major["days_since_last_major"].mean():.1f}')
print(f'     Events with <7 days: {(major["days_since_last_major"] < 7).sum()}/{len(major)}')
print(f'   For MINOR events:')
print(f'     Mean: {minor["days_since_last_major"].mean():.1f}')

# Check 4: Rolling mean magnitude comparison
print('\n4. ROLLING_MEAN_MAG_30D COMPARISON')
print('-'*50)
print(f'   Minor events avg: {minor["rolling_mean_mag_30d"].mean():.3f}')
print(f'   Major events avg: {major["rolling_mean_mag_30d"].mean():.3f}')
diff = major["rolling_mean_mag_30d"].mean() - minor["rolling_mean_mag_30d"].mean()
if abs(diff) > 0.3:
    print(f'   WARNING: Large difference ({diff:.3f}) may indicate leakage!')

# Check 5: Shuffle test
print('\n5. SHUFFLE TEST')
print('-'*50)
print('   If temporal recall >> shuffled recall, there may be temporal effects')

X = df[features]
y = df['is_major']

# Temporal split (no shuffle)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    ('scl', StandardScaler()), 
    ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
recall_temporal = recall_score(y_test, y_pred)
cm_temporal = confusion_matrix(y_test, y_pred)

# Random shuffle
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
pipe_s = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    ('scl', StandardScaler()), 
    ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
])
pipe_s.fit(X_train_s, y_train_s)
recall_shuffle = recall_score(y_test_s, pipe_s.predict(X_test_s))

print(f'   Temporal split recall: {recall_temporal:.2%}')
print(f'   Shuffled split recall: {recall_shuffle:.2%}')

if abs(recall_temporal - recall_shuffle) > 0.15:
    print('   WARNING: Large difference - temporal effect may exist!')
else:
    print('   OK: Similar results')

# Check 6: What is the model actually predicting?
print('\n6. PREDICTION DISTRIBUTION (Temporal Split)')
print('-'*50)
print(f'   Confusion Matrix:')
print(f'     TN={cm_temporal[0,0]:4d}  FP={cm_temporal[0,1]:4d}')
print(f'     FN={cm_temporal[1,0]:4d}  TP={cm_temporal[1,1]:4d}')
print(f'   Predicted as Major: {y_pred.sum()} / {len(y_pred)} ({y_pred.mean()*100:.1f}%)')
print(f'   Actual Major: {y_test.sum()} / {len(y_test)} ({y_test.mean()*100:.1f}%)')

if y_pred.mean() > 0.7:
    print('\n   !! MODEL PREDICTS ALMOST EVERYTHING AS MAJOR !!')
    print('   This explains high recall but is NOT a data leak.')
    print('   Its just an aggressive strategy from class_weight=balanced.')

# Check 7: Feature importances
print('\n7. FEATURE IMPORTANCES')
print('-'*50)
coefs = pipe.named_steps['clf'].coef_[0]
for feat, coef in sorted(zip(features, coefs), key=lambda x: abs(x[1]), reverse=True):
    print(f'   {feat:25s}: {coef:+.4f}')

print('\n' + '='*60)
print('CONCLUSION')
print('='*60)
