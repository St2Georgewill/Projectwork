import os
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def build_preprocessor(X, high_card_thresh=20):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    high_card_cols = [c for c in cat_cols if X[c].nunique(dropna=False) > high_card_thresh]
    low_card_cols = [c for c in cat_cols if c not in high_card_cols]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_low_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat_low', categorical_low_transformer, low_card_cols)
    ], remainder='passthrough')

    return preprocessor

def build_pipelines(preprocessor, task='classification', random_state=42):
    pipelines = {}
    if task == 'classification':
        pipelines['rf'] = Pipeline([('preprocess', preprocessor), ('model', RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1))])
        try:
            from xgboost import XGBClassifier
            pipelines['xgb'] = Pipeline([('preprocess', preprocessor), ('model', XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=200, random_state=random_state))])
        except Exception:
            pass
    else:
        pipelines['rf'] = Pipeline([('preprocess', preprocessor), ('model', RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1))])
        try:
            from xgboost import XGBRegressor
            pipelines['xgb'] = Pipeline([('preprocess', preprocessor), ('model', XGBRegressor(n_estimators=200, random_state=random_state))])
        except Exception:
            pass

    return pipelines
