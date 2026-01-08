#!/usr/bin/env python3
import os
import argparse
import yaml
import joblib
import pandas as pd

from data_preprocessing import load_data, drop_unwanted_columns, remove_leakage
from features import basic_features
from models import build_preprocessor, build_pipelines
from evaluation import evaluate_classification, evaluate_regression

def main(cfg_path):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    data_path = cfg.get('data_path') or 'data/features_data.csv'
    df = load_data(data_path)

    # apply features if not already
    df = basic_features(df)

    # target column
    target = cfg.get('target', {}).get('column', 'high_sales')
    task_is_class = cfg.get('target', {}).get('classification', True)

    df = df.dropna(subset=[target])

    # prepare X,y
    X = drop_unwanted_columns(df)
    y = df[target]
    X = remove_leakage(X)

    # train-test split
    from sklearn.model_selection import train_test_split
    if task_is_class:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=cfg.get('random_state',42), stratify=y)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=cfg.get('random_state',42))

    preproc = build_preprocessor(X_train, high_card_thresh=cfg.get('feature_engineering', {}).get('high_card_threshold', 20))
    pipelines = build_pipelines(preproc, task='classification' if task_is_class else 'regression', random_state=cfg.get('random_state',42))

    os.makedirs(cfg.get('model_dir','models'), exist_ok=True)
    os.makedirs(cfg.get('results_dir','results'), exist_ok=True)

    results = []
    for name, pipe in pipelines.items():
        print('Training', name)
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, os.path.join(cfg.get('model_dir','models'), f'{name}_pipeline.joblib'))
        print('Saved model', name)
        if task_is_class:
            metrics = evaluate_classification(pipe, X_test, y_test, name=name)
        else:
            metrics = evaluate_regression(pipe, X_test, y_test, name=name)
        results.append(metrics)

    # baseline
    from sklearn.dummy import DummyClassifier, DummyRegressor
    if task_is_class:
        dummy = DummyClassifier(strategy='most_frequent')
    else:
        dummy = DummyRegressor(strategy='mean')
    dummy.fit(X_test, y_test)
    if task_is_class:
        results.append(evaluate_classification(dummy, X_test, y_test, name='baseline'))
    else:
        results.append(evaluate_regression(dummy, X_test, y_test, name='baseline'))

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(os.path.join(cfg.get('results_dir','results'), 'metrics_summary.csv'), index=False)
    print('Training complete. Metrics saved to results/metrics_summary.csv')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-c', default='configs/default.yaml')
    args = p.parse_args()
    main(args.config)
