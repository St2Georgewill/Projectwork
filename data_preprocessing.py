import os
import pandas as pd
import numpy as np

def load_data(path_csv=None):
    # prefer provided path, else look for features_data.csv or cleaned_data.csv
    candidates = []
    if path_csv:
        candidates.append(path_csv)
    candidates.extend(['data/features_data.csv', 'cleaned_data.csv', 'raw_backup.csv', 'amazon_products_sales_data_uncleaned.csv'])
    for p in candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p, parse_dates=['collected_at'], low_memory=False)
            return df
    raise FileNotFoundError('No data file found among candidates: ' + ','.join(candidates))

def drop_unwanted_columns(df, drop_list=None):
    if drop_list is None:
        drop_list = ['product_url','image_url','title','collected_at']
    existing = [c for c in drop_list if c in df.columns]
    return df.drop(columns=existing, errors='ignore')

def remove_leakage(df):
    for leak in ['bought_last_month_num','bought_in_last_month','bought_in_last_month_num']:
        if leak in df.columns:
            df = df.drop(columns=[leak], errors='ignore')
    return df
