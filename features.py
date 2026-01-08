import numpy as np
import pandas as pd

def basic_features(df):
    # title features
    if 'title' in df.columns:
        df['title_char_count'] = df['title'].astype(str).str.len()
        df['title_word_count'] = df['title'].astype(str).str.split().str.len()
        df['title_has_brand_apple'] = df['title'].str.contains('Apple', case=False, na=False).astype(int)
        df['title_has_wireless'] = df['title'].str.contains('wireless|Bluetooth|Wireless', case=False, na=False).astype(int)
    else:
        df['title_char_count'] = np.nan
        df['title_word_count'] = np.nan

    # image presence
    if 'image_url' in df.columns:
        df['has_image'] = (~df['image_url'].isna()).astype(int)
    else:
        df['has_image'] = 0

    # price-derived
    if 'price' in df.columns:
        df['price_log1p'] = np.log1p(df['price'].clip(lower=0))

    # date parts
    if 'collected_at' in df.columns:
        df['collected_at'] = pd.to_datetime(df['collected_at'], errors='coerce')
        df['collected_month'] = df['collected_at'].dt.month
        df['collected_day'] = df['collected_at'].dt.day
        df['collected_dow'] = df['collected_at'].dt.dayofweek
        df['collected_hour'] = df['collected_at'].dt.hour
        min_date = df['collected_at'].min()
        df['days_since_first_collected'] = (df['collected_at'] - min_date).dt.days

    return df
