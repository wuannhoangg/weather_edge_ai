import os
import yaml
import pickle
import pandas as pd
import time
import warnings
from features import extract_ultralite, extract_calendar_features, get_slope_weights
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

warnings.filterwarnings("ignore")

# (Phần extract_single_window có thể giữ nguyên trong này nếu nó chuyên dụng cho real-time, 
# nhưng bạn gọi các hàm bổ trợ từ features.py)

def extract_single_window(df_window, feature_cols, time_col):
    """MODE 1: Real-time - Trích xuất đặc trưng cho 1 cửa sổ duy nhất."""
    window_size = len(df_window)
    last_dt_series = pd.Series([df_window[time_col].iloc[-1]])
    cal_feats = extract_calendar_features(last_dt_series)[0]
    
    X_data = df_window[feature_cols].values
    extracted_features = []
    slope_weights = get_slope_weights(window_size)

    for col_idx in range(len(feature_cols)):
        col_data = X_data[:, col_idx]
        extracted_features.extend([
            col_data[-1], 
            col_data[-1] - col_data[-2], 
            np.mean(np.abs(np.diff(col_data))), 
            np.dot(col_data, slope_weights)
        ])

    return np.array(extracted_features + list(cal_feats)).reshape(1, -1)

if __name__ == "__main__":
    print("--- WEATHER FORECAST INFERENCE: ULTRA-LITE ---")
    
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    with open(MODELS_DIR / "rf_ultralite.pkl", "rb") as f:
        clf = pickle.load(f)

    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    df_new = pd.read_csv(ROOT_DIR / config["data"]["filetestpath"])
    window_size = config['windowing']['window_size']
    
    # MODE 2: Batch Processing
    X_batch, _, _ = extract_ultralite(df_new, config['data']['feature_cols'], time_col=config['data']['datetime_col'], window_size=window_size)
    prediction_times = df_new[config['data']['datetime_col']].values[window_size:]
    
    y_pred_encoded = clf.predict(X_batch)
    df_results = pd.DataFrame({
        'Datetime': prediction_times,
        'Predicted_Weather': le.inverse_transform(y_pred_encoded)
    })
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / "predicted_results.csv"
    df_results.to_csv(out_file, index=False)
    print(f"Status: Results exported to {out_file}")