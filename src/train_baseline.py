import os
import time
import yaml
import pickle
import numpy as np
import pandas as pd
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

warnings.filterwarnings("ignore")

def create_sliding_windows_fast(df, feature_cols, target_col, window_size=24, max_windows=90000):
    """Tạo format dữ liệu đặc thù cho tsfresh (id, time, values)."""
    data_values = df[feature_cols].values
    target_values = df[target_col].values
    
    df_formatted = []
    y_list = []
    limit = min(len(df) - window_size, max_windows)
    
    for i in range(limit):
        window_data = data_values[i : i + window_size]
        label = target_values[i + window_size]
        for t, row in enumerate(window_data):
            df_formatted.append([i, t] + list(row))
        y_list.append(label)

    columns = ['window_id', 'time_step'] + feature_cols
    return pd.DataFrame(df_formatted, columns=columns), np.array(y_list)

if __name__ == "__main__":
    print("--- STARTING TRAINING PIPELINE: BASELINE (TSFRESH) ---")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    df = pd.read_csv(ROOT_DIR / config["data"]["filepath"])
    df = df.dropna(subset=[config['data']['target_col']]).reset_index(drop=True)
    
    feature_cols = config['data']['feature_cols']
    target_col = config['data']['target_col']
    window_size = config['windowing']['window_size']

    print("Step 1: Creating sliding windows (tsfresh format)...")
    df_tsfresh, y = create_sliding_windows_fast(df, feature_cols, target_col, window_size)

    print("Step 2: Extracting features using TSFRESH...")
    start_extract = time.perf_counter()
    extracted_features = extract_features(
        df_tsfresh, 
        column_id="window_id", 
        column_sort="time_step",
        default_fc_parameters=MinimalFCParameters(),
        n_jobs=0 
    )
    t_extract = time.perf_counter() - start_extract
    print(f"Extraction completed: {extracted_features.shape[1]} features in {t_extract:.4f}s")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    split_idx = int(len(extracted_features) * config['data']['train_split_ratio'])
    X_train, X_test = extracted_features.iloc[:split_idx], extracted_features.iloc[split_idx:]
    y_train, y_test = y_encoded[:split_idx], y_encoded[split_idx:]

    print("Step 3: Training Random Forest classifier...")
    clf = RandomForestClassifier(**config['model']['hyperparameters'])
    clf.fit(X_train, y_train)

    inf_start = time.perf_counter()
    y_pred = clf.predict(X_test)
    inf_time = (time.perf_counter() - inf_start) / len(X_test) * 1000
    acc = accuracy_score(y_test, y_pred)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "rf_baseline_tsfresh.pkl", "wb") as f:
        pickle.dump(clf, f)

    with open(MODELS_DIR / "label_encoder_baseline.pkl", "wb") as f:
        pickle.dump(le, f)

    model_size_kb = (MODELS_DIR / "rf_baseline_tsfresh.pkl").stat().st_size / 1024

    print("\n--- BASELINE CLASSIFICATION REPORT (TSFRESH) ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))
    print(f"Total Features     : {extracted_features.shape[1]}")
    print(f"Validation Accuracy: {acc*100:.2f}%")
    print(f"Model Size         : {model_size_kb:.2f} KB")