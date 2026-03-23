import os
import yaml
import pickle
import pandas as pd
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
from pathlib import Path

from features import extract_ultralite

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("--- STARTING TRAINING PIPELINE: ULTRA-LITE ---")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    df = pd.read_csv(ROOT_DIR / config["data"]["filepath"])
    df = df.dropna(subset=[config["data"]["target_col"]]).reset_index(drop=True)
    
    features_cols = config['data']['feature_cols']
    target_col = config['data']['target_col']
    time_col = config['data']['datetime_col']
    window_size = config['windowing']['window_size']
    
    print("Step 1: Preprocessing and feature extraction...")
    X, y, t_time = extract_ultralite(df, features_cols, target_col, time_col, window_size)
    print(f"Extraction completed: {X.shape[1]} features in {t_time:.4f}s")
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    split_idx = int(len(X) * config['data']['train_split_ratio'])
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y_encoded[:split_idx], y_encoded[split_idx:]
    
    # Sử dụng config siêu tham số trực tiếp (giả định max_depth=6 đã được tìm ra ở bước EDA)
    final_params = config['model']['hyperparameters'].copy()
    clf = RandomForestClassifier(**final_params)
    
    print("Training final model...")
    train_start = time.perf_counter()
    clf.fit(X_train, y_train)
    print(f"Training completed in {time.perf_counter() - train_start:.2f}s")

    inf_start = time.perf_counter()
    y_pred = clf.predict(X_test)
    inf_time = (time.perf_counter() - inf_start) / len(X_test) * 1000 
    
    acc = accuracy_score(y_test, y_pred)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "rf_ultralite.pkl", "wb") as f:
        pickle.dump(clf, f)

    with open(MODELS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    model_size_kb = (MODELS_DIR / "rf_ultralite.pkl").stat().st_size / 1024

    print("\n--- FINAL CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))
    print(f"Total Features     : {X.shape[1]}")
    print(f"Validation Accuracy: {acc*100:.2f}%")
    print(f"Model Size         : {model_size_kb:.2f} KB")