import yaml
import pickle
import shap
import pandas as pd
import numpy as np
import warnings
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

from features import extract_ultralite, generate_ultralite_names

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("--- SHAP FEATURE EVALUATION ---")
    
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    with open(MODELS_DIR / "rf_ultralite.pkl", "rb") as f:
        model = pickle.load(f)

    df = pd.read_csv(ROOT_DIR / config["data"]["filepath"]).dropna(
        subset=[config["data"]["target_col"]]
    ).reset_index(drop=True)
    
    feature_cols = config['data']['feature_cols']
    target_col = config['data']['target_col']
    time_col = config['data']['datetime_col']
    window_size = config['windowing']['window_size']

    df_sample = df.head(2000 + window_size)
    X, y, _ = extract_ultralite(df_sample, feature_cols, target_col, time_col, window_size)
    
    feature_names = generate_ultralite_names(feature_cols)
    X_df = pd.DataFrame(X, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)

    if isinstance(shap_values, list):
        feature_importance = np.zeros(X_df.shape[1])
        for class_vals in shap_values:
            feature_importance += np.abs(class_vals).mean(axis=0)
    elif len(shap_values.shape) == 3:
        feature_importance = np.abs(shap_values).mean(axis=(0, 2))
    else:
        feature_importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({'Feature_Name': feature_names, 'Mean_Absolute_SHAP': feature_importance})
    importance_df = importance_df.sort_values(by='Mean_Absolute_SHAP', ascending=False).reset_index(drop=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = REPORTS_DIR / "shap_importance_report.csv"
    importance_df.to_csv(out_file, index=False)
    
    print("\n" + "-" * 60)
    for idx, row in importance_df.head(15).iterrows():
        print(f"{row['Feature_Name']:<30} | {row['Mean_Absolute_SHAP']:.6f}")
    print(f"Đã lưu toàn bộ thông số vào: '{out_file}'")