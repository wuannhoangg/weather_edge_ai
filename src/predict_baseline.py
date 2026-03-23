import os
import time
import yaml
import pickle
import pandas as pd
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

warnings.filterwarnings("ignore")

def prepare_tsfresh_format(df, feature_cols, window_size=24):
    df_formatted = []
    limit = len(df) - window_size
    for i in range(limit):
        window_data = df[feature_cols].iloc[i : i + window_size].values
        for t, row in enumerate(window_data):
            df_formatted.append([i, t] + list(row))
    columns = ['window_id', 'time_step'] + feature_cols
    return pd.DataFrame(df_formatted, columns=columns)

if __name__ == "__main__":
    print("--- STARTING INFERENCE PIPELINE: BASELINE (TSFRESH) ---")

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        with open(MODELS_DIR / "rf_baseline_tsfresh.pkl", "rb") as f:
            clf = pickle.load(f)

        with open(MODELS_DIR / "label_encoder_baseline.pkl", "rb") as f:
            le = pickle.load(f)
    except Exception as e:
        print(f"Error: Initialization failed: {e}")
        exit()

    raw_path = input("Enter test CSV path [default: data/Test.csv]: ").strip()

    if raw_path:
        data_path = Path(raw_path)
        if not data_path.is_absolute():
            data_path = ROOT_DIR / data_path
    else:
        data_path = ROOT_DIR / config["data"]["filetestpath"]

    df_test = pd.read_csv(data_path)
    window_size = config['windowing']['window_size']
    feature_cols = config['data']['feature_cols']

    print(f"Step 1: Extracting tsfresh features for {len(df_test)-window_size} samples...")
    df_ts = prepare_tsfresh_format(df_test, feature_cols, window_size)
    X_features = extract_features(
        df_ts, 
        column_id="window_id", 
        column_sort="time_step", 
        default_fc_parameters=MinimalFCParameters(), 
        n_jobs=0
    )
    
    print("Step 2: Running baseline inference...")
    y_pred_encoded = clf.predict(X_features)
    
    prediction_times = df_test[config['data']['datetime_col']].values[window_size:]
    df_results = pd.DataFrame({
        'Datetime': prediction_times,
        'Predicted': le.inverse_transform(y_pred_encoded)
    })
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / "predicted_baseline.csv"
    df_results.to_csv(out_file, index=False)
    print(f"--- INFERENCE COMPLETED ---")
    print(f"Results exported to  : {out_file}")