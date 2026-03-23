import os
import yaml
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATA_DIR = ROOT_DIR / "data"

warnings.filterwarnings("ignore")

def evaluate(predict_csv, original_csv, target_col, datetime_col):
    df_pred = pd.read_csv(predict_csv)
    df_orig = pd.read_csv(original_csv)
    
    pred_col = [c for c in df_pred.columns if c != 'Datetime'][0]
    
    merged = pd.merge(df_pred, df_orig[[datetime_col, target_col]], left_on='Datetime', right_on=datetime_col)
    merged = merged.dropna(subset=[target_col])
    
    y_true = merged[target_col].astype(str)
    y_pred = merged[pred_col].astype(str)
    
    print("\n" + "-" * 50)
    print(f"--- EVALUATION REPORT: {predict_csv} ---")
    print(f"Total samples   : {len(merged)}")
    print(f"Total Accuracy  : {accuracy_score(y_true, y_pred)*100:.2f}%")
    print("-" * 50)
    print(classification_report(y_true, y_pred, zero_division=0))

if __name__ == "__main__":
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
        
    print("Select result file to evaluate:")
    print(f"  1. ULTRA-LITE ({DATA_DIR / 'predicted_results.csv'})")
    print(f"  2. BASELINE   ({DATA_DIR / 'predicted_baseline.csv'})")
    choice = input("Enter 1 or 2: ").strip()

    file_to_test = DATA_DIR / "predicted_results.csv" if choice == "1" else DATA_DIR / "predicted_baseline.csv"

    if not file_to_test.exists():
        print(f"Error: File '{file_to_test}' not found. Please run prediction first.")
        exit()

    orig_file = ROOT_DIR / config["data"]["filetestpath"]
    evaluate(file_to_test, orig_file, config["data"]["target_col"], config["data"]["datetime_col"])