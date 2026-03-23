import pandas as pd
import yaml
import time
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"

# Import chung từ module features
from features import extract_ultralite, generate_ultralite_names

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("--- STARTING MULTICOLLINEARITY CHECK: VIF ANALYSIS ---")
    
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        df = pd.read_csv(ROOT_DIR / config["data"]["filepath"])
        df = df.dropna(subset=[config['data']['target_col']]).reset_index(drop=True)
        
        feature_cols = config['data']['feature_cols']
        target_col = config['data']['target_col']
        time_col = config['data']['datetime_col']
        window_size = config['windowing']['window_size']
        
        df_sample = df.head(10000 + window_size)
    except Exception as e:
        print(f"Error: Initialization failed: {e}")
        exit()

    X_final, _, _ = extract_ultralite(df_sample, feature_cols, target_col, time_col, window_size)
    feature_names = generate_ultralite_names(feature_cols)
    df_X = pd.DataFrame(X_final, columns=feature_names)
    
    print(f"Step 1: Calculating VIF scores for {df_X.shape[1]} features...")
    start_time = time.perf_counter()
    
    vif_data = pd.DataFrame()
    vif_data["Feature"] = df_X.columns
    X_vif_input = df_X.assign(const=1).values 
    
    vif_scores = [variance_inflation_factor(X_vif_input, i) for i in range(df_X.shape[1])]
        
    vif_data["VIF_Score"] = vif_scores
    vif_data = vif_data.sort_values(by="VIF_Score", ascending=False).reset_index(drop=True)
    
    print("\n" + "-" * 70)
    print(f"{'FEATURE NAME':<30} | {'VIF SCORE':<10} | {'ASSESSMENT'}")
    print("-" * 70)
    for index, row in vif_data.iterrows():
        feat = row['Feature']
        score = row['VIF_Score']
        status = "RISK (High Multicollinearity)" if score > 10 else ("CAUTION (Moderate)" if score > 5 else "EXCELLENT (Independent)")
        print(f"{feat:<30} | {score:<10.2f} | {status}")