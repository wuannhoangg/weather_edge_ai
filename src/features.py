import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import time

def extract_calendar_features(dt_series):
    """Trích xuất 4 tính năng chu kỳ lượng giác từ cột thời gian."""
    dt = pd.to_datetime(dt_series, utc=True)
    hour = dt.dt.hour.values
    dayofyear = dt.dt.dayofyear.values
    
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    day_sin = np.sin(2 * np.pi * dayofyear / 365.25)
    day_cos = np.cos(2 * np.pi * dayofyear / 365.25)
    
    return np.column_stack((hour_sin, hour_cos, day_sin, day_cos))

def get_slope_weights(window_size):
    """Tính toán trọng số tính Slope (tiền tính toán OLS)."""
    x_idx = np.arange(window_size)
    x_centered = x_idx - ((window_size - 1) / 2.0)
    return x_centered / np.sum(x_centered**2)

def extract_ultralite(df, feature_cols, target_col=None, time_col=None, window_size=24):
    """Thuật toán Ultra-Lite: Trích xuất 24 features tối ưu cho Edge Devices."""
    start_time = time.perf_counter()
    
    calendar_feats = extract_calendar_features(df[time_col])
    cal_feats_windowed = calendar_feats[window_size:]
    
    y_target = df[target_col].values[window_size:] if target_col and target_col in df.columns else None
    
    X_data = df[feature_cols].values
    all_extracted_features = []
    slope_weights = get_slope_weights(window_size)

    for col_idx in range(len(feature_cols)):
        col_data = X_data[:, col_idx]
        windows = sliding_window_view(col_data, window_size)[:-1]
        
        f_last = windows[:, -1]
        g_diff1 = windows[:, -1] - windows[:, -2]
        g_mad = np.mean(np.abs(np.diff(windows, axis=1)), axis=1)
        f_slope = np.dot(windows, slope_weights)
        
        var_features = np.column_stack((f_last, g_diff1, g_mad, f_slope))
        all_extracted_features.append(var_features)

    X_final = np.hstack(all_extracted_features + [cal_feats_windowed])
    extract_time = time.perf_counter() - start_time
    
    return X_final, y_target, extract_time

def generate_ultralite_names(original_features):
    """Đặt tên cho 24 features."""
    stat_temp_names = ['last', 'diff1', 'mad', 'slope']
    all_names = [f"{col}_{stat}" for col in original_features for stat in stat_temp_names]
    all_names.extend(["hour_sin", "hour_cos", "day_sin", "day_cos"])
    return all_names