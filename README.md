# Weather Edge AI: Lightweight Time-Series Feature Engineering for Edge Weather Classification

A machine learning project focused on **designing a lightweight feature extraction pipeline for edge-oriented weather classification**.  
The project introduces **LiteStatTemp / Ultra-Lite**, a compact handcrafted time-series representation benchmarked against a **tsfresh + RandomForest** baseline on hourly weather data.

## Overview

Deploying machine learning on edge devices requires more than strong predictive performance. Models and feature pipelines also need to be:
- computationally lightweight,
- memory-efficient,
- fast at inference time,
- realistic to port to constrained environments such as IoT gateways or low-power embedded systems.

This project explores that trade-off by replacing expensive automatic feature extraction with a **compact temporal-statistical feature design** that preserves useful forecasting signals while reducing computational overhead.

## Problem Statement

Given multivariate hourly weather observations, the objective is to classify the target weather label (**`Precip Type`**) using a supervised sliding-window formulation.

The pipeline is built around:
- **5 weather variables**
  - Temperature (C)
  - Humidity
  - Wind Speed (km/h)
  - Visibility (km)
  - Pressure (millibars)
- **24-hour sliding windows**
- **RandomForest** as the main classifier
- a direct comparison between:
  - **LiteStatTemp / Ultra-Lite** (handcrafted lightweight features)
  - **tsfresh baseline** (automatic time-series feature extraction)

## Key Contributions

- Designed a **24-feature edge-oriented extractor** for multivariate weather time series.
- Built a complete **training / inference / evaluation** workflow for both a lightweight custom pipeline and a tsfresh baseline.
- Added **feature diagnostics** through:
  - **VIF analysis** for multicollinearity inspection
  - **SHAP analysis** for post-hoc model interpretability
- Refactored the project into a cleaner repository structure with separate folders for:
  - source code
  - models
  - reports
  - data
- Framed the project around **edge deployment constraints**, where latency and memory footprint matter in addition to classification performance.

## Method

### 1. Sliding-window formulation
The time series is converted into a supervised learning problem using a **24-step sliding window**. Each sample summarizes the most recent 24 hourly observations before predicting the next weather label.

### 2. LiteStatTemp / Ultra-Lite feature extraction
For each input variable, the extractor computes compact temporal-statistical descriptors such as:
- **last value**
- **first-order difference**
- **mean absolute difference**
- **slope / trend**

Calendar-aware cyclic features are also added:
- `hour_sin`
- `hour_cos`
- `day_sin`
- `day_cos`

With 5 core variables and 4 descriptors per variable, plus 4 calendar features, the final representation contains **24 features**.

### 3. Baseline comparison
To validate the lightweight design, the project benchmarks Ultra-Lite against a **tsfresh** baseline using the same downstream classifier family.

### 4. Model training
Both pipelines use **RandomForest** for classification, with configuration driven by `config.yaml`.

## Results

### Training / Validation Pipeline Results
These metrics are produced directly by the training scripts during feature extraction and validation.

| Pipeline | Features | Feature Extraction Time | Validation Accuracy | Model Size |
|---|---:|---:|---:|---:|
| **Ultra-Lite** | 24 | **0.4447 s** | **98.61%** | **913.53 KB** |
| **tsfresh Baseline** | 50 | **37.2257 s** | **94.70%** | **954.46 KB** |

### Final Held-Out Test Results
These metrics are produced by `src/evaluate.py` on the exported prediction files using the separate test set (`data/Test.csv`).

| Pipeline | Test Samples | Test Accuracy |
|---|---:|---:|
| **Ultra-Lite** | 6056 | **99.12%** |
| **tsfresh Baseline** | 6056 | **97.03%** |

### Interpretation
The results show that the handcrafted **Ultra-Lite** representation is substantially more efficient than the tsfresh baseline while also achieving stronger predictive performance.

- **~83.7× faster feature extraction** than the baseline  
  (`37.2257 / 0.4447 ≈ 83.7`)
- **Higher validation accuracy** (**98.61% vs 94.70%**)
- **Higher final test accuracy** (**99.12% vs 97.03%**)
- **Slightly smaller serialized model size** (**913.53 KB vs 954.46 KB**)

This makes the lightweight pipeline more suitable for edge-oriented deployment scenarios where extraction cost, responsiveness, and memory footprint matter.

## Feature Diagnostics

### Multicollinearity Check (VIF)
The handcrafted feature set remains well-behaved overall:
- most features have **low VIF**, indicating good independence,
- only a small number fall into a moderate-correlation range,
- the highest observed VIF is:
  - `Temperature (C)_last`: **8.11**
  - `day_cos`: **5.66**

This suggests the handcrafted feature space is compact while still avoiding severe multicollinearity.

### SHAP-Based Interpretability
The most influential features in the trained Ultra-Lite model include:
1. `Temperature (C)_last`
2. `day_cos`
3. `Pressure (millibars)_last`
4. `Visibility (km)_last`
5. `Temperature (C)_mad`

These results indicate that the model relies strongly on recent temperature level, seasonal/calendar structure, pressure, and visibility patterns.

## Repository Structure

```text
weather_edge_ai/
├── data/
│   ├── weatherHistory.csv
│   └── Test.csv
├── models/
├── reports/
├── src/
│   ├── __init__.py
│   ├── analyze_shap.py
│   ├── analyze_vif.py
│   ├── evaluate.py
│   ├── features.py
│   ├── predict_baseline.py
│   ├── predict_lite.py
│   ├── train_baseline.py
│   └── train_lite.py
├── config.yaml
├── requirements.txt
└── README.md
```

## Core Components

### `src/features.py`
Shared feature engineering utilities:
- calendar encoding
- slope weights
- Ultra-Lite extraction
- feature-name generation

### `src/train_lite.py`
Trains the lightweight **Ultra-Lite + RandomForest** pipeline and exports:
- `models/rf_ultralite.pkl`
- `models/label_encoder.pkl`

### `src/train_baseline.py`
Trains the **tsfresh baseline** and exports:
- `models/rf_baseline_tsfresh.pkl`
- `models/label_encoder_baseline.pkl`

### `src/predict_lite.py`
Runs inference with the Ultra-Lite model and exports:
- `data/predicted_results.csv`

### `src/predict_baseline.py`
Runs inference with the tsfresh baseline and exports:
- `data/predicted_baseline.csv`

### `src/evaluate.py`
Evaluates prediction files by merging predicted labels with the ground-truth test set and printing classification metrics.

### `src/analyze_vif.py`
Computes **Variance Inflation Factor (VIF)** scores to inspect multicollinearity in the handcrafted feature space.

### `src/analyze_shap.py`
Generates SHAP-based feature importance reports and saves them to:
- `reports/shap_importance_report.csv`

## Tech Stack

- **Python**
- **pandas / NumPy**
- **scikit-learn**
- **tsfresh**
- **SHAP**
- **statsmodels**
- **PyYAML**

## Dataset

The project uses hourly historical weather observations and a separate test file:
- `data/weatherHistory.csv`
- `data/Test.csv`

The current configuration defines:
- target column: **`Precip Type`**
- time column: **`Formatted Date`**
- training split ratio: **0.8**
- window size: **24**

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

Run all commands from the project root.

### 1. Train the lightweight model
```bash
python src/train_lite.py
```

### 2. Train the baseline model
```bash
python src/train_baseline.py
```

### 3. Run Ultra-Lite inference
```bash
python src/predict_lite.py
```

### 4. Run baseline inference
```bash
python src/predict_baseline.py
```

### 5. Evaluate predictions
```bash
python src/evaluate.py
```

### 6. Analyze feature space
```bash
python src/analyze_vif.py
python src/analyze_shap.py
```

## Why This Project Matters

This project is a practical example of **applied machine learning under systems constraints**.  
Instead of optimizing only for accuracy, it emphasizes a more realistic engineering objective:

> **build a feature pipeline that is accurate, interpretable, and lightweight enough to be deployable on edge hardware.**

That makes it relevant to roles and domains involving:
- machine learning engineering
- edge AI / TinyML
- time-series modeling
- feature engineering
- resource-constrained deployment
- applied forecasting systems

## What This Project Demonstrates

Through this project, I demonstrate the ability to:
- formulate a time-series classification problem with sliding windows,
- design custom temporal-statistical features from first principles,
- benchmark handcrafted representations against automated feature libraries,
- analyze feature redundancy and interpretability using VIF and SHAP,
- refactor research code into a cleaner project structure,
- think about ML systems from both a **modeling** and **deployment** perspective.

## Limitations

- The current benchmarking is performed in a Python environment rather than on physical microcontroller hardware.
- Results are specific to this weather classification setting and may require re-validation for other time-series domains.
- The repository currently focuses on classical ML pipelines rather than on-device C/C++ deployment.

## Future Work

- Port the feature extractor to **C/C++** for embedded deployment.
- Benchmark the pipeline on real edge hardware such as **ESP32**, **Raspberry Pi Pico**, or ARM Cortex-M platforms.
- Extend the approach to other sensor-based time-series tasks such as industrial telemetry or physiological signals.
- Package the pipeline as a reusable module for lightweight forecasting experiments.

## Author

Wuann.
