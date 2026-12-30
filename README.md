# Turbofan Engine Remaining Useful Life (RUL) Predictor

Predictive maintenance for jet engines using stacked LSTM networks trained on the NASA C-MAPSS FD001 dataset. Given an engine's recent sensor readings, the model estimates how many operating cycles remain before failure.

**Live demo:** https://6rpstanhyfutekomsaeu2n.streamlit.app/

## Features

- Choose between two trained models (7-cycle or 30-cycle window)
- Upload engine sensor data as a CSV
- View mean, minimum and maximum predicted RUL, with charts
- Flag engines below an adjustable RUL threshold
- Download predictions as a CSV

## Dataset

[NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps), subset FD001. The training set has 100 engines run to failure (20,631 rows). Each row holds an engine number, cycle number, 3 operational settings and 21 sensor readings.

## Method

1. **Feature selection:** drop 7 constant columns (`Operational_settings_3` and sensors 1, 5, 10, 16, 18, 19), leaving 17 features.
2. **Scaling:** `MinMaxScaler`, fitted on the training data only.
3. **Target:** RUL = last cycle − current cycle, capped at 130 for training.
4. **Windowing:** sliding windows of 7 or 30 cycles.
5. **Model:** LSTM(128) → LSTM(64) → Dense(64, ReLU) → Dense(1).
6. **Training:** Adam, MSE loss, batch size 128, up to 150 epochs, early stopping and learning-rate reduction.

## Results

Evaluated on the last window of each FD001 test engine.

| Metric | Window 7 | Window 30 |
|---|---|---|
| MAE (cycles) | 13.40 | 10.69 |
| RMSE (cycles) | 18.40 | 14.64 |
| MSE | 338.47 | 214.42 |
| MAPE (%) | 23.46 | 15.26 |

The test set was also used as validation data for early stopping, so these scores are likely optimistic.

| Window 7 | Window 30 |
|---|---|
| ![Loss curve, window 7](assets/Window_7.png) | ![Loss curve, window 30](assets/Window_30.png) |

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/harshit111singh/RNN-Predictive_maintenance-.git
cd RNN-Predictive_maintenance-
pip install -r requirements.txt
streamlit run app.py
```

## Input format

The CSV needs `unit_number`, `Operation_cycle` and the 17 feature columns, unscaled and in their original order. To create a sample file from the test data:

```python
import pandas as pd

cols = (["unit_number", "Operation_cycle"]
        + [f"Operational_settings_{i}" for i in range(1, 4)]
        + [f"Sensor_measurement_{i}" for i in range(1, 22)])
df = pd.read_csv("dataset/test_FD001.txt", sep=r"\s+", header=None, names=cols)
drop = ["Operational_settings_3"] + [f"Sensor_measurement_{i}" for i in (1, 5, 10, 16, 18, 19)]
df[df.unit_number == 1].drop(columns=drop).to_csv("sample.csv", index=False)
```

The app makes one prediction per engine, from its most recent cycles.

## Known limitations

- Upload one engine at a time. With several engines, predictions can be labelled with the wrong unit number.
- Trained on FD001 only (one operating condition, one fault mode).
- For research and learning, not for real maintenance decisions.

## Project structure

```
├── app.py              # Streamlit app
├── Notebooks/          # Data preparation, training, evaluation
├── utils/              # Sequence building and prediction helpers
├── model/              # Trained models (model_w7.h5, model_w30.h5)
├── scaler/             # Fitted scaler
├── dataset/            # FD001 train, test and RUL files
├── assets/             # Plots used in the app
└── requirements.txt
```

## Author

[Harshit Singh](https://www.linkedin.com/in/harshit-singh-85313b226/)
