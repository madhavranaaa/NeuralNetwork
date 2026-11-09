# Stock Movement Prediction with LSTMs

Neural Networks and Deep Learning course project.

We predict next-day price direction for five NIFTY 50 stocks (Reliance, HDFC Bank, ICICI Bank, Infosys, TCS) from 60-day windows of daily price, volume and market features. Data comes from the Yahoo Finance API through `yfinance`, January 2015 to December 2025. We compare an LSTM, a GRU and a small Transformer against logistic regression and no-skill baselines.

## Team

| Name | Roll number | Part |
|---|---|---|
| Madhav Rana | BTech/43 | Part 1: pipeline, baselines, live prediction |
| Nikhil Rai | BTech/49 | Part 2: LSTM and GRU |
| Aditya Kumar | BTech/07 | Part 3: Transformer |
| Nikhil Rana | BTech/50 | Part 4: test evaluation and backtest |
| Chitra Sharma | BTech/28 | Part 4: report and presentation |

## Repository structure

| File | Part | What it does |
|---|---|---|
| `stock_lstm_eda.ipynb` | EDA | Data pull, data quality, EDA, preprocessing |
| `utils.py` | 1 | Shared data pipeline, features, split, scaling, windows, `evaluate()` |
| `01_baselines_and_live_prediction.ipynb` | 1 | No-skill baselines, logistic regression, live next-day prediction |
| `02_lstm_gru.ipynb` | 2 | LSTM and GRU (direction), LSTM regression (return) |
| `03_transformer.ipynb` | 3 | Transformer encoder, attention visualisation |
| `04_test_evaluation_backtest.ipynb` | 4 | One-time test evaluation, significance test, ROC, backtest |
| `report/final_report.md` | 4 | Final report |
| `data/raw_prices.csv` | | Saved Yahoo Finance pull |
| `models/`, `results/`, `figures/` | | Created when the notebooks run |

## How to run

```
pip install -r requirements.txt
```

Run the notebooks in this order from the repository folder:

1. `stock_lstm_eda.ipynb` (creates `data/raw_prices.csv`)
2. `01_baselines_and_live_prediction.ipynb`
3. `02_lstm_gru.ipynb` and `03_transformer.ipynb` (any order)
4. `04_test_evaluation_backtest.ipynb`

## Ground rules

- Every notebook gets its data from `utils.load_dataset()`, so features, split and scaling are identical for every model.
- Split by date: train 2015–2022, validation 2023, test 2024–2025. No shuffling across time.
- Scalers are fitted on training data only.
- Hyperparameters are chosen on validation only. The test set is used once, in notebook 04.
- All models are scored with `utils.evaluate()`.
