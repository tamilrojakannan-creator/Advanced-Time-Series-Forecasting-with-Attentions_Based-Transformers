# Advanced Time Series Forecasting with Deep Learning & Explainable AI (XAI)
This project implements multi-step forecasting (horizon=24) using Transformer and LSTM+Attention models.
It includes production-quality data pipeline, rolling-origin cross-validation, baseline ARIMA, basic hyperparameter search,
and explainability using attention visualization and SHAP.

Files:
- data/multivariate_hourly_6feat_2000steps.csv : dataset (timestamp, f1..f6, target_t+1..t+24)
- src/data.py : data loader and windowing utilities
- src/models.py : TransformerForecaster & LSTMWithAttention
- src/train.py : training + rolling-origin CV + model saving
- src/baseline.py : ARIMA baseline (statsmodels) and naive persistence baseline
- src/evaluate.py : compute RMSE/MAE/MAPE and save results
- src/xai.py : attention visualization and SHAP wrapper (optional)
- requirements.txt : python packages
- report/experiment_report.md : template for submission/report

Quickstart example:
```bash
pip install -r requirements.txt
python src/train.py --data data/multivariate_hourly_6feat_2000steps.csv --model transformer --seq_len 168 --horizon 24 --epochs 10
python src/evaluate.py --preds preds/test_preds.npy --targets preds/test_targets.npy
python src/xai.py --checkpoint checkpoints/best_model.pt --example_index 10
```
