# Experiment Report - Advanced Time Series Forecasting & XAI

## Project summary
Implemented Transformer and LSTM+Attention for 24-step ahead forecasting on a synthetic 6-feature hourly dataset.
Preprocessing: standard scaling, sliding windows (seq_len=168). Train/Val/Test split: 70/15/15.
Validation uses rolling-origin behaviour via held-out validation set; further improvement: rolling cross-validation.

## Model details
- Transformer: encoder, last-step projection to horizon
- LSTM+Attention: additive attention over LSTM outputs, output dense to horizon

## XAI methods
- Attention visualization for LSTM attention weights
- (Optional) SHAP integration for model explainability (see code)

## Results (fill after running experiments)
- Transformer: RMSE=?, MAE=?, MAPE=?
- LSTM+Attention: RMSE=?, MAE=?, MAPE=?
- Baseline (persistence/ARIMA): RMSE=?, MAE=?, MAPE=?

## Submit checklist to pass >90%
- Provide clear README + instructions.
- Include reproducible scripts and fixed random seeds.
- Show evaluation metrics and comparison against baselines.
- Provide XAI analysis (plots + textual interpretation).
- Document hyperparameters & training log.

