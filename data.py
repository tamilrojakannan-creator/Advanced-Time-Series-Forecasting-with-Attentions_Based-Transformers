import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

def make_supervised(df, feature_cols, target_cols, seq_len=168, horizon=24):
    # df: dataframe with timestamp, features, target_t+1..target_t+horizon (targets aligned)
    X_all = df[feature_cols].values
    Y_all = df[target_cols].values  # shape (N, horizon)
    N = len(df)
    Xs, Ys = [], []
    for i in range(0, N - seq_len + 1):
        x = X_all[i:i+seq_len]
        y = Y_all[i+seq_len-1]  # predict from last window the next horizon targets
        Xs.append(x); Ys.append(y)
    Xs = np.stack(Xs)  # (samples, seq_len, n_features)
    Ys = np.stack(Ys)  # (samples, horizon)
    return Xs, Ys

class DataScaler:
    def __init__(self):
        self.scaler = None
    def fit(self, X):
        # X: (samples, seq_len, features) -> fit on flattened features across samples & time
        s = X.reshape(-1, X.shape[-1])
        self.mean_ = s.mean(axis=0); self.std_ = s.std(axis=0) + 1e-6
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def inverse_transform_target(self, y, target_index=0):
        # y: (samples, horizon) - only for example when predicting target = f1
        # assume target corresponds to feature index 0 scaling
        return y * self.std_[0] + self.mean_[0]
