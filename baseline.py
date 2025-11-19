import pandas as pd, numpy as np
from statsmodels.tsa.arima.model import ARIMA

def persistence_baseline(df, feature='f1', horizon=24):
    # naive: last value repeated horizon times
    vals = df[feature].values
    preds = []
    for i in range(len(vals)-horizon):
        last = vals[i+ (0)]  # simple persistence
        preds.append([last]*horizon)
    return np.array(preds)

def arima_baseline(df, feature='f1', order=(2,1,2), horizon=24, train_size=0.7):
    vals = df[feature].values
    n = len(vals); tr = int(n*train_size); preds = []
    for i in range(tr, n-horizon):
        train_series = vals[:i]
        try:
            model = ARIMA(train_series, order=order).fit()
            fcast = model.forecast(steps=horizon)
        except Exception as e:
            fcast = np.array([train_series[-1]]*horizon)
        preds.append(fcast)
    return np.array(preds)
