import numpy as np, argparse, json
from sklearn.metrics import mean_squared_error, mean_absolute_error

def rmse(a,b): import math; return math.sqrt(mean_squared_error(a,b))
def mape(a,b): import numpy as np; return np.mean(np.abs((a-b)/ (np.clip(np.abs(a),1e-6,None))))*100

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preds', type=str, default='preds/test_preds.npy')
    parser.add_argument('--targets', type=str, default='preds/test_targets.npy')
    args = parser.parse_args()
    preds = np.load(args.preds)
    targets = np.load(args.targets)
    # reshape flatten (samples*horizon)
    preds_flat = preds.reshape(-1)
    targ_flat = targets.reshape(-1)
    metrics = {
        'RMSE': float(rmse(targ_flat, preds_flat)),
        'MAE': float(mean_absolute_error(targ_flat, preds_flat)),
        'MAPE': float(mape(targ_flat, preds_flat))
    }
    print('Evaluation metrics:', metrics)
    with open('preds/metrics.json','w') as f:
        json.dump(metrics, f, indent=2)

if __name__ == '__main__':
    main()
