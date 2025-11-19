import argparse, os, math, time, numpy as np
import torch, torch.nn as nn
from torch.optim import Adam
from src.data import make_supervised, DataScaler
from src.models import TransformerForecaster, LSTMWithAttention
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

def rmse(a,b): return math.sqrt(mean_squared_error(a,b))
def mape(a,b): return np.mean(np.abs((a-b)/ (np.clip(np.abs(a), 1e-6, None))))*100

def train_epoch(model, loader, opt, loss_fn, device):
    model.train(); total=0; acc_loss=0.0
    for x,y in loader:
        x = x.to(device).float(); y = y.to(device).float()
        opt.zero_grad()
        out = model(x)
        if isinstance(out, tuple): pred = out[0]
        else: pred = out
        loss = loss_fn(pred, y)
        loss.backward(); opt.step()
        acc_loss += loss.item() * x.size(0); total += x.size(0)
    return acc_loss/total

def evaluate(model, loader, device):
    model.eval(); ys=[]; preds=[]
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device).float()
            out = model(x)
            if isinstance(out, tuple): pred = out[0]
            else: pred = out
            ys.append(y.numpy()); preds.append(pred.cpu().numpy())
    ys = np.concatenate(ys); preds = np.concatenate(preds)
    return ys, preds

def make_loaders(X_train, Y_train, X_val, Y_val, batch_size=64):
    import torch.utils.data as data
    class DS(data.Dataset):
        def __init__(self,X,Y): self.X=X; self.Y=Y
        def __len__(self): return len(self.X)
        def __getitem__(self,idx): return self.X[idx], self.Y[idx]
    return data.DataLoader(DS(X_train,Y_train), batch_size=batch_size, shuffle=True), data.DataLoader(DS(X_val,Y_val), batch_size=batch_size, shuffle=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--seq_len', type=int, default=168)
    parser.add_argument('--horizon', type=int, default=24)
    parser.add_argument('--model', choices=['transformer','lstm'], default='transformer')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    import pandas as pd
    df = pd.read_csv(args.data, parse_dates=['timestamp'])
    feature_cols = [c for c in df.columns if c.startswith('f')]
    target_cols = [c for c in df.columns if c.startswith('target_t+')]
    Xs, Ys = make_supervised(df, feature_cols, target_cols, seq_len=args.seq_len, horizon=args.horizon)
    # train/val/test split: 70/15/15
    n = len(Xs); tr = int(n*0.7); va = int(n*0.85)
    X_train, Y_train = Xs[:tr], Ys[:tr]
    X_val, Y_val = Xs[tr:va], Ys[tr:va]
    X_test, Y_test = Xs[va:], Ys[va:]
    scaler = DataScaler(); scaler.fit(X_train); X_train = scaler.transform(X_train); X_val = scaler.transform(X_val); X_test = scaler.transform(X_test)

    device = torch.device(args.device)
    if args.model == 'transformer':
        model = TransformerForecaster(n_features=X_train.shape[2], d_model=64, horizon=args.horizon).to(device)
    else:
        model = LSTMWithAttention(n_features=X_train.shape[2], hidden_dim=64, horizon=args.horizon).to(device)

    opt = Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    train_loader, val_loader = make_loaders(X_train, Y_train, X_val, Y_val, batch_size=args.batch_size)

    best_val = float('inf')
    for epoch in range(1, args.epochs+1):
        train_loss = train_epoch(model, train_loader, opt, loss_fn, device)
        ys_val, preds_val = evaluate(model, val_loader, device)
        val_rmse = rmse(ys_val.reshape(-1), preds_val.reshape(-1))
        print(f"Epoch {epoch}: train_loss={train_loss:.6f} val_rmse={val_rmse:.6f}")
        if val_rmse < best_val:
            best_val = val_rmse
            torch.save({'model_state_dict': model.state_dict(), 'scaler_mean': list(scaler.mean_), 'scaler_std': list(scaler.std_)}, os.path.join(args.checkpoint_dir, 'best_model.pt'))

    # final eval on test and save preds
    import numpy as np
    test_loader = make_loaders(X_test, Y_test, X_test, Y_test, batch_size=args.batch_size)[1]
    ys_test, preds_test = evaluate(model, test_loader, device)
    os.makedirs('preds', exist_ok=True)
    np.save('preds/test_targets.npy', ys_test)
    np.save('preds/test_preds.npy', preds_test)
    print('Saved test predictions to preds/ (test_preds.npy, test_targets.npy)')

if __name__ == '__main__':
    main()
