import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, mean_squared_error, mean_absolute_error)

TICKERS = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "^NSEI"]
STOCKS = [t for t in TICKERS if t != "^NSEI"]
START, END = "2015-01-01", "2026-01-01"
TRAIN_END, VAL_END = "2022-12-31", "2023-12-31"
WINDOW = 60
DATA_PATH = "data/raw_prices.csv"

FEATURES = ["ret_1", "ret_5", "ret_21", "ma_ratio_10", "ma_ratio_50", "vol_21",
            "hl_range", "rsi_14", "macd_hist", "vol_z", "mkt_ret_1"]


def fetch_prices(tickers, start, end=None):
    import yfinance as yf
    frames, failed = [], []
    for t in tickers:
        d = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if d.empty:
            failed.append(t)
            continue
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close", "Volume"]].reset_index()
        d["Date"] = pd.to_datetime(d["Date"]).dt.tz_localize(None)
        d["Ticker"] = t
        frames.append(d)
    if failed:
        print("no data returned for:", failed)
    return pd.concat(frames, ignore_index=True)[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]]


def load_prices(path=DATA_PATH, refresh=False):
    if refresh or not os.path.exists(path):
        df = fetch_prices(TICKERS, START, END)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path, parse_dates=["Date"])
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def make_features(g):
    g = g.sort_values("Date").copy()
    c = g["Close"]
    lc = np.log(c)
    g["ret_1"] = lc.diff()
    g["ret_5"] = lc.diff(5)
    g["ret_21"] = lc.diff(21)
    g["ma_ratio_10"] = c / c.rolling(10).mean() - 1
    g["ma_ratio_50"] = c / c.rolling(50).mean() - 1
    g["vol_21"] = g["ret_1"].rolling(21).std()
    g["hl_range"] = (g["High"] - g["Low"]) / c
    g["rsi_14"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    g["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    v = g["Volume"]
    g["vol_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    g["target_ret"] = g["ret_1"].shift(-1)
    g["target_dir"] = (g["target_ret"] > 0).astype(int)
    return g


def market_returns(df):
    m = df[df["Ticker"] == "^NSEI"].set_index("Date")["Close"]
    return np.log(m).diff().rename("mkt_ret_1")


def build_features(df):
    feat = pd.concat([make_features(g) for _, g in df[df["Ticker"].isin(STOCKS)].groupby("Ticker")])
    feat = feat.merge(market_returns(df), left_on="Date", right_index=True, how="left")
    feat = feat.dropna(subset=FEATURES + ["target_ret"]).reset_index(drop=True)
    feat["split"] = np.where(feat["Date"] <= TRAIN_END, "train",
                     np.where(feat["Date"] <= VAL_END, "val", "test"))
    return feat


def fit_scalers(feat):
    scalers, parts = {}, []
    for t, g in feat.groupby("Ticker"):
        g = g.copy()
        sc = MinMaxScaler(feature_range=(-1, 1))
        sc.fit(g.loc[g["split"] == "train", FEATURES])
        g[FEATURES] = sc.transform(g[FEATURES])
        scalers[t] = sc
        parts.append(g)
    scaled = pd.concat(parts).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return scaled, scalers


def make_windows(scaled, split, window=WINDOW):
    X, y_dir, y_ret, meta = [], [], [], []
    for t, g in scaled[scaled["split"] == split].groupby("Ticker"):
        vals = g[FEATURES].to_numpy(dtype=np.float32)
        d = g["target_dir"].to_numpy()
        r = g["target_ret"].to_numpy(dtype=np.float32)
        dates = g["Date"].to_numpy()
        for i in range(window, len(g) + 1):
            X.append(vals[i - window:i])
            y_dir.append(d[i - 1])
            y_ret.append(r[i - 1])
            meta.append((t, dates[i - 1]))
    meta = pd.DataFrame(meta, columns=["Ticker", "Date"])
    return np.array(X), np.array(y_dir), np.array(y_ret), meta


def load_dataset(refresh=False):
    df = load_prices(refresh=refresh)
    feat = build_features(df)
    scaled, scalers = fit_scalers(feat)
    data = {}
    for split in ["train", "val", "test"]:
        X, yd, yr, meta = make_windows(scaled, split)
        data[split] = {"X": X, "y_dir": yd, "y_ret": yr, "meta": meta}
    return data, scalers, feat


def evaluate(y_true, y_pred=None, y_prob=None, r_true=None, r_pred=None, name="model"):
    out = {"model": name}
    if y_prob is not None and y_pred is None:
        y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
    if y_pred is not None:
        out["accuracy"] = accuracy_score(y_true, y_pred)
        out["balanced_acc"] = balanced_accuracy_score(y_true, y_pred)
        out["f1_up"] = f1_score(y_true, y_pred, zero_division=0)
        out["share_pred_up"] = float(np.mean(y_pred))
    if y_prob is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    if r_true is not None and r_pred is not None:
        out["rmse"] = float(np.sqrt(mean_squared_error(r_true, r_pred)))
        out["mae"] = mean_absolute_error(r_true, r_pred)
    return out


def latest_window(ticker, scalers, window=WINDOW, lookback_days=365):
    start = (pd.Timestamp.today() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    recent = fetch_prices([ticker, "^NSEI"], start)
    g = make_features(recent[recent["Ticker"] == ticker])
    g = g.merge(market_returns(recent), left_on="Date", right_index=True, how="left")
    g = g.dropna(subset=FEATURES)
    X = scalers[ticker].transform(g[FEATURES].tail(window))
    return g["Date"].iloc[-1], X[np.newaxis].astype(np.float32)


def today_returns(feat, meta):
    return meta.merge(feat[["Ticker", "Date", "ret_1"]], on=["Ticker", "Date"], how="left")["ret_1"].to_numpy()
