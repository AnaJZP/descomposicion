from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict

def _to_1d(a) -> np.ndarray:
    """Convierte Series/ndarray a vector 1-D robusto."""
    x = np.asarray(a)
    if x.ndim > 1:
        x = np.squeeze(x)   # (n,1) -> (n,)
    return x

def train_test_split_series(y: pd.Series, test_size: int) -> tuple[pd.Series, pd.Series]:
    if test_size <= 0 or test_size >= len(y):
        raise ValueError("test_size debe ser > 0 y < len(y)")
    return y.iloc[:-test_size], y.iloc[-test_size:]

def rmse(y_true, y_pred) -> float:
    yt, yp = _to_1d(y_true), _to_1d(y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))

def mae(y_true, y_pred) -> float:
    yt, yp = _to_1d(y_true), _to_1d(y_pred)
    return float(np.mean(np.abs(yt - yp)))

def mape(y_true, y_pred) -> float:
    yt, yp = _to_1d(y_true), _to_1d(y_pred)
    mask = yt != 0
    if not np.any(mask):
        return np.nan
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)

def smape(y_true, y_pred) -> float:
    yt, yp = np.abs(_to_1d(y_true)), np.abs(_to_1d(y_pred))
    denom = yt + yp
    mask = denom != 0
    if not np.any(mask):
        return np.nan
    return float(np.mean(2.0 * np.abs(yt[mask] - yp[mask]) / denom[mask]) * 100.0)

def mase(y_train: pd.Series, y_true, y_pred, seasonality: int | None = None) -> float:
    yt, yp = _to_1d(y_true), _to_1d(y_pred)
    ytr = _to_1d(y_train)
    if seasonality is None or seasonality <= 1:
        insample_naive = np.abs(np.diff(ytr))
    else:
        insample_naive = np.abs(ytr[seasonality:] - ytr[:-seasonality])
    d = np.mean(insample_naive)
    if d == 0:
        return np.nan
    return float(np.mean(np.abs(yt - yp)) / d)

def evaluate(y_train: pd.Series, y_test: pd.Series, y_pred: pd.Series, seasonality: int | None) -> Dict[str, float]:
    return {
        "RMSE": rmse(y_test, y_pred),
        "MAE": mae(y_test, y_pred),
        "MAPE%": mape(y_test, y_pred),
        "sMAPE%": smape(y_test, y_pred),
        "MASE": mase(y_train, y_test, y_pred, seasonality=seasonality),
    }
