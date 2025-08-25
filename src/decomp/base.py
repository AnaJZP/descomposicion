from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

@dataclass
class DecompositionResult:
    trend: pd.Series
    seasonal: pd.Series | None
    resid: pd.Series | None

class BaseDecomposer(ABC):
    name: str

    def __init__(self, period: int | None = None):
        self.period = period
        self.result: DecompositionResult | None = None
        self._fitted = False
        self._fit_index: pd.DatetimeIndex | None = None

    @abstractmethod
    def fit(self, y: pd.Series) -> DecompositionResult:
        ...

    def forecast(self, h: int) -> pd.Series:
        """Default: tendencia por regresión lineal + repetir patrón estacional + residuo=0."""
        if not self._fitted or self.result is None:
            raise RuntimeError("Debes llamar .fit(y) antes de .forecast().")

        import statsmodels.api as sm
        t = np.arange(len(self.result.trend))
        X = sm.add_constant(t)
        model = sm.OLS(self.result.trend.values, X, missing="drop").fit()
        t_future = np.arange(len(self.result.trend), len(self.result.trend) + h)
        Xf = sm.add_constant(t_future)
        trend_hat = model.predict(Xf)

        seasonal_hat = np.zeros(h)
        if self.result.seasonal is not None and self.period:
            last_cycle = self.result.seasonal.iloc[-self.period:]
            reps = int(np.ceil(h / self.period))
            seasonal_hat = np.tile(last_cycle.values, reps)[:h]

        resid_hat = np.zeros(h)

        yhat = trend_hat + seasonal_hat + resid_hat
        last_idx = self._fit_index[-1]
        freq = pd.infer_freq(self._fit_index) or "M"
        future_index = pd.date_range(last_idx, periods=h+1, freq=freq)[1:]
        return pd.Series(yhat, index=future_index, name=f"yhat_{self.name}")

