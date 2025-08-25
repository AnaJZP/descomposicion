
# =========================
# src/decomp/holtwinters.py (Suavizamiento Exponencial)
# =========================
from __future__ import annotations
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from .base import BaseDecomposer, DecompositionResult

class HoltWintersDecomposer(BaseDecomposer):
    name = "holtwinters"

    def __init__(self, trend: str | None = "add", damped_trend: bool = True,
                 seasonal: str | None = "add", seasonal_periods: int | None = 12):
        super().__init__(period=seasonal_periods)
        self.trend = trend
        self.damped_trend = damped_trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self._model = None
        self._res = None

    def fit(self, y: pd.Series) -> DecompositionResult:
        self._fit_index = y.index
        self._model = ExponentialSmoothing(
            y,
            trend=self.trend,
            damped_trend=self.damped_trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
            initialization_method="estimated",
        )
        self._res = self._model.fit(optimized=True)
        # Componentes aproximados
        trend = pd.Series(self._res.level, index=y.index, name="trend")
        seasonal = pd.Series(self._res.season, index=y.index, name="seasonal") if self.seasonal else None
        resid = (y - self._res.fittedvalues) if hasattr(self._res, "fittedvalues") else None
        res = DecompositionResult(trend=trend, seasonal=seasonal, resid=resid)
        self.result = res
        self._fitted = True
        return res

    def forecast(self, h: int) -> pd.Series:
        if not self._res:
            raise RuntimeError("Debes llamar .fit(y) antes de .forecast().")
        yhat = self._res.forecast(h)
        yhat.name = f"yhat_{self.name}"
        return yhat
