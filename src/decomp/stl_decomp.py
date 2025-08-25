# =========================
# src/decomp/stl_decomp.py (LOESS)
# =========================
from __future__ import annotations
import pandas as pd
from statsmodels.tsa.seasonal import STL
from .base import BaseDecomposer, DecompositionResult

class STLDecomposer(BaseDecomposer):
    name = "stl"

    def __init__(self, period: int, robust: bool = True):
        super().__init__(period)
        self.robust = robust

    def fit(self, y: pd.Series) -> DecompositionResult:
        self._fit_index = y.index
        stl = STL(y, period=self.period, robust=self.robust)
        r = stl.fit()
        res = DecompositionResult(trend=r.trend, seasonal=r.seasonal, resid=r.resid)
        self.result = res
        self._fitted = True
        return res
