
# =========================
# src/decomp/hpfilter.py
# =========================
from __future__ import annotations
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter
from .base import BaseDecomposer, DecompositionResult

class HPFilterDecomposer(BaseDecomposer):
    name = "hpfilter"

    def __init__(self, lamb: float | None = None):
        super().__init__(period=None)
        self.lamb = lamb

    @staticmethod
    def _default_lambda(freq_str: str | None) -> float:
        if freq_str is None:
            return 129600.0
        f = freq_str.upper()
        if f.startswith('A'):  # anual
            return 6.25
        if f.startswith('Q'):  # trimestral
            return 1600.0
        return 129600.0        # mensual por defecto

    def fit(self, y: pd.Series) -> DecompositionResult:
        self._fit_index = y.index
        freq = pd.infer_freq(y.index)
        lamb = self.lamb if self.lamb is not None else self._default_lambda(freq)
        cycle, trend = hpfilter(y, lamb=lamb)
        res = DecompositionResult(trend=trend, seasonal=None, resid=cycle)
        self.result = res
        self._fitted = True
        return res
