# src/decomp/prophet_decomp.py
from __future__ import annotations

import numpy as np
import pandas as pd
from .base import BaseDecomposer, DecompositionResult


class ProphetDecomposer(BaseDecomposer):
    name = "prophet"

    def __init__(
        self,
        yearly_seasonality: bool = True,
        add_monthly_seasonality: bool = True,
        changepoint_prior_scale: float = 0.05,
        seasonality_mode: str = "additive",
    ):
        super().__init__(period=12)
        self.yearly_seasonality = yearly_seasonality
        self.add_monthly_seasonality = add_monthly_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_mode = seasonality_mode
        self._m = None
        self._fit_index: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exog: pd.Series | None = None) -> DecompositionResult:
        try:
            from prophet import Prophet
        except Exception as e:
            raise ImportError("No se pudo importar 'prophet'. Instala prophet y cmdstanpy.") from e

        # Asegura 1-D y tipo float
        y = pd.Series(np.asarray(y).ravel(), index=y.index).astype(float)
        ds = pd.to_datetime(y.index.values)

        # Construye DataFrame base
        df = pd.DataFrame({"ds": ds, "y": y.to_numpy()})

        # Regresor exógeno (SIN rellenar; se recorta con dropna)
        if exog is not None:
            ex = exog.reindex(y.index)                 # puede tener NaN (p.ej., primeros 12 meses YoY)
            df["inflacion"] = np.asarray(ex, float).ravel()

        # Recorta filas con NaN
        df = df.dropna().reset_index(drop=True)

        # Modelo Prophet
        m = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_mode=self.seasonality_mode,
        )
        if self.add_monthly_seasonality:
            m.add_seasonality(name="monthly", period=12, fourier_order=6)
        if "inflacion" in df.columns:
            m.add_regressor("inflacion")

        self._m = m.fit(df)
        fit_idx = pd.DatetimeIndex(df["ds"])
        self._fit_index = fit_idx

        # Componentes in-sample
        comp = self._m.predict(df)
        trend = pd.Series(comp["trend"].to_numpy(), index=fit_idx, name="trend")

        # === FIX: detectar columnas estacionales correctamente ===
        # Prophet nombra estacionalidades como 'yearly', 'weekly', 'daily' y las custom (p.ej. 'monthly')
        seasonalities = getattr(self._m, "seasonalities", {})  # dict con claves de estacionalidad
        candidate_names = set(["yearly", "weekly", "daily"]) | set(seasonalities.keys())
        season_cols = [c for c in comp.columns if c in candidate_names]

        if season_cols:
            seasonal_vals = comp[season_cols].sum(axis=1).to_numpy()
        else:
            seasonal_vals = np.zeros(len(comp), dtype=float)

        seasonal = pd.Series(seasonal_vals, index=fit_idx, name="seasonal")

        y_fit = pd.Series(y.reindex(fit_idx).to_numpy(), index=fit_idx)
        resid = pd.Series(y_fit.to_numpy() - comp["yhat"].to_numpy(), index=fit_idx, name="resid")

        res = DecompositionResult(trend=trend, seasonal=seasonal, resid=resid)
        self.result = res
        self._fitted = True
        return res

    def forecast(self, h: int, exog_future: pd.Series | None = None) -> pd.Series:
        if self._m is None or self._fit_index is None:
            raise RuntimeError("Debes llamar .fit(y) antes de .forecast().")

        freq = pd.infer_freq(self._fit_index) or "ME"
        future_index = pd.date_range(self._fit_index[-1], periods=h + 1, freq=freq)[1:]
        future = pd.DataFrame({"ds": pd.to_datetime(future_index.values)})

        if exog_future is not None:
            exf = exog_future.reindex(future_index)
            if exf.isna().any():
                valid_mask = exf.notna()
                future = future.loc[valid_mask].reset_index(drop=True)
                future_index = pd.DatetimeIndex(future["ds"])
                exf = exf.loc[valid_mask]
            future["inflacion"] = np.asarray(exf, float).ravel()

        fcst = self._m.predict(future)
        return pd.Series(fcst["yhat"].to_numpy(), index=future_index, name=f"yhat_{self.name}")
