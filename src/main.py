# src/main.py
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

from src.config import load_config
from src.data_loader import (
    load_asset_monthly_logclose,
    descarga_bmx_series,
    inpc_yoy_from_banxico,
)
from src.metrics import train_test_split_series, evaluate
from src.decomp import (
    STLDecomposer,
    HPFilterDecomposer,
    HoltWintersDecomposer,
    ProphetDecomposer,
)

# Plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _build_models(model_cfg: dict, period: int) -> list:
    hw_cfg = (model_cfg.get("holtwinters", {}) or {})
    p_cfg = (model_cfg.get("prophet", {}) or {})
    return [
        STLDecomposer(period=period, robust=True),
        HPFilterDecomposer(lamb=None),
        HoltWintersDecomposer(
            trend=hw_cfg.get("trend", "add"),
            damped_trend=bool(hw_cfg.get("damped_trend", True)),
            seasonal=hw_cfg.get("seasonal", "add"),
            seasonal_periods=int(hw_cfg.get("seasonal_periods", period)),
        ),
        ProphetDecomposer(
            yearly_seasonality=bool(p_cfg.get("yearly_seasonality", True)),
            add_monthly_seasonality=bool(p_cfg.get("add_monthly_seasonality", True)),
            changepoint_prior_scale=float(p_cfg.get("changepoint_prior_scale", 0.05)),
            seasonality_mode=p_cfg.get("seasonality_mode", "additive"),
        ),
    ]


def run_pipeline(cfg_path: str, forecast_h: int = 1) -> None:
    # === Config ===
    cfg = load_config(cfg_path)
    outputs_dir = cfg.get("outputs_dir", "outputs")
    ensure_dir(outputs_dir)

    yahoo_cfg = cfg.get("data", {}).get("yahoo", {})
    bmx_cfg = cfg.get("data", {}).get("banxico", {})
    model_cfg = cfg.get("model", {}) or {}

    # Normaliza resample para evitar deprecations
    resample = yahoo_cfg.get("resample", "ME")
    if resample == "M":
        print("Info: 'M' está deprecado; usando 'ME' (MonthEnd).")
        resample = "ME"

    # === Target: activo financiero (log-cierre mensual) ===
    ticker = yahoo_cfg.get("ticker", "^MXX")
    start = yahoo_cfg.get("start", "2010-01-01")
    y = load_asset_monthly_logclose(ticker=ticker, start=start, resample=resample)

    # === Exógena: INPC YoY desde Banxico ===
    # token desde YAML o variable BANXICO_TOKEN (mejor)
    token = (bmx_cfg.get("token") or os.getenv("BANXICO_TOKEN"))
    exog = None
    if token:
        df_bmx = descarga_bmx_series(
            series_dict=bmx_cfg.get("series", {}),
            fechainicio=start,
            fechafin=pd.Timestamp.today().strftime("%Y-%m-%d"),
            token=token,
        )
        exog = inpc_yoy_from_banxico(df_bmx)  # % interanual; NaN en primeros 12 meses

    # === Alinear y DEPURAR (sin rellenar) ===
    if isinstance(y, pd.DataFrame):
        y = y.squeeze()
    if exog is not None and isinstance(exog, pd.DataFrame):
        if "inflacion_yoy_%" in exog.columns:
            exog = exog["inflacion_yoy_%"]
        else:
            num_cols = [c for c in exog.columns if pd.api.types.is_numeric_dtype(exog[c])]
            exog = exog[num_cols[0]] if num_cols else exog.iloc[:, 0]

    if exog is not None:
        aligned = pd.concat([y.rename("y"), exog.rename("exog")], axis=1).reindex(y.index).dropna()
        y = aligned["y"]
        exog = aligned["exog"]
    else:
        y = y.dropna()

    # === Gráfico base (antes de descomposición) ===
    fig0 = make_subplots(specs=[[{"secondary_y": exog is not None}]])
    fig0.add_trace(go.Scatter(x=y.index, y=y, name=f"log({ticker})", mode="lines"))
    if exog is not None:
        fig0.add_trace(
            go.Scatter(x=exog.index, y=exog, name="INPC YoY (%)", mode="lines"),
            secondary_y=True,
        )
        fig0.update_yaxes(title_text="Inflación YoY (%)", secondary_y=True)
    fig0.update_layout(
        title=f"Serie objetivo (log) y exógena (si aplica) – {ticker}",
        xaxis_title="Fecha",
        yaxis_title="log(precio)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=500,
    )
    fig0.write_html(os.path.join(outputs_dir, "00_base_series.html"), include_plotlyjs="cdn")

    # === Split ===
    period = int(model_cfg.get("period", 12))
    test_size_cfg = int(model_cfg.get("test_size", 24))

    n = len(y)
    if n <= 1:
        raise ValueError(
            f"No hay datos suficientes después de alinear y limpiar (n={n}). "
            "Revisa el rango de fechas y que INPC tenga meses completos."
        )

    test_size = min(test_size_cfg, max(1, n - 1))
    if test_size != test_size_cfg:
        print(f"Info: test_size ajustado a {test_size} (n={n}).")

    y_train, y_test = train_test_split_series(y, test_size=test_size)
    exog_train = exog.reindex(y_train.index) if exog is not None else None
    exog_test = exog.reindex(y_test.index) if exog is not None else None

    # === Modelos (instancias para el split) ===
    models = _build_models(model_cfg, period)

    # === Entrena / Pronostica / Evalúa ===
    rows = []
    preds: dict[str, pd.Series] = {}

    for model in models:
        if isinstance(model, ProphetDecomposer):
            model.fit(y_train, exog=exog_train)
            yhat = model.forecast(h=len(y_test), exog_future=exog_test)
        else:
            model.fit(y_train)
            yhat = model.forecast(h=len(y_test))

        # Alinea y fuerza 1-D
        yhat = yhat.reindex(y_test.index)
        yhat = pd.Series(np.asarray(yhat).ravel(), index=yhat.index, name=model.name)
        preds[model.name] = yhat

        row = {"model": model.name}
        row.update(evaluate(y_train, y_test, yhat, seasonality=period))
        rows.append(row)

    metrics_df = pd.DataFrame(rows).set_index("model").sort_values("RMSE")

    # === Construye DataFrame de predicciones (todo 1-D) ===
    y_test_1d = pd.Series(np.asarray(y_test).ravel(), index=y_test.index, name="y_test")
    pred_df = pd.DataFrame({"y_test": y_test_1d})
    for name, s in preds.items():
        pred_df[name] = pd.Series(np.asarray(s).ravel(), index=s.index).reindex(y_test_1d.index)

    # === Gráfico comparativo (test vs yhat) ===
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=y_train.index, y=y_train, name="Train (log)", mode="lines", line=dict(dash="dot")))
    fig1.add_trace(go.Scatter(x=y_test.index, y=y_test, name="Test (log)", mode="lines"))
    for name, series in preds.items():
        fig1.add_trace(go.Scatter(x=series.index, y=series, name=f"yhat_{name}", mode="lines"))
    fig1.update_layout(
        title="Comparación de modelos (log): Test vs Pronósticos",
        xaxis_title="Fecha",
        yaxis_title="log(precio)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=550,
    )
    fig1.write_html(os.path.join(outputs_dir, "01_comparacion_modelos.html"), include_plotlyjs="cdn")

    # === Guardado de métricas/preds del split ===
    ticker_sanitized = ticker.replace(".", "_")
    metrics_path = os.path.join(outputs_dir, f"metrics_{ticker_sanitized}.csv")
    pred_path = os.path.join(outputs_dir, f"preds_{ticker_sanitized}.csv")
    metrics_df.to_csv(metrics_path)
    pred_df.to_csv(pred_path)

    print("\n=== Resultado (log-precio) ===")
    print(metrics_df.round(4))
    print(f"\nMétricas guardadas en: {metrics_path}")
    print(f"Predicciones guardadas en: {pred_path}")
    print(f"\nMejor modelo por RMSE (split): {metrics_df.index[0]}")

    # === Pronóstico fuera de muestra (h pasos) reentrenando con TODO ===
    freq = pd.infer_freq(y.index) or "ME"
    future_index = pd.date_range(y.index[-1], periods=forecast_h + 1, freq=freq)[1:]

    models_full = _build_models(model_cfg, period)
    future_preds: dict[str, pd.Series] = {}

    for model in models_full:
        if isinstance(model, ProphetDecomposer):
            model.fit(y, exog=exog)  # entrena con toda la muestra depurada
            exf = None
            if exog is not None:
                # estrategia simple: mantener exógena en su último valor observado
                exf = pd.Series(exog.iloc[-1], index=future_index, name="inflacion")
            yh = model.forecast(h=forecast_h, exog_future=exf)
        else:
            model.fit(y)
            yh = model.forecast(h=forecast_h)

        yh = pd.Series(np.asarray(yh).ravel(), index=yh.index, name=model.name)
        future_preds[model.name] = yh

    # Tabla de pronósticos (log y niveles)
    future_df_log = pd.DataFrame({k: pd.Series(np.asarray(v).ravel(), index=v.index) for k, v in future_preds.items()})
    future_df_log.index.name = "fecha"
    future_df_lvl = np.exp(future_df_log)
    future_df_lvl.index = future_df_log.index

    forecast_log_path = os.path.join(outputs_dir, f"forecast_next_{forecast_h}_log_{ticker_sanitized}.csv")
    forecast_lvl_path = os.path.join(outputs_dir, f"forecast_next_{forecast_h}_lvl_{ticker_sanitized}.csv")
    future_df_log.to_csv(forecast_log_path)
    future_df_lvl.to_csv(forecast_lvl_path)

    # Gráfico de pronósticos futuros
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=y.index, y=y, name="Serie (log)", mode="lines"))
    for name, series in future_preds.items():
        fig2.add_trace(go.Scatter(x=series.index, y=series, name=f"Forecast {name}", mode="lines"))
    fig2.update_layout(
        title=f"Pronóstico fuera de muestra (h={forecast_h}) – log(precio)",
        xaxis_title="Fecha",
        yaxis_title="log(precio)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=550,
    )
    fig2.write_html(os.path.join(outputs_dir, "02_forecasts_next_h.html"), include_plotlyjs="cdn")

    # Imprime último valor pronosticado por modelo
    print(f"\n=== Pronóstico fuera de muestra (h={forecast_h}) ===")
    last_row = future_df_log.iloc[-1]
    for name, val in last_row.items():
        print(f"{name:>12}: log={val:.4f} | nivel≈{float(np.exp(val)):.4f}")
    print(f"\nForecast (log) guardado en: {forecast_log_path}")
    print(f"Forecast (niveles) guardado en: {forecast_lvl_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Comparación: STL(LOESS), HP, Holt-Winters, Prophet + gráficos y pronóstico fuera de muestra"
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Ruta a config.yaml")
    parser.add_argument("--forecast_h", type=int, default=1, help="Horizonte de pronóstico fuera de muestra (pasos)")
    args = parser.parse_args()
    run_pipeline(args.config, forecast_h=args.forecast_h)
