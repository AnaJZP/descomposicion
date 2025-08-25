
# Descomposición y Pronóstico de Series Financieras (STL, HP, Holt–Winters, Prophet)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Comparativo de **4 métodos** de descomposición/forecast sobre un activo financiero mensual (en **log-precio**) con **inflación (INPC YoY)** como exógena:

- **STL (LOESS)**
- **Hodrick–Prescott (HP)**
- **Holt–Winters (suavizamiento exponencial)**
- **Prophet** (+ regresor de inflación)

El pipeline:
1) Lee parámetros desde `config.yaml`.
2) Descarga **target** desde Yahoo Finance y **INPC** desde Banxico (SIE).
3) Alinea por fin de mes (**ME**) y **recorta** filas con `NaN` (no rellena).
4) Split **train/test**, entrena y pronostica, calcula **RMSE/MAE/MAPE/sMAPE/MASE**.
5) Genera **gráficos Plotly** y **CSV** de métricas/predicciones.
6) Reentrena con todo y pronostica **h** pasos a futuro (en log y niveles).

> **Nota:** Trabajamos en **log**; en el reporte se muestra también el pronóstico convertido a **niveles** con `exp(log_pred)`.

---

## 🚀 Quickstart

```bash
# 1) Clonar
git clone https://github.com/AnaJZP/descomposicion.git
cd descomposicion

# 2) Crear venv e instalar
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate
pip install -r requirements.txt

# 3) Configurar token de Banxico SIN ponerlo en el repo
# PowerShell (Windows) - válido para la sesión
$env:BANXICO_TOKEN = "TU_TOKEN_AQUI"
# macOS/Linux
export BANXICO_TOKEN="TU_TOKEN_AQUI"

# 4) Copiar la plantilla de config y editar
cp config.example.yaml config.yaml
# (opcional) Cambia ticker, fechas, etc.

# 5) Ejecutar (ejemplo: 3 meses de forecast fuera de muestra)
python -m src.main --config config.yaml --forecast_h 3
```

### Archivos de salida

* `outputs/00_base_series.html` — serie objetivo (log) + INPC YoY (si aplica)
* `outputs/01_comparacion_modelos.html` — **y\_test** vs **yhat** de cada método (log)
* `outputs/02_forecasts_next_h.html` — pronóstico **h** pasos (log)
* `outputs/metrics_<ticker>.csv` — métricas por modelo
* `outputs/preds_<ticker>.csv` — `y_test` y pronósticos en log
* `outputs/forecast_next_h_log_<ticker>.csv` — forecast futuro (log)
* `outputs/forecast_next_h_lvl_<ticker>.csv` — forecast futuro (niveles)

> Abre los `.html` con tu navegador (doble clic o `explorer .\outputs` / `open outputs`).

---

## ⚙️ Configuración

Ejemplo de configuración yaml `config.example.yaml`:

```yaml
data:
  yahoo:
    ticker: "^MXX"        # IPC de México (puedes cambiarlo por WALMEX.MX, etc.)
    start: "2010-01-01"
    resample: "ME"        # MonthEnd
  banxico:
    token: null           # ← deja null para usar la env BANXICO_TOKEN
    series:
      SP1: "INPC"         # puedes agregar más series SIE si quieres
outputs_dir: "outputs"

model:
  period: 12
  test_size: 24
  holtwinters:
    trend: "add"
    damped_trend: true
    seasonal: "add"
    seasonal_periods: 12
  prophet:
    yearly_seasonality: true
    add_monthly_seasonality: true
    changepoint_prior_scale: 0.05
    seasonality_mode: "additive"
```

> Si prefieres, puedes poner el token en `config.yaml`, pero **no lo subas**. Lo recomendado es usar **BANXICO\_TOKEN** como variable de entorno.

---

## 📁 Estructura

```
descomposicion/
├── config.example.yaml
├── requirements.txt
├── README.md
├── docs/
│   ├── Descomposicion_Pipeline_Tutorial.tex
│   └── pipeline.dot
└── src/
    ├── config.py
    ├── data_loader.py
    ├── metrics.py
    ├── main.py
    └── decomp/
        ├── base.py
        ├── stl_decomp.py
        ├── hpfilter.py
        ├── holtwinters.py
        └── prophet_decomp.py
```

---

## 🧪 Métricas

* **RMSE/MAE** sobre log.
* **MAPE/sMAPE** (robustos a escala).
* **MASE** (comparación contra naive estacional si `period>1`).

---

## 🔌 Datos y créditos

* **Yahoo Finance** (precios ajustados) vía `yfinance`.
* **Banxico SIE**: INPC (SP1). Consulta su \[política de uso] y añade tu token como **BANXICO\_TOKEN**.

---

## 🛠 Troubleshooting

* **Prophet tarda la primera vez**: compila `cmdstan`. Déjalo terminar; es normal.
* **`NaN in column 'inflacion'`**: asegúrate de usar `resample: "ME"` y que el INPC YoY tenga 12+ meses; el pipeline recorta filas con NaN.
* **`test_size` muy grande**: el código lo ajusta si la muestra útil es corta tras limpiar.


---

## 🤝 Contribuir

Issues y PRs bienvenidos. Ideas: intervalos de incertidumbre, reporte HTML final, evaluación rolling-origin, MASE diario/trimestral.

````

---

## 2) `.gitignore`

Crea `.gitignore`:

```gitignore
# Entorno y cache
venv/
.venv/
__pycache__/
*.pyc
.DS_Store

# VS Code/IDE
.vscode/
.idea/

# Salidas
outputs/
*.html
*.png

# Config/local
.env
config.yaml

# Compilados LaTeX (si los generas)
*.aux
*.log
*.out
*.toc
*.pdf
````

> Ignoramos `config.yaml` y `.env` para evitar subir secretos.

---


---


> **Si alguna vez subiste el token por error**, ¡revoca el token en Banxico inmediatamente! y reescribe el historial del repo (BFG Repo-Cleaner o `git filter-repo`).

---


