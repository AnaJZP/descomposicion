
# =========================
# src/data_loader.py (Yahoo IPC + Banxico INPC)
# =========================
from __future__ import annotations
import numpy as np
import pandas as pd
import yfinance as yf
import requests
from typing import Dict, Optional



def load_asset_monthly_logclose(ticker: str, start: str = "2010-01-01", resample: str = "ME") -> pd.Series:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No se descargaron datos para {ticker}")
    y = df['Close'].resample(resample).last().dropna()
    y = np.log(y)
    y.name = f"log_close_{ticker}"
    return y


def descarga_bmx_series(series_dict: Dict[str, str], fechainicio: str, fechafin: str, token: str) -> Optional[pd.DataFrame]:
    headers = {'Bmx-Token': token}
    all_data = []
    for serie, nombre in series_dict.items():
        url = f'https://www.banxico.org.mx/SieAPIRest/service/v1/series/{serie}/datos/{fechainicio}/{fechafin}/'
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f'Error en la consulta para la serie {nombre}, código {response.status_code}')
            continue
        raw_data = response.json()
        if 'bmx' in raw_data and 'series' in raw_data['bmx'] and len(raw_data['bmx']['series']) > 0:
            serie_data = raw_data['bmx']['series'][0]
            if 'datos' in serie_data and len(serie_data['datos']) > 0:
                data = serie_data['datos']
                df = pd.DataFrame(data)
                df['dato'] = df['dato'].replace('N/E', np.nan).astype(float)
                df['fecha'] = pd.to_datetime(df['fecha'], dayfirst=True)
                df.set_index('fecha', inplace=True)
                df.rename(columns={'dato': nombre}, inplace=True)
                all_data.append(df)
            else:
                print(f"No se encontraron datos para la serie {nombre}")
        else:
            print(f"Estructura inesperada en la respuesta para la serie {nombre}")
    if all_data:
        df_final = pd.concat(all_data, axis=1).sort_index()
        return df_final
    else:
        print("No se descargaron datos.")
        return None



def inpc_yoy_from_banxico(df_bmx: pd.DataFrame) -> Optional[pd.Series]:
    if df_bmx is None or 'INPC' not in df_bmx.columns:
        return None
    s = df_bmx['INPC'].copy().sort_index()

    # Lleva cualquier fecha del mes al ÚLTIMO día del mes (MonthEnd)
    s.index = s.index.to_period('M').to_timestamp('M')

    # Asegura frecuencia mensual fin de mes y un único valor por mes
    s = s.resample('ME').last()

    # Variación anual (%) SIN rellenar automáticamente
    yoy = s.pct_change(12) * 100.0
    yoy.name = 'inflacion_yoy_%'
    return yoy
