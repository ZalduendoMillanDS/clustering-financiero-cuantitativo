"""Descarga y preparación de los precios.

Los precios proceden de Yahoo Finance (librería ``yfinance``) y **no se publican**: se guardan
únicamente en una copia local, ``data/precios.csv.gz``, excluida del repositorio. Ninguna función
de este módulo imprime ni muestra precios.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .configuracion import cargar_config, ruta, tickers_universo

COLUMNAS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]


def a_formato_largo(datos: pd.DataFrame) -> pd.DataFrame:
    """Convierte la salida de ``yf.download(..., group_by="ticker")`` a formato largo (una fila por día y activo)."""
    partes = []
    for ticker in datos.columns.get_level_values(0).unique():
        parte = datos[ticker].copy()
        parte["Ticker"] = ticker
        partes.append(parte)
    largo = pd.concat(partes).reset_index()
    largo = largo.rename(columns={largo.columns[0]: "Date"})
    largo = largo.reindex(columns=COLUMNAS).dropna(subset=["Close"])
    return largo.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def descargar_precios(tickers=None, inicio=None, fin=None, archivo=None) -> pd.DataFrame:
    """Descarga de Yahoo Finance los precios diarios ajustados y los guarda en ``data/``.

    Por defecto descarga todo el universo más el índice de referencia, desde el inicio del estudio
    hasta el último día de datos del proyecto.
    """
    import yfinance as yf  # solo se importa al descargar

    cfg = cargar_config()
    tickers = list(tickers) if tickers is not None else tickers_universo(incluir_referencia=True)
    inicio = inicio or cfg["periodo"]["inicio_estudio"]
    fin = fin or cfg["periodo"]["fin_datos"]
    archivo = Path(archivo) if archivo else ruta(cfg["datos"]["archivo"])
    fin_exclusivo = (pd.Timestamp(fin) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    datos = yf.download(tickers, start=inicio, end=fin_exclusivo, interval="1d", group_by="ticker",
                        auto_adjust=True, threads=True, progress=False)
    largo = a_formato_largo(datos)
    largo = largo[largo["Date"] <= pd.Timestamp(fin)]
    archivo.parent.mkdir(parents=True, exist_ok=True)
    largo.to_csv(archivo, index=False)
    return largo


def cargar_precios(archivo=None, descargar_si_falta: bool = True) -> pd.DataFrame:
    """Lee la copia local de los precios; si no existe, la descarga (o avisa de cómo hacerlo)."""
    cfg = cargar_config()
    archivo = Path(archivo) if archivo else ruta(cfg["datos"]["archivo"])
    if archivo.is_file():
        return pd.read_csv(archivo, parse_dates=["Date"])
    if descargar_si_falta:
        return descargar_precios(archivo=archivo)
    raise FileNotFoundError(f"No existe {archivo}. Para descargarlo: python scripts/descargar_datos.py")


def panel_ohlc(largo: pd.DataFrame) -> pd.DataFrame:
    """Pasa los precios a formato ancho: columnas (Ticker, Open/High/Low/Close)."""
    ancho = largo.pivot(index="Date", columns="Ticker", values=["Open", "High", "Low", "Close"])
    return ancho.swaplevel(axis=1).sort_index(axis=1)


@dataclass
class Panel:
    """Series diarias de una ventana ya preparadas para calcular los estadísticos."""

    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    retornos: pd.DataFrame
    rango_verdadero: pd.DataFrame
    sin_datos: list = field(default_factory=list)
    incompletos: list = field(default_factory=list)

    @property
    def tickers(self) -> list:
        return list(self.close.columns)

    @property
    def n_sesiones(self) -> int:
        return len(self.close)


def cierres(ohlc: pd.DataFrame, tickers, inicio, fin) -> pd.DataFrame:
    """Cierres de los días de mercado entre ``inicio`` y ``fin`` (ambos incluidos), con los festivos rellenados."""
    cierre = ohlc.xs("Close", axis=1, level=1).loc[inicio:fin, list(tickers)]
    return cierre[cierre.index.dayofweek < 5].ffill().bfill()


def preparar(ohlc: pd.DataFrame, inicio, fin, tickers, cobertura_minima: float = 0.9) -> Panel:
    """Prepara una ventana con la misma metodología del trabajo.

    1. Se conservan los días de mercado abierto (lunes a viernes): el movimiento de fin de semana de las
       criptomonedas queda recogido en el lunes.
    2. Se descartan los activos sin datos o con historial incompleto en la ventana, para que la imputación
       solo rellene huecos puntuales (festivos).
    3. Imputación forward/backward fill.
    4. Retornos logarítmicos y rango verdadero relativo al cierre anterior. Se elimina la primera fila,
       que no tiene cierre previo.
    """
    tickers = list(tickers)
    disponibles = set(ohlc.columns.get_level_values(0))
    sin_datos = [t for t in tickers if t not in disponibles]
    usados = [t for t in tickers if t in disponibles]

    df = ohlc.loc[inicio:fin, usados]
    df = df[df.index.dayofweek < 5]
    cobertura = df.xs("Close", axis=1, level=1).notna().mean()
    incompletos = [t for t in usados if cobertura.get(t, 0) < cobertura_minima]
    usados = [t for t in usados if t not in incompletos]
    df = df.ffill().bfill()

    close = df.xs("Close", axis=1, level=1)[usados]
    high = df.xs("High", axis=1, level=1)[usados]
    low = df.xs("Low", axis=1, level=1)[usados]
    cierre_previo = close.shift(1)
    retornos = np.log(close / cierre_previo)
    rango = (np.maximum(high, cierre_previo) - np.minimum(low, cierre_previo)) / cierre_previo

    recortar = lambda x: x.iloc[1:]  # noqa: E731
    return Panel(recortar(close), recortar(high), recortar(low), recortar(retornos), recortar(rango),
                 sin_datos=sin_datos, incompletos=incompletos)
