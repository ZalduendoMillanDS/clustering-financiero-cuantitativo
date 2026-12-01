"""Datos simulados para los tests: ningún test descarga datos ni usa precios reales."""

import numpy as np
import pandas as pd
import pytest


def generar_precios(n_dias: int = 700, semilla: int = 0) -> pd.DataFrame:
    """Precios diarios simulados en formato largo (como data/precios.csv.gz).

    Cuatro familias de activos que se mueven juntas (factores comunes), un activo con un desplome
    puntual, un activo con historial incompleto y días de fin de semana para un activo "cripto".
    """
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("2022-01-03", periods=n_dias, freq="D")  # incluye fines de semana
    factores = rng.normal(0, 0.01, size=(n_dias, 4))
    filas = []
    tickers = []
    for f in range(4):
        for i in range(6):
            tickers.append((f"F{f}A{i}", f, 1.0 + 0.5 * f))
    tickers += [("CRASH", 0, 1.0), ("CRIPTO-USD", 3, 3.0), ("NUEVO", 1, 1.0)]
    for ticker, factor, escala in tickers:
        r = escala * (factores[:, factor] + rng.normal(0, 0.008, n_dias)) + 0.0003
        if ticker == "CRASH":
            r[n_dias // 2] = -0.45
        cierre = 50 * np.exp(np.cumsum(r))
        amplitud = np.abs(rng.normal(0, 0.01, n_dias)) * escala
        apertura = np.r_[cierre[0], cierre[:-1]] * (1 + rng.normal(0, 0.003, n_dias))
        maximo = np.maximum(cierre, apertura) * (1 + amplitud)
        minimo = np.minimum(cierre, apertura) * (1 - amplitud)
        for d in range(n_dias):
            fecha = fechas[d]
            if not ticker.endswith("-USD") and fecha.dayofweek >= 5:
                continue  # las acciones no cotizan en fin de semana
            if ticker == "NUEVO" and d < n_dias // 2:
                continue  # empieza a cotizar a mitad de periodo
            filas.append((fecha, ticker, apertura[d], maximo[d], minimo[d], cierre[d], 1000.0))
    return pd.DataFrame(filas, columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])


@pytest.fixture(scope="session")
def precios_largos():
    return generar_precios()


@pytest.fixture(scope="session")
def ohlc(precios_largos):
    from clustering_financiero.datos import panel_ohlc

    return panel_ohlc(precios_largos)


@pytest.fixture(scope="session")
def tickers_simulados(precios_largos):
    return sorted(precios_largos["Ticker"].unique())
