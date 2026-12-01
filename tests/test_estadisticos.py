import numpy as np
import pandas as pd

from clustering_financiero.datos import panel_ohlc, preparar
from clustering_financiero.estadisticos import VARIABLES, calcular_estadisticos


def _panel(ohlc, tickers):
    return preparar(ohlc, "2022-01-03", "2023-06-30", tickers)


def test_formulas(ohlc, tickers_simulados):
    panel = _panel(ohlc, tickers_simulados)
    est = calcular_estadisticos(panel)
    assert list(est.columns) == VARIABLES
    t = "F0A0"
    c, h, l, r = panel.close[t], panel.high[t], panel.low[t], panel.retornos[t]
    assert np.isclose(est.loc[t, "ret_total"], c.iloc[-1] / c.iloc[0] - 1)
    assert np.isclose(est.loc[t, "ret_vol"], r.std())
    assert np.isclose(est.loc[t, "drawdown"], (c / c.cummax() - 1).min())
    assert np.isclose(est.loc[t, "hl_ratio"], (h / l).mean())


def test_atr_incluye_huecos():
    fechas = pd.bdate_range("2024-01-01", periods=3)
    largo = pd.DataFrame({
        "Date": fechas, "Ticker": "X",
        "Open": [100, 100, 120], "High": [101, 101, 121], "Low": [99, 99, 119], "Close": [100, 100, 120],
        "Volume": 1.0,
    })
    panel = preparar(panel_ohlc(largo), fechas[0], fechas[-1], ["X"])
    # día con hueco: máximo 121, cierre previo 100 -> rango verdadero = (121 - 100) / 100
    assert np.isclose(panel.rango_verdadero["X"].iloc[-1], 0.21)


def test_estadisticos_no_dependen_del_nivel_de_precio(precios_largos, tickers_simulados):
    """La corrección de la ATR: multiplicar los precios de un activo no cambia ninguno de sus estadísticos."""
    caro = precios_largos.copy()
    filas = caro["Ticker"] == "F1A0"
    caro.loc[filas, ["Open", "High", "Low", "Close"]] *= 1000
    base = calcular_estadisticos(_panel(panel_ohlc(precios_largos), tickers_simulados))
    escalado = calcular_estadisticos(_panel(panel_ohlc(caro), tickers_simulados))
    pd.testing.assert_frame_equal(base, escalado, rtol=1e-9)
