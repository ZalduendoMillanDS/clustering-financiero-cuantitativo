import numpy as np
import pandas as pd
import pytest

from clustering_financiero.configuracion import cargar_config, cargar_universo, tickers_universo
from clustering_financiero.datos import a_formato_largo, cargar_precios, cierres, preparar


def test_universo_corregido():
    tickers = tickers_universo()
    assert len(tickers) == 279 and len(set(tickers)) == 279
    for corregido in ["UNI7083-USD", "TTE", "B", "XYZ", "RVTY", "MRSH", "BNY"]:
        assert corregido in tickers
    for eliminado in ["UNI-USD", "TOT", "GOLD", "SQ", "PKI", "MMC", "BK", "RBC", "ANTM", "CMA", "MATIC-USD",
                      "PXD", "HES", "WBA", "CS", "KOL"]:
        assert eliminado not in tickers
    assert "SPY" not in tickers and "SPY" in tickers_universo(incluir_referencia=True)
    assert set(cargar_universo()["tipo"]) == {"accion", "etf", "cripto"}


def test_config_basica():
    cfg = cargar_config()
    assert cfg["periodo"]["inicio_estudio"] < cfg["periodo"]["fin_estudio"] < cfg["periodo"]["fin_datos"]
    assert cfg["datos"]["archivo"].startswith("data/")


def test_formato_largo_desde_yfinance():
    fechas = pd.date_range("2024-01-01", periods=3)
    columnas = pd.MultiIndex.from_product([["AAA", "FALLA"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
                                          names=["Ticker", "Price"])
    datos = pd.DataFrame(np.nan, index=pd.Index(fechas, name="Date"), columns=columnas)
    datos["AAA"] = np.arange(18.0).reshape(3, 6)
    largo = a_formato_largo(datos)
    assert list(largo.columns) == ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    assert set(largo["Ticker"]) == {"AAA"}  # el ticker sin datos desaparece
    assert len(largo) == 3


def test_preparar(ohlc, tickers_simulados):
    panel = preparar(ohlc, "2022-01-03", "2023-06-30", tickers_simulados + ["NO_EXISTE"])
    assert panel.sin_datos == ["NO_EXISTE"]
    assert panel.incompletos == ["NUEVO"]  # sin historial completo: no se imputa
    assert (panel.close.index.dayofweek < 5).all()  # solo días de mercado
    assert not panel.close.isna().any().any()
    c = cierres(ohlc, panel.tickers, "2022-01-03", "2023-06-30")
    esperado = np.log(c / c.shift(1)).iloc[1:]
    pd.testing.assert_frame_equal(panel.retornos, esperado)


def test_cargar_sin_archivo_no_descarga(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_precios(tmp_path / "no_existe.csv.gz", descargar_si_falta=False)
