import numpy as np
import pandas as pd

from clustering_financiero.carteras import (backtest_mensual, carteras_al_azar, diversificacion, metricas_carteras,
                                    pesos_equiponderados, pesos_hrp, pesos_minima_varianza, pesos_varianza_inversa,
                                    pesos_volatilidad_inversa, rendimientos_mantener, rotacion)
from clustering_financiero.datos import preparar
from clustering_financiero.estadisticos import calcular_estadisticos
from clustering_financiero.perfiles import ajustar_perfiles
from clustering_financiero.rodante import clasificacion_mensual, fines_de_mes


def test_fines_de_mes():
    indice = pd.date_range("2024-01-01", "2024-04-30", freq="D")
    fines = fines_de_mes(indice, "2024-02")
    assert [f.strftime("%Y-%m-%d") for f in fines] == ["2024-02-29", "2024-03-29", "2024-04-30"]


def retornos_simulados(n_dias=500, semilla=0):
    """Dos bloques de tres activos muy correlacionados entre sí e independientes entre bloques."""
    rng = np.random.default_rng(semilla)
    f1, f2 = rng.normal(0, 0.01, n_dias), rng.normal(0, 0.02, n_dias)
    datos = {f"A{i}": f1 + rng.normal(0, 0.003, n_dias) for i in range(3)}
    datos |= {f"B{i}": f2 + rng.normal(0, 0.006, n_dias) for i in range(3)}
    return pd.DataFrame(datos)


def test_pesos_referencia():
    r = retornos_simulados()
    assert np.isclose(pesos_equiponderados(r.columns).sum(), 1)
    iv, ivp = pesos_volatilidad_inversa(r), pesos_varianza_inversa(r)
    assert np.isclose(iv.sum(), 1) and np.isclose(ivp.sum(), 1)
    assert np.isclose(ivp["A0"] / ivp["B0"], r["B0"].var() / r["A0"].var())
    mv = pesos_minima_varianza(r)
    assert np.isclose(mv.sum(), 1) and (mv >= 0).all()


def test_hrp():
    r = retornos_simulados()
    for enlace in ("single", "ward"):
        w = pesos_hrp(r, enlace=enlace)
        assert np.isclose(w.sum(), 1) and (w > 0).all()
        # los bloques son independientes: cada uno recibe peso según su varianza, como en la varianza inversa
        bloque_a = r[["A0", "A1", "A2"]].mean(axis=1).var()
        bloque_b = r[["B0", "B1", "B2"]].mean(axis=1).var()
        assert abs(w.filter(like="A").sum() - bloque_b / (bloque_a + bloque_b)) < 0.05
    # con dos activos, HRP coincide con la varianza inversa
    dos = r[["A0", "B0"]]
    assert np.allclose(pesos_hrp(dos), pesos_varianza_inversa(dos))
    # el resultado no depende del orden de las columnas
    desordenado = r[["B2", "A1", "B0", "A2", "A0", "B1"]]
    assert np.allclose(pesos_hrp(desordenado, enlace="ward").sort_index(), pesos_hrp(r, enlace="ward").sort_index())


def test_diversificacion():
    pesos = pd.DataFrame([[0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3]], columns=list("abc"))
    d = diversificacion(pesos)
    assert np.isclose(d["n_efectivo"], 2.5) and np.isclose(d["peso_maximo"], (0.5 + 1 / 3) / 2)


def test_rendimientos_mantener():
    precios = pd.DataFrame({"a": [100, 110, 121], "b": [100, 100, 50]}, index=pd.bdate_range("2024-01-01", periods=3))
    r = rendimientos_mantener(precios, pd.Series({"a": 0.5, "b": 0.5}))
    assert np.allclose(r.values, [0.05, (0.5 * 1.21 + 0.25) / 1.05 - 1])


def test_backtest_sin_informacion_futura(ohlc):
    tickers = [t for t in ohlc.columns.get_level_values(0).unique() if t.startswith("F")]
    fechas = fines_de_mes(ohlc.index, "2023-01", "2023-06-30")
    vistos = []

    def espia(panel):
        vistos.append(panel.close.index.max())
        return pesos_equiponderados(panel.tickers)

    estrategias = {"EW": espia, "HRP": lambda panel: pesos_hrp(panel.retornos)}
    rend, pesos = backtest_mensual(ohlc, fechas, tickers, estrategias, anios=1)
    assert vistos == fechas[:-1]                    # cada mes solo ve datos hasta la fecha de formación
    assert rend.index.min() > fechas[0] and rend.index.max() == fechas[-1]
    assert list(pesos["HRP"].index) == fechas[:-1] and np.allclose(pesos["HRP"].sum(axis=1), 1)
    m = metricas_carteras(rend.assign(REF=rend["EW"]), referencia="REF", n_peores=5)
    assert {"rentabilidad", "volatilidad", "max_drawdown", "peores_dias_mercado"} <= set(m.columns)
    assert 0 <= rotacion(pesos["HRP"], ohlc, fechas) < 1

    azar = carteras_al_azar(ohlc, fechas, tickers, n=20, anios=1)
    assert azar.shape == (len(rend), 20) and azar.index.equals(rend.index)


def test_clasificacion_mensual(ohlc, tickers_simulados):
    tickers = [t for t in tickers_simulados if t != "NUEVO"]
    est = calcular_estadisticos(preparar(ohlc, "2022-01-03", "2022-12-30", tickers))
    _, modelo = ajustar_perfiles(est)
    fechas = fines_de_mes(ohlc.index, "2023-01", "2023-03-31")
    res = clasificacion_mensual(ohlc, fechas, tickers, modelo, anios=1)
    assert res["congelado"].shape == (len(tickers), 3) and res["adaptativo"].shape == (len(tickers), 3)
    assert res["k_calinski"].between(2, 10).all()
