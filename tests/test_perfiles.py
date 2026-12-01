import numpy as np
import pandas as pd
import pytest

from clustering_financiero.datos import preparar
from clustering_financiero.estadisticos import VARIABLES, calcular_estadisticos
from clustering_financiero.perfiles import ajustar_perfiles, atipicos_dbscan, metricas_kmeans, numerar_por_perfil


def test_numerar_por_perfil():
    perfil = pd.DataFrame(0.0, index=[10, 11, 12, 13, 14], columns=VARIABLES)
    perfil["ret_kurt"] = [5, 100, 6, 7, 8]       # 11: desplome puntual
    perfil["ret_vol"] = [0.02, 0.03, 0.06, 0.01, 0.025]  # 12: especulativo; 13: defensivo
    perfil["ret_total"] = [1.5, -0.3, 0.3, 0.4, -0.05]   # 10: crecimiento eficiente
    assert numerar_por_perfil(perfil) == {11: 2, 12: 1, 10: 0, 13: 3, 14: 4}
    with pytest.raises(ValueError):
        numerar_por_perfil(perfil.iloc[:4])


def _estadisticos(ohlc, tickers):
    return calcular_estadisticos(preparar(ohlc, "2022-01-03", "2023-06-30", tickers))


def test_resultado_no_depende_del_orden(ohlc, tickers_simulados):
    est = _estadisticos(ohlc, tickers_simulados)
    a, _ = ajustar_perfiles(est, k=5, n_init=10)
    b, _ = ajustar_perfiles(est.iloc[::-1], k=5, n_init=10)
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


def test_modelo_congelado_reproduce_etiquetas(ohlc, tickers_simulados):
    est = _estadisticos(ohlc, tickers_simulados)
    etiquetas, modelo = ajustar_perfiles(est)
    pd.testing.assert_series_equal(modelo.asignar(est), etiquetas)
    assert etiquetas.loc["CRASH"] == 2  # el desplome puntual se identifica por su curtosis
    assert set(etiquetas) == {0, 1, 2, 3, 4}


def test_metricas_y_dbscan(ohlc, tickers_simulados):
    est = _estadisticos(ohlc, tickers_simulados)
    X = (est - est.mean()) / est.std(ddof=0)
    m = metricas_kmeans(X.to_numpy(), 2, 6)
    assert list(m.index) == [2, 3, 4, 5, 6]
    assert m["inertia"].is_monotonic_decreasing
    etiquetas = atipicos_dbscan(X.to_numpy(), eps=1.5, min_samples=3)
    assert len(etiquetas) == len(est) and np.isin(-1, etiquetas)
