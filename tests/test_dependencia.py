import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from clustering_financiero.datos import preparar
from clustering_financiero.dependencia import (agrupar_jerarquico, cola_gaussiana, correlacion, dependencia_cola,
                                        distancia_cola, distancia_correlacion, triangulo_superior)


def test_cola_independientes_y_identicos():
    rng = np.random.default_rng(1)
    R = pd.DataFrame(rng.normal(size=(20000, 3)), columns=["a", "b", "c"])
    R["d"] = R["a"]
    lam = dependencia_cola(R, q=0.1)
    assert abs(lam.loc["a", "b"] - 0.1) < 0.02     # independencia -> q
    assert np.isclose(lam.loc["a", "d"], 1.0)      # mismo activo -> 1
    assert np.allclose(lam, lam.T)
    sup = dependencia_cola(-R, q=0.1, cola="superior")
    assert np.allclose(sup, lam)                   # la cola superior de -X es la inferior de X


def test_cola_gaussiana():
    rho = pd.DataFrame([[1, 0.0, 0.5], [0.0, 1, 0.9], [0.5, 0.9, 1]], index=list("abc"), columns=list("abc"))
    g = cola_gaussiana(rho, q=0.1)
    assert abs(g.loc["a", "b"] - 0.1) < 0.005      # sin correlación -> q
    assert 0.1 < g.loc["a", "c"] < g.loc["b", "c"] < 1
    assert np.allclose(np.diag(g), 1)


def test_distancias():
    rho = pd.DataFrame([[1, 1, -1], [1, 1, -1], [-1, -1, 1]], index=list("abc"), columns=list("abc"), dtype=float)
    d = distancia_correlacion(rho)
    assert d.loc["a", "b"] == 0 and np.isclose(d.loc["a", "c"], 1)
    lam = pd.DataFrame([[1, 0.1], [0.1, 1]], index=list("ab"), columns=list("ab"))
    assert np.isclose(distancia_cola(lam, 0.1).loc["a", "b"], np.sqrt(0.5))  # independencia = correlación 0
    assert len(triangulo_superior(d)) == 3


def test_agrupar_recupera_familias(ohlc, tickers_simulados):
    familias = [t for t in tickers_simulados if t.startswith("F")]
    R = preparar(ohlc, "2022-01-03", "2023-06-30", familias).retornos
    grupos, orden = agrupar_jerarquico(distancia_correlacion(correlacion(R)), k=4)
    reales = [t[1] for t in grupos.index]
    assert adjusted_rand_score(reales, grupos) == 1.0
    assert sorted(grupos.unique()) == [1, 2, 3, 4] and sorted(orden) == sorted(familias)
    assert grupos.loc[orden[0]] == 1               # numerados en el orden del dendrograma
