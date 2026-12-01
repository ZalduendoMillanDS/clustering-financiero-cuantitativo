"""Dependencia entre activos: correlación y caídas conjuntas (cópula empírica), y clustering jerárquico."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import multivariate_normal, norm


def correlacion(retornos: pd.DataFrame) -> pd.DataFrame:
    """Correlación de Pearson entre los retornos diarios."""
    return retornos.corr()


def distancia_correlacion(rho: pd.DataFrame) -> pd.DataFrame:
    """Distancia de Mantegna: d = sqrt((1 - rho) / 2). Vale 0 para activos idénticos y 1 para opuestos."""
    valores = np.sqrt(0.5 * (1 - np.clip(rho.to_numpy(dtype=float), -1, 1)))
    np.fill_diagonal(valores, 0.0)
    return pd.DataFrame(valores, index=rho.index, columns=rho.columns)


def pseudo_observaciones(retornos: pd.DataFrame) -> pd.DataFrame:
    """Rangos normalizados (cópula empírica): cada retorno se sustituye por su percentil dentro de su activo."""
    return retornos.rank() / (len(retornos) + 1)


def dependencia_cola(retornos: pd.DataFrame, q: float = 0.10, cola: str = "inferior") -> pd.DataFrame:
    """Coeficiente empírico de dependencia en cola al nivel q.

    Para la cola inferior, lambda_ij = P(U_i <= q, U_j <= q) / q: la probabilidad de que el activo i esté
    en su peor q % de días cuando el activo j también lo está. Vale q si los activos son independientes
    y 1 si caen siempre a la vez. La cola superior es el análogo para los mejores días.
    """
    U = pseudo_observaciones(retornos).to_numpy()
    if cola == "inferior":
        indicador = (U <= q).astype(float)
    elif cola == "superior":
        indicador = (U > 1 - q).astype(float)
    else:
        raise ValueError("cola debe ser 'inferior' o 'superior'")
    lam = indicador.T @ indicador / (len(U) * q)
    return pd.DataFrame(lam, index=retornos.columns, columns=retornos.columns)


def cola_gaussiana(rho_spearman: pd.DataFrame, q: float = 0.10, puntos: int = 400) -> pd.DataFrame:
    """Dependencia en cola que implicaría una cópula normal con la misma correlación de rangos.

    Es lo que se esperaría si la correlación lo explicara todo. Para la cópula normal, la correlación
    de Pearson subyacente es 2·sen(pi·rho_s/6).
    """
    z = norm.ppf(q)
    rejilla = np.linspace(-0.999, 0.999, puntos)
    prob = np.array([multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([z, z]) for r in rejilla])
    rho = 2 * np.sin(np.pi * np.clip(rho_spearman.to_numpy(dtype=float), -1, 1) / 6)
    valores = np.interp(rho, rejilla, prob) / q
    np.fill_diagonal(valores, 1.0)
    return pd.DataFrame(valores, index=rho_spearman.index, columns=rho_spearman.columns)


def distancia_cola(lam: pd.DataFrame, q: float = 0.10) -> pd.DataFrame:
    """Distancia a partir de la dependencia en cola, en la misma escala que la de la correlación.

    Se normaliza lambda para que valga 0 con independencia y 1 con dependencia perfecta, y se aplica
    la misma transformación que a la correlación.
    """
    tau = (lam.to_numpy(dtype=float) - q) / (1 - q)
    valores = np.sqrt(0.5 * (1 - np.clip(tau, -1, 1)))
    np.fill_diagonal(valores, 0.0)
    return pd.DataFrame(valores, index=lam.index, columns=lam.columns)


def agrupar_jerarquico(distancia: pd.DataFrame, k: int, enlace: str = "ward"):
    """Clustering jerárquico sobre una matriz de distancias.

    Devuelve los grupos (numerados 1..k en el orden en que aparecen en el dendrograma) y el orden de
    los activos en el dendrograma, útil para dibujar la matriz reordenada.
    """
    Z = linkage(squareform(distancia.to_numpy(dtype=float), checks=False), method=enlace)
    etiquetas = fcluster(Z, k, criterion="maxclust")
    orden = leaves_list(Z)
    renumerar, siguiente = {}, 1
    for i in orden:
        if etiquetas[i] not in renumerar:
            renumerar[etiquetas[i]] = siguiente
            siguiente += 1
    grupos = pd.Series([renumerar[e] for e in etiquetas], index=distancia.index, name="grupo")
    return grupos, list(distancia.index[orden])


def triangulo_superior(matriz: pd.DataFrame) -> np.ndarray:
    """Valores de cada par de activos (sin la diagonal ni repeticiones)."""
    i, j = np.triu_indices(len(matriz), k=1)
    return matriz.to_numpy()[i, j]
