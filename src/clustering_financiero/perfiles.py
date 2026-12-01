"""Clasificación de los activos por perfil de rentabilidad y riesgo (KMeans++) y detección de atípicos (DBSCAN)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .estadisticos import VARIABLES

NOMBRES = {0: "Crecimiento eficiente", 1: "Especulativo", 2: "Desplome puntual", 3: "Defensivo", 4: "Rezagado"}

# Reglas para numerar los cinco grupos según su perfil medio, aplicadas en este orden.
# El grupo que queda tras aplicarlas es el 4 (rezagado).
REGLAS = [("ret_kurt", 2, "max"), ("ret_vol", 1, "max"), ("ret_total", 0, "max"), ("ret_vol", 3, "min")]


def kmeans(k: int, semilla: int = 42, n_init: int = 10) -> KMeans:
    return KMeans(n_clusters=k, random_state=semilla, init="k-means++", n_init=n_init)


def metricas_kmeans(X, k_min: int = 2, k_max: int = 15, semilla: int = 42, n_init: int = 10) -> pd.DataFrame:
    """Inercia, Davies-Bouldin, silueta y Calinski-Harabasz para cada número de clusters."""
    filas = []
    for k in range(k_min, k_max + 1):
        modelo = kmeans(k, semilla, n_init)
        etiquetas = modelo.fit_predict(X)
        filas.append({"k": k, "inertia": modelo.inertia_, "D-B": davies_bouldin_score(X, etiquetas),
                      "silhouette": silhouette_score(X, etiquetas),
                      "calinski_harabasz": calinski_harabasz_score(X, etiquetas)})
    return pd.DataFrame(filas).set_index("k")


def numerar_por_perfil(perfil: pd.DataFrame) -> dict:
    """Asigna a cada grupo de KMeans (filas de ``perfil``) su número según las REGLAS."""
    if len(perfil) != len(NOMBRES):
        raise ValueError(f"Las reglas de numeración están pensadas para {len(NOMBRES)} grupos.")
    pendientes = list(perfil.index)
    asignacion = {}
    for variable, numero, criterio in REGLAS:
        serie = perfil.loc[pendientes, variable]
        grupo = serie.idxmax() if criterio == "max" else serie.idxmin()
        asignacion[grupo] = numero
        pendientes.remove(grupo)
    asignacion[pendientes[0]] = 4
    return asignacion


@dataclass
class ModeloPerfiles:
    """Escalado + KMeans ya ajustados, con la numeración por perfil. Permite clasificar datos nuevos sin reajustar."""

    escalador: StandardScaler
    modelo: KMeans
    mapa: dict

    def asignar(self, estadisticos: pd.DataFrame) -> pd.Series:
        X = self.escalador.transform(estadisticos[VARIABLES])
        return pd.Series(self.modelo.predict(X), index=estadisticos.index).map(self.mapa).rename("cluster")


def ajustar_perfiles(estadisticos: pd.DataFrame, k: int = 5, semilla: int = 42, n_init: int = 10):
    """Escala los estadísticos, ajusta KMeans++ y numera los grupos por perfil.

    Devuelve las etiquetas (Serie indexada por ticker) y el modelo ajustado.
    """
    escalador = StandardScaler().fit(estadisticos[VARIABLES])
    X = escalador.transform(estadisticos[VARIABLES])
    modelo = kmeans(k, semilla, n_init).fit(X)
    perfil = estadisticos[VARIABLES].groupby(modelo.labels_).mean()
    mapa = numerar_por_perfil(perfil)
    etiquetas = pd.Series(modelo.labels_, index=estadisticos.index).map(mapa).rename("cluster")
    return etiquetas, ModeloPerfiles(escalador, modelo, mapa)


def atipicos_dbscan(X, eps: float = 1.5, min_samples: int = 5) -> np.ndarray:
    """Etiquetas de DBSCAN (-1 = atípico)."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
