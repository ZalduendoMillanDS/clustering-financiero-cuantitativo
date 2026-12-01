"""Repetición mensual del análisis con ventanas rodantes de dos años."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score

from .datos import preparar
from .estadisticos import calcular_estadisticos
from .perfiles import ModeloPerfiles, ajustar_perfiles


def fines_de_mes(indice: pd.DatetimeIndex, desde: str, hasta=None) -> list:
    """Último día de mercado (lunes a viernes) de cada mes con datos, desde el mes ``desde``."""
    dias = indice[indice.dayofweek < 5]
    if hasta is not None:
        dias = dias[dias <= pd.Timestamp(hasta)]
    fines = dias.to_series().groupby(dias.to_period("M")).max()
    return list(fines[fines.index >= pd.Period(desde, "M")])


def inicio_ventana(fecha, anios: int = 2) -> pd.Timestamp:
    return pd.Timestamp(fecha) - pd.DateOffset(years=anios)


def k_calinski(X, k_max: int = 10, semilla: int = 42, n_init: int = 10) -> int:
    """Número de clusters con el mayor Calinski-Harabasz (entre 2 y k_max)."""
    puntuaciones = {k: calinski_harabasz_score(X, KMeans(k, random_state=semilla, n_init=n_init).fit_predict(X))
                    for k in range(2, k_max + 1)}
    return max(puntuaciones, key=puntuaciones.get)


def clasificacion_mensual(ohlc, fechas, tickers, modelo_congelado: ModeloPerfiles, anios: int = 2, k: int = 5,
                          semilla: int = 42, n_init: int = 10, cobertura_minima: float = 0.9) -> dict:
    """Clasifica los activos cada fin de mes con los estadísticos de los ``anios`` años anteriores.

    - congelado: se aplica el modelo del estudio (mismo escalado y mismos centroides) a los estadísticos nuevos.
    - adaptativo: se reestima el escalado y KMeans cada mes y se numeran los grupos con las mismas reglas.
    Devuelve también el k con mayor Calinski-Harabasz de cada mes y los estadísticos calculados.
    """
    congelado, adaptativo, k_sugerido, estadisticos = {}, {}, {}, {}
    for fecha in fechas:
        panel = preparar(ohlc, inicio_ventana(fecha, anios), fecha, tickers, cobertura_minima)
        est = calcular_estadisticos(panel)
        estadisticos[fecha] = est
        congelado[fecha] = modelo_congelado.asignar(est)
        etiquetas, modelo = ajustar_perfiles(est, k, semilla, n_init)
        adaptativo[fecha] = etiquetas
        k_sugerido[fecha] = k_calinski(modelo.escalador.transform(est), semilla=semilla, n_init=n_init)
    return {"congelado": pd.DataFrame(congelado), "adaptativo": pd.DataFrame(adaptativo),
            "k_calinski": pd.Series(k_sugerido), "estadisticos": estadisticos}
