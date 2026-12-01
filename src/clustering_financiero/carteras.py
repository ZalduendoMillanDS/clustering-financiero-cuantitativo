"""Construcción de carteras con Hierarchical Risk Parity (HRP) y sus referencias.

HRP (López de Prado, 2016) aplica un clustering jerárquico de los activos para repartir el riesgo:
1. agrupa los activos en un árbol a partir de una distancia entre ellos;
2. los reordena según las hojas del árbol, de modo que los activos parecidos quedan juntos;
3. reparte el capital por bisección recursiva: divide la lista en dos mitades y asigna a cada una un peso
   inversamente proporcional a su varianza, y repite el proceso dentro de cada mitad.

Las referencias son las habituales en la literatura: 1/N, volatilidad inversa, varianza inversa, mínima
varianza con covarianza encogida (Ledoit-Wolf) y carteras con pesos al azar.

Son carteras con fines académicos, sin costes de transacción, y no constituyen una recomendación de inversión.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from sklearn.covariance import LedoitWolf

from .datos import cierres, preparar
from .dependencia import distancia_correlacion
from .rodante import inicio_ventana


# --- Referencias -----------------------------------------------------------------------------------

def pesos_equiponderados(tickers) -> pd.Series:
    tickers = list(tickers)
    return pd.Series(1 / len(tickers), index=tickers)


def pesos_volatilidad_inversa(retornos: pd.DataFrame) -> pd.Series:
    """Peso proporcional a 1/volatilidad."""
    inversa = 1 / retornos.std()
    return inversa / inversa.sum()


def pesos_varianza_inversa(retornos: pd.DataFrame) -> pd.Series:
    """Peso proporcional a 1/varianza: la paridad de riesgo que ignora las correlaciones (IVP)."""
    inversa = 1 / retornos.var()
    return inversa / inversa.sum()


def pesos_minima_varianza(retornos: pd.DataFrame) -> pd.Series:
    """Cartera de mínima varianza sin ventas en corto, con la covarianza encogida de Ledoit-Wolf."""
    cov = LedoitWolf().fit(retornos.to_numpy()).covariance_ * 1e4  # escala para la precisión numérica
    n = cov.shape[0]
    resultado = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n), jac=lambda w: 2 * cov @ w, method="SLSQP",
                         bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                         options={"maxiter": 1000, "ftol": 1e-12})
    if not resultado.success:
        raise RuntimeError(f"La optimización de mínima varianza no converge: {resultado.message}")
    w = np.clip(resultado.x, 0, None)
    return pd.Series(w / w.sum(), index=retornos.columns)


# --- Hierarchical Risk Parity ----------------------------------------------------------------------

def _varianza_ivp(cov: np.ndarray, indices: list) -> float:
    """Varianza de un grupo de activos repartido por varianza inversa."""
    sub = cov[np.ix_(indices, indices)]
    w = 1 / np.diag(sub)
    w /= w.sum()
    return float(w @ sub @ w)


def biseccion_recursiva(cov: np.ndarray, orden: list) -> np.ndarray:
    """Pesos de HRP dado el orden de las hojas del árbol (López de Prado, 2016)."""
    w = np.ones(cov.shape[0])
    grupos = [list(orden)]
    while grupos:
        grupos = [g[i:j] for g in grupos for i, j in ((0, len(g) // 2), (len(g) // 2, len(g))) if len(g) > 1]
        for a, b in zip(grupos[::2], grupos[1::2]):
            va, vb = _varianza_ivp(cov, a), _varianza_ivp(cov, b)
            alfa = 1 - va / (va + vb)
            w[a] *= alfa
            w[b] *= 1 - alfa
    return w


def orden_hrp(distancia: pd.DataFrame, enlace: str = "single") -> list:
    """Orden de las hojas del árbol.

    Con ``enlace="single"`` se sigue el artículo original: el árbol se construye con la distancia euclídea
    entre las columnas de la matriz de distancias. Con otro enlace (por ejemplo ``"ward"``) se usa la
    distancia directamente, como en el cuaderno 02.
    """
    d = distancia.to_numpy(copy=True)
    np.fill_diagonal(d, 0)
    if enlace == "single":
        arbol = linkage(pdist(d), "single")
    else:
        arbol = linkage(squareform(d, checks=False), enlace)
    return list(leaves_list(arbol))


def pesos_hrp(retornos: pd.DataFrame, distancia: pd.DataFrame | None = None, enlace: str = "single") -> pd.Series:
    """Hierarchical Risk Parity. Por defecto, la versión original con la distancia de correlación."""
    if distancia is None:
        distancia = distancia_correlacion(retornos.corr())
    distancia = distancia.loc[retornos.columns, retornos.columns]
    w = biseccion_recursiva(retornos.cov().to_numpy(), orden_hrp(distancia, enlace))
    return pd.Series(w, index=retornos.columns)


# --- Evaluación fuera de muestra --------------------------------------------------------------------

def rendimientos_mantener(precios: pd.DataFrame, pesos: pd.Series) -> pd.Series:
    """Rendimientos diarios de comprar la cartera el primer día de ``precios`` y mantenerla sin rebalancear."""
    relativo = precios[pesos.index] / precios[pesos.index].iloc[0]
    valor = (relativo * pesos).sum(axis=1)
    return valor.pct_change().iloc[1:]


def backtest_mensual(ohlc, fechas, tickers, estrategias: dict, anios: int = 2,
                     cobertura_minima: float = 0.9) -> tuple[pd.DataFrame, dict]:
    """Rebalanceo mensual sin información futura.

    En cada fin de mes se calculan los pesos de cada estrategia con los ``anios`` años anteriores (hasta ese
    cierre incluido); la cartera se compra a ese cierre y se mantiene hasta el fin de mes siguiente.
    ``estrategias`` es un diccionario nombre -> función(panel de la ventana) -> pesos.
    Devuelve los rendimientos diarios y, para cada estrategia, los pesos de cada mes.
    """
    tickers = list(tickers)
    tramos = {nombre: [] for nombre in estrategias}
    pesos = {nombre: {} for nombre in estrategias}
    for inicio, fin in zip(fechas[:-1], fechas[1:]):
        panel = preparar(ohlc, inicio_ventana(inicio, anios), inicio, tickers, cobertura_minima)
        for nombre, estrategia in estrategias.items():
            w = estrategia(panel)
            pesos[nombre][inicio] = w
            tramos[nombre].append(rendimientos_mantener(cierres(ohlc, w.index, inicio, fin), w))
    rendimientos = pd.DataFrame({nombre: pd.concat(partes) for nombre, partes in tramos.items()})
    return rendimientos, {nombre: pd.DataFrame(p).T.fillna(0) for nombre, p in pesos.items()}


def carteras_al_azar(ohlc, fechas, tickers, n: int = 500, anios: int = 2, cobertura_minima: float = 0.9,
                     semilla: int = 0) -> pd.DataFrame:
    """Rendimientos diarios de ``n`` carteras con pesos al azar (Dirichlet uniforme), rebalanceadas cada mes.

    Sirven de referencia: una estrategia solo aporta algo si se sale del rango de lo que da el azar con los
    mismos activos.
    """
    rng = np.random.default_rng(semilla)
    tramos = []
    for inicio, fin in zip(fechas[:-1], fechas[1:]):
        disponibles = preparar(ohlc, inicio_ventana(inicio, anios), inicio, tickers, cobertura_minima).tickers
        precios = cierres(ohlc, disponibles, inicio, fin)
        relativo = (precios / precios.iloc[0]).to_numpy()
        w = rng.dirichlet(np.ones(len(disponibles)), size=n)
        valor = pd.DataFrame(relativo @ w.T, index=precios.index)
        tramos.append(valor.pct_change().iloc[1:])
    return pd.concat(tramos)


def metricas_carteras(rendimientos: pd.DataFrame, referencia: str | None = None, n_peores: int = 10) -> pd.DataFrame:
    """Rentabilidad, volatilidad anualizada, máxima caída, peor día y pérdida media en los peores días del mercado."""
    valor = (1 + rendimientos).cumprod()
    metricas = pd.DataFrame({
        "rentabilidad": valor.iloc[-1] - 1,
        "volatilidad": rendimientos.std() * np.sqrt(252),
        "max_drawdown": (valor / valor.cummax() - 1).min(),
        "peor_dia": rendimientos.min(),
    })
    if referencia is not None:
        peores = rendimientos[referencia].nsmallest(n_peores).index
        metricas["peores_dias_mercado"] = rendimientos.loc[peores].mean()
    return metricas


def diversificacion(pesos: pd.DataFrame) -> pd.Series:
    """Número efectivo de activos (1 / suma de pesos al cuadrado) y peso máximo, en media de los meses."""
    return pd.Series({"n_efectivo": (1 / (pesos ** 2).sum(axis=1)).mean(), "peso_maximo": pesos.max(axis=1).mean()})


def rotacion(pesos: pd.DataFrame, ohlc, fechas) -> float:
    """Proporción media de la cartera que se compra y vende en cada rebalanceo."""
    cambios = []
    for anterior, actual, siguiente in zip(fechas[:-2], fechas[1:-1], fechas[2:]):
        w = pesos.loc[anterior]
        w = w[w > 0]
        precios = cierres(ohlc, w.index, anterior, actual)
        deriva = w * precios.iloc[-1] / precios.iloc[0]
        deriva = (deriva / deriva.sum()).reindex(pesos.columns, fill_value=0)
        cambios.append((pesos.loc[actual] - deriva).abs().sum() / 2)
    return float(np.mean(cambios))
