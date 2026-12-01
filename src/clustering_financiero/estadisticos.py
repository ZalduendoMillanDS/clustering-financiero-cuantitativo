"""Los ocho estadísticos que describen el comportamiento de cada activo."""

import pandas as pd

from .datos import Panel

VARIABLES = ["ret_total", "ret_mean", "ret_vol", "ret_skew", "ret_kurt", "drawdown", "hl_ratio", "atr"]

NOMBRES_VARIABLES = {
    "ret_total": "Retorno total", "ret_mean": "Retorno medio", "ret_vol": "Volatilidad",
    "ret_skew": "Asimetría", "ret_kurt": "Curtosis", "drawdown": "Máx. drawdown",
    "hl_ratio": "Ratio máx-mín", "atr": "ATR",
}


def calcular_estadisticos(panel: Panel) -> pd.DataFrame:
    """Calcula, para cada activo de la ventana:

    - ret_total: retorno acumulado entre el primer y el último cierre.
    - ret_mean, ret_vol, ret_skew, ret_kurt: media, desviación típica, asimetría y curtosis (exceso)
      de los retornos logarítmicos diarios.
    - drawdown: mayor caída desde un máximo previo.
    - hl_ratio: media de máximo / mínimo de cada día.
    - atr: media del rango verdadero dividido entre el cierre anterior (incluye los huecos de apertura
      y es comparable entre activos de precios distintos).
    """
    close, retornos = panel.close, panel.retornos
    estadisticos = pd.DataFrame({
        "ret_total": close.iloc[-1] / close.iloc[0] - 1,
        "ret_mean": retornos.mean(),
        "ret_vol": retornos.std(),
        "ret_skew": retornos.skew(),
        "ret_kurt": retornos.kurt(),
        "drawdown": (close / close.cummax() - 1).min(),
        "hl_ratio": (panel.high / panel.low).mean(),
        "atr": panel.rango_verdadero.mean(),
    })
    estadisticos.index.name = "ticker"
    return estadisticos[VARIABLES]
