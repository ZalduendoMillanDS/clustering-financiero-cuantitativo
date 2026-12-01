"""Estilo común de los gráficos y guardado de figuras para el README."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from .configuracion import cargar_config, ruta

TINTA, TINTA_2, REJILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AZUL, ROJO, GRIS = "#257de0", "#ec4647", "#d4d4d4"
# Paleta categórica en orden fijo (validada para daltonismo en pares adyacentes: líneas y barras)
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
DIVERGENTE = LinearSegmentedColormap.from_list("divergente", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c93334"])
SECUENCIAL = LinearSegmentedColormap.from_list("secuencial", ["#f7f7f7", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def aplicar_estilo() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
        "axes.edgecolor": EJE, "axes.labelcolor": TINTA_2, "axes.titlecolor": TINTA,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TINTA_2, "ytick.color": TINTA_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def pct(x: float, dec: int = 1) -> str:
    """Porcentaje con coma decimal: 0,153 -> '15,3 %'."""
    return f"{x * 100:.{dec}f} %".replace(".", ",")


def num(x: float, dec: int = 2) -> str:
    """Número con coma decimal."""
    return f"{x:.{dec}f}".replace(".", ",")


def eje_pct(ax, eje: str = "y", dec: int = 0) -> None:
    """Formatea un eje como porcentaje con coma decimal."""
    formato = FuncFormatter(lambda v, _: pct(v, dec))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(formato)


def eje_num(ax, eje: str = "y", dec: int = 2) -> None:
    """Formatea un eje con coma decimal, sin ceros finales."""
    formato = FuncFormatter(lambda v, _: f"{v:.{dec}f}".rstrip("0").rstrip(".").replace(".", ","))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(formato)


def titulo_figura(fig, texto: str) -> None:
    fig.suptitle(texto, x=0.01, ha="left", fontweight="bold", color=TINTA)


def guardar(fig, nombre: str):
    """Guarda la figura en docs/figuras/<nombre>.png para mostrarla en el README."""
    carpeta = ruta(cargar_config()["figuras"]["carpeta"])
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / f"{nombre}.png"
    fig.savefig(destino, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    return destino


def mostrar(fig, nombre: str | None = None) -> None:
    """Guarda la figura (si tiene nombre) y la muestra."""
    if nombre:
        guardar(fig, nombre)
    plt.show()
