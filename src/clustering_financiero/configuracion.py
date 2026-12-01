"""Lectura de la configuración del proyecto y localización de sus carpetas."""

from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml


def raiz_proyecto() -> Path:
    """Devuelve la carpeta raíz del proyecto (la que contiene config/config.yaml y pyproject.toml)."""
    candidatos = [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for carpeta in candidatos:
        if (carpeta / "config" / "config.yaml").is_file() and (carpeta / "pyproject.toml").is_file():
            return carpeta
    raise FileNotFoundError("No se encuentra la carpeta del proyecto (config/config.yaml).")


def ruta(relativa: str) -> Path:
    """Ruta absoluta de un archivo o carpeta del proyecto."""
    return raiz_proyecto() / relativa


@lru_cache(maxsize=1)
def cargar_config() -> dict:
    """Lee config/config.yaml."""
    with open(ruta("config/config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def cargar_universo(incluir_referencia: bool = False) -> pd.DataFrame:
    """Lee config/universo.csv: un activo por fila, con su tipo y el motivo de cada cambio de ticker."""
    universo = pd.read_csv(ruta("config/universo.csv"), dtype=str, keep_default_na=False)
    if not incluir_referencia:
        universo = universo[universo["tipo"] != "referencia"]
    return universo.reset_index(drop=True)


def tickers_universo(incluir_referencia: bool = False) -> list[str]:
    """Lista de tickers en el orden de config/universo.csv."""
    return cargar_universo(incluir_referencia)["ticker"].tolist()
