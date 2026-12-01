"""Descarga de Yahoo Finance los precios diarios del proyecto y los guarda en data/precios.csv.gz.

Los precios son para uso personal: la carpeta data/ está excluida del repositorio (.gitignore) y
este script no muestra ningún precio por pantalla, solo un resumen de lo descargado.

Uso (desde la raíz del proyecto):
    python scripts/descargar_datos.py           # descarga si no existe la copia local
    python scripts/descargar_datos.py --forzar  # vuelve a descargar y sustituye la copia local
"""

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from clustering_financiero.configuracion import cargar_config, ruta, tickers_universo  # noqa: E402
from clustering_financiero.datos import descargar_precios  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forzar", action="store_true", help="vuelve a descargar aunque exista la copia local")
    args = parser.parse_args()

    cfg = cargar_config()
    archivo = ruta(cfg["datos"]["archivo"])
    nombre = archivo.relative_to(RAIZ).as_posix()
    if archivo.is_file() and not args.forzar:
        print(f"Ya existe {nombre}. Para volver a descargar: --forzar.")
        return

    print(f"Descargando de Yahoo Finance ({cfg['periodo']['inicio_estudio']} a {cfg['periodo']['fin_datos']})...")
    largo = descargar_precios(archivo=archivo)

    pedidos = tickers_universo(incluir_referencia=True)
    recibidos = set(largo["Ticker"].unique())
    faltan = [t for t in pedidos if t not in recibidos]
    print(f"Guardado en {nombre}: {len(recibidos)} de {len(pedidos)} activos, "
          f"del {largo['Date'].min():%d/%m/%Y} al {largo['Date'].max():%d/%m/%Y}.")
    if faltan:
        print("Sin datos en Yahoo:", ", ".join(faltan))
    print("Datos para uso personal: data/ está excluida del repositorio y no se publica.")


if __name__ == "__main__":
    main()
