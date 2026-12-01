"""Ejecuta los cuadernos de arriba abajo y los deja limpios para publicarlos.

Cada cuaderno se ejecuta en un núcleo nuevo, en orden, de modo que las salidas guardadas
corresponden siempre a una ejecución completa. Después se eliminan los metadatos que no deben
publicarse (marcas de tiempo de ejecución, metadatos de Colab o de widgets).

Uso (desde la raíz del proyecto, con requirements-dev.txt instalado):
    python scripts/ejecutar_cuadernos.py            # ejecuta y limpia todos los cuadernos
    python scripts/ejecutar_cuadernos.py --limpiar  # solo limpia los metadatos, sin ejecutar

La primera ejecución descarga los precios en data/ si todavía no existen.
"""

import argparse
from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "notebooks"
METADATOS_CUADERNO = ("kernelspec", "language_info")


def limpiar(nb) -> None:
    """Deja solo los metadatos necesarios para abrir el cuaderno."""
    nb.metadata = {k: v for k, v in nb.metadata.items() if k in METADATOS_CUADERNO}
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    for celda in nb.cells:
        celda.metadata = {}
        for salida in celda.get("outputs", []):
            if "metadata" in salida:
                salida["metadata"] = {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limpiar", action="store_true", help="solo limpia los metadatos, sin ejecutar")
    args = parser.parse_args()

    for archivo in sorted(CARPETA.glob("*.ipynb")):
        nb = nbformat.read(archivo, as_version=4)
        if not args.limpiar:
            from nbconvert.preprocessors import ExecutePreprocessor

            print(f"Ejecutando {archivo.name}...")
            ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(CARPETA)}}
            )
        limpiar(nb)
        nbformat.write(nb, archivo)
        print(f"Listo: {archivo.name}")


if __name__ == "__main__":
    main()
