"""Comprueba que los cuadernos se pueden publicar.

Falla si algún cuaderno:
  - muestra tablas o series de precios (columnas Open/High/Low/Close/Volume, filas con fecha y valores),
  - contiene rutas personales, salidas de error, widgets o instalaciones con pip,
  - conserva metadatos de Colab o marcas de tiempo de ejecución.

Solo usa la biblioteca estándar, para poder ejecutarse antes de instalar nada.
Uso (desde la raíz del proyecto):  python scripts/comprobar_cuadernos.py
"""

import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

COLUMNAS_PRECIO = re.compile(r"\b(Open|High|Low|Close|Adj Close|Volume)\b")
FILA_SERIE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}(\s+[-+]?\d+(\.\d+)?){2,}", re.MULTILINE)
INDICE_FECHA = re.compile(r"^\s*Date\s*$", re.MULTILINE)
RUTAS = re.compile(r"[A-Za-z]:\\Users|/Users/[A-Za-z]|/home/[a-z]|/content/[d]rive|My[D]rive|/roo[t]/")
METADATOS_PROHIBIDOS = {"colab", "widgets", "accelerator", "gpuClass"}
METADATOS_CELDA_PROHIBIDOS = {"colab", "executionInfo", "outputId", "execution", "id"}


def texto_salida(salida: dict) -> str:
    if salida.get("output_type") == "stream":
        return "".join(salida.get("text", ""))
    datos = salida.get("data", {})
    return "".join(datos.get("text/plain", "")) + "".join(datos.get("text/html", ""))


def revisar(archivo: Path) -> list[str]:
    nb = json.loads(archivo.read_text(encoding="utf-8"))
    errores = []
    sobrantes = METADATOS_PROHIBIDOS & set(nb.get("metadata", {}))
    if sobrantes:
        errores.append(f"metadatos del cuaderno no permitidos: {', '.join(sorted(sobrantes))}")

    for n, celda in enumerate(nb.get("cells", []), start=1):
        lugar = f"celda {n}"
        sobrantes = METADATOS_CELDA_PROHIBIDOS & set(celda.get("metadata", {}))
        if sobrantes:
            errores.append(f"{lugar}: metadatos no permitidos ({', '.join(sorted(sobrantes))})")
        fuente = "".join(celda.get("source", ""))
        if RUTAS.search(fuente):
            errores.append(f"{lugar}: ruta personal en el texto o el código")
        if celda.get("cell_type") == "code" and re.search(r"^\s*[!%]\s*pip\b", fuente, re.MULTILINE):
            errores.append(f"{lugar}: instalación con pip dentro del cuaderno")

        for salida in celda.get("outputs", []):
            tipo = salida.get("output_type")
            if tipo == "error":
                errores.append(f"{lugar}: salida de error")
                continue
            if any("widget" in clave for clave in salida.get("data", {})):
                errores.append(f"{lugar}: salida de widget")
            texto = texto_salida(salida)
            if RUTAS.search(texto):
                errores.append(f"{lugar}: ruta personal en una salida")
            if FILA_SERIE.search(texto) or INDICE_FECHA.search(texto):
                errores.append(f"{lugar}: la salida parece una serie de precios (fechas con valores)")
            if len(set(COLUMNAS_PRECIO.findall(texto))) >= 2:
                errores.append(f"{lugar}: la salida parece una tabla de precios (columnas OHLC)")
    return errores


def main() -> int:
    cuadernos = sorted((RAIZ / "notebooks").glob("*.ipynb"))
    total = 0
    for archivo in cuadernos:
        errores = revisar(archivo)
        total += len(errores)
        for error in errores:
            print(f"ERROR {archivo.relative_to(RAIZ).as_posix()}: {error}")
    if total:
        print(f"\n{total} problema(s). Los metadatos se limpian con 'python scripts/ejecutar_cuadernos.py --limpiar'.")
        return 1
    print(f"Cuadernos correctos ({len(cuadernos)} revisados).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
