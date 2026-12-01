# Datos

Esta carpeta está vacía en el repositorio a propósito: **los precios no se publican**.

## Fuente

Precios diarios (apertura, máximo, mínimo, cierre y volumen) de **Yahoo Finance**, descargados con la librería
[`yfinance`](https://github.com/ranaroussi/yfinance) con `auto_adjust=True` (precios ajustados por dividendos y
splits). Se descargan los 279 activos de [`config/universo.csv`](../config/universo.csv) y el S&P 500 (SPY),
que se usa como referencia del mercado, desde el 27 de noviembre de 2023 hasta el 30 de noviembre de 2026
(fechas en [`config/config.yaml`](../config/config.yaml)).

## Por qué no se publican

- Los datos pertenecen a Yahoo y a sus proveedores. Las condiciones de uso de Yahoo no permiten redistribuirlos
  y limitan su uso al ámbito personal.
- `yfinance` no está afiliada a Yahoo ni cuenta con su aprobación: es una herramienta de código abierto
  pensada para investigación y docencia, y su propia documentación remite a las condiciones de Yahoo.

Por eso el repositorio solo contiene el código, las figuras y la composición de los grupos, y los cuadernos no
muestran precios. La carpeta `data/` está excluida en [`.gitignore`](../.gitignore) (salvo este archivo) y la
comprobación de seguridad del repositorio impide subir aquí cualquier otro archivo.

## Cómo obtenerlos

Desde la raíz del proyecto:

```bash
python scripts/descargar_datos.py
```

Se crea `data/precios.csv.gz`, en formato largo (una fila por día y activo, con las columnas `Date`, `Ticker`,
`Open`, `High`, `Low`, `Close` y `Volume`). Los cuadernos también lo descargan automáticamente la primera vez
si no existe. Quien descargue los datos es responsable de respetar las condiciones de uso de Yahoo.

## Diferencias entre descargas

- **Revisiones.** Yahoo reajusta las series históricas (por ejemplo, al repartir dividendos o dividir
  acciones), de modo que una descarga posterior puede dar valores ligeramente distintos.
- **Retiradas.** Los tickers que dejan de cotizar o cambian de nombre dejan de devolver datos. Los cambios de
  ticker conocidos están anotados en `config/universo.csv`; si un activo no tiene datos, los cuadernos lo
  indican y continúan sin él.
- **Preparación.** Los cuadernos usan solo los días de lunes a viernes (el fin de semana de las
  criptomonedas queda recogido en el lunes), descartan los activos con precio en menos del 90 % de las
  sesiones y rellenan los huecos puntuales con el último precio disponible.
