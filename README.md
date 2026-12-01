# Clustering financiero cuantitativo

**Clasificación no supervisada de 279 activos financieros según su comportamiento, su dependencia y su riesgo.**

Acciones, ETF y criptomonedas agrupados con datos diarios de Yahoo Finance: qué activos se comportan
igual, cuáles **caen juntos** y si esas agrupaciones sirven para algo **fuera de muestra**.

[![Tests](https://github.com/ZalduendoMillanDS/clustering-financiero-cuantitativo/actions/workflows/tests.yml/badge.svg)](https://github.com/ZalduendoMillanDS/clustering-financiero-cuantitativo/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Código: MIT](https://img.shields.io/badge/c%C3%B3digo-MIT-green)](LICENSE)
[![Textos y figuras: CC BY-NC 4.0](https://img.shields.io/badge/textos%20y%20figuras-CC%20BY--NC%204.0-lightgrey)](LICENCIA-CONTENIDO.md)

---

## En resumen

- **Cinco perfiles de comportamiento.** KMeans++ sobre ocho estadísticos de rentabilidad y riesgo separa los
  activos en **crecimiento eficiente, especulativo, desplome puntual, defensivo y rezagado**. DBSCAN marca 28
  activos atípicos (10 %), todos en los grupos de mayor riesgo.
- **La correlación agrupa por sectores, no por nivel de riesgo.** Sin recibir ninguna información sectorial, el
  clustering jerárquico de las correlaciones recupera tecnología, banca, energía, farmacéuticas, criptomonedas o
  metales preciosos, y apenas se parece a los perfiles.
- **Los activos caen juntos más de lo que suben juntos.** Con una cópula empírica, en el **79 %** de los casi
  39.000 pares de activos las caídas conjuntas superan a las que implicaría su correlación: diversificar solo
  con correlaciones **sobreestima la protección** en los días malos.
- **La clasificación es estable mes a mes, pero no se puede reestimar a ciegas.** Con ventanas rodantes, el
  modelo del estudio mueve de grupo a entre el 4 % y el 11 % de los activos cada mes; reestimarlo cada mes acaba
  rompiendo los cinco perfiles por culpa de unos pocos activos extremos.
- **Aplicado a carteras, el clustering reduce el riesgo, pero no más que una regla simple.** Con *Hierarchical
  Risk Parity*, la volatilidad fuera de muestra baja del 12,9 % de 1/N al 9,7–10,0 %, prácticamente lo mismo
  que con la varianza inversa (10,1 %), que no usa el árbol. Que todas las carteras batan al S&P 500 en este año
  se debe al universo de activos, no a los métodos.

> Análisis con fines educativos y de investigación. **No es una recomendación de inversión.**

| Cuaderno | Contenido |
|---|---|
| [01 · Clustering de activos](notebooks/01_analisis_clustering.ipynb) | Perfiles de comportamiento: ocho estadísticos, KMeans++ y DBSCAN (27/11/2023 – 27/11/2025) |
| [02 · Correlación y caídas conjuntas](notebooks/02_correlacion_y_caidas_conjuntas.ipynb) | Agrupación por correlación y por dependencia en las caídas (cópula empírica) |
| [03 · Ventanas rodantes](notebooks/03_ventanas_rodantes.ipynb) | Clasificación mes a mes con estadísticos rodantes y prueba fuera de muestra (12/2025 – 11/2026) |
| [04 · Hierarchical Risk Parity](notebooks/04_hierarchical_risk_parity.ipynb) | El clustering jerárquico aplicado a la construcción de carteras, evaluado fuera de muestra frente a sus referencias |

---

## 1. Cinco perfiles de comportamiento

De cada activo se calculan **ocho estadísticos** de sus dos años de cotizaciones diarias: retorno total, retorno
medio, volatilidad, asimetría, curtosis, máximo drawdown, ratio máximo-mínimo y ATR (rango verdadero medio,
en porcentaje del precio). No son independientes entre sí: la volatilidad, el ratio máximo-mínimo y la ATR miden
casi lo mismo, por lo que el **riesgo diario pesa más que el resto** en la agrupación.

![Correlación entre los ocho estadísticos](docs/figuras/01_correlacion_estadisticos.png)

Tres de las cuatro métricas de evaluación apuntan a **k = 5**: el codo de la inercia, el máximo de
Calinski-Harabasz y el mínimo de Davies-Bouldin. La silueta prefiere dos o tres grupos, demasiado pocos para
distinguir comportamientos.

![Métricas de evaluación de KMeans++ según el número de clusters](docs/figuras/01_metricas_k.png)

Cada grupo tiene un perfil claro de rentabilidad y riesgo (colores: desviaciones respecto a la media de todos
los activos):

![Perfil medio de cada cluster](docs/figuras/01_perfiles.png)

| Grupo | Activos | Perfil | Ejemplos |
|---|---:|---|---|
| **0 · Crecimiento eficiente** | 50 | El mayor retorno (142 %) con volatilidad moderada: el riesgo mejor compensado | NVIDIA, Broadcom, AMD, TSMC, Goldman Sachs, Santander, mineras de oro, Bitcoin |
| **1 · Especulativo** | 19 | La mayor volatilidad (5,1 % diaria) y caídas del 65 %, con un retorno (47 %) que no las compensa | Casi todas las criptomonedas, Affirm, ARM, Moderna, Tesla |
| **2 · Desplome puntual** | 7 | Una caída de entre el 31 % y el 44 % en una sola sesión, normalmente tras publicar resultados | Align, Centene, Dollar General, Dexcom, Fiserv |
| **3 · Defensivo** | 134 | La menor volatilidad (1,4 %) y el menor drawdown (-21 %): preservación de capital | Apple, Microsoft, Amazon, JPMorgan, Visa, Coca-Cola, utilities, oro (GLD) |
| **4 · Rezagado** | 69 | Retorno prácticamente nulo (-3 %), colas gruesas y un drawdown del 46 % | UnitedHealth, Merck, Nike, Salesforce, PayPal, ConocoPhillips |

![Activos por cluster](docs/figuras/01_activos_por_cluster.png)

<details>
<summary><b>Lista completa de activos de cada grupo</b></summary>

- **0 · Crecimiento eficiente (50):** AMAT, AMD, AVGO, B, BBVA, BNB-USD, BNY, BTC-USD, C, CAT, CFG, CIEN, COPX,
  CRWD, DAL, DASH, DB, DKS, DOCU, ERIC, GDX, GDXJ, GE, GOOG, GOOGL, GS, HCA, IDXX, ISRG, KEY, KLAC, LLY, LRCX, META,
  MS, MU, NEM, NET, NOK, NVDA, ORCL, RCL, SAN, SPOT, TEVA, TSM, UAL, UBER, WFC, WYNN
- **1 · Especulativo (19):** AAVE-USD, ADA-USD, AFRM, ARM, ATOM-USD, AVAX-USD, DOGE-USD, DOT-USD, ETC-USD, ETH-USD,
  LINK-USD, LTC-USD, LYFT, MRNA, SOL-USD, TSLA, UNI7083-USD, XLM-USD, XRP-USD
- **2 · Desplome puntual (7):** ALGN, CNC, DG, DXCM, EW, FISV, TTD
- **3 · Defensivo (134):** AAPL, ABBV, ABT, ADI, ADP, AEE, AEP, AFL, ALL, AMGN, AMT, AMZN, AON, APD, AWK, AZN, AZO,
  BAC, BHP, BKNG, BKR, BLK, BMO, BMY, BNS, BP, BRK-B, BSX, CB, CMS, COST, CSCO, CVX, D, DBA, DE, DGX, DIS, DUK, E,
  ECL, ED, ENB, EOG, EQIX, EQNR, ES, EXC, FE, FITB, GD, GILD, GLD, GSK, HBAN, HD, HON, HSBC, HST, IBM, ING, INTU,
  ITW, JNJ, JPM, KMI, KO, LIN, LMT, LNT, LOW, MA, MAR, MCD, MCO, MDLZ, MDT, MDY, MET, MO, MRSH, MSFT, MTB, NEE,
  NTRS, NVS, ORLY, PEG, PEP, PFE, PG, PGR, PLD, PM, PNC, PPL, PPLT, PRU, PSA, RF, RHHBY, RIO, ROP, ROST, RTX, RY,
  SCHW, SHEL, SHW, SLV, SNY, SO, SPGI, STT, SYK, SYY, TD, TJX, TMO, TROW, TRV, TSCO, TTE, UBS, USB, USO, V, VZ, WEC,
  WM, WMT, XME, XOM, ZM
- **4 · Rezagado (69):** AAL, AAP, ABNB, ACN, ADBE, AES, ASML, BBY, BDX, BEN, BIIB, BIO, BMRN, BNTX, CARR, CE, CHTR,
  CI, CMCSA, COP, CRM, CROX, CVS, DDOG, DHI, DVN, ELV, ETSY, FCX, FDX, FIVE, HAL, ILMN, KMB, KMX, LUV, LVS, MPC,
  MRK, NKE, NOW, NXPI, OKTA, OXY, PANW, PATH, PINS, PSX, PYPL, QCOM, REGN, RVTY, SBUX, SLB, SNAP, SNOW, STM, TGT,
  TXN, ULTA, UNG, UNH, UPS, VALE, VLO, VRTX, XYZ, ZBH, ZTS

</details>

### Activos atípicos

**DBSCAN** (ε = 1,5) identifica **28 activos de comportamiento atípico (10 %)**, todos en los grupos
especulativo, desplome puntual y rezagado; ninguno en los grupos defensivo o de crecimiento eficiente. Como la
ATR se mide en porcentaje del precio, un precio muy alto no basta para que un activo sea atípico: el Bitcoin,
por ejemplo, no lo es. El mapa PCA resalta cada grupo sobre el resto:

![Mapa PCA de los grupos y los atípicos](docs/figuras/01_mapa_pca.png)

![Atípicos por cluster](docs/figuras/01_atipicos_por_cluster.png)

---

## 2. Qué activos se mueven y caen juntos

Los perfiles agrupan los activos por **cuánto** se mueven. Para diversificar importa otra cosa: **si se mueven
juntos** y, sobre todo, **si caen juntos**. Aquí se agrupan con dos medidas de dependencia:

- **Correlación** de los retornos diarios, transformada en la distancia $\sqrt{(1-\rho)/2}$ y agrupada con un
  clustering jerárquico (Ward, 10 grupos): el enfoque habitual en la industria, base del *Hierarchical Risk Parity*.
- **Caídas conjuntas**, con la **cópula empírica**: la probabilidad de que dos activos tengan a la vez uno de
  sus peores días (su peor 10 %). Si fueran independientes valdría 0,10; si cayeran siempre juntos, 1.

La matriz de correlaciones ordenada por el dendrograma muestra bloques que corresponden a **sectores y factores
económicos**:

![Matriz de correlaciones ordenada por grupos](docs/figuras/02_correlacion_ordenada.png)

Estos grupos apenas se parecen a los perfiles del apartado 1 (índice de Rand ajustado de 0,09): **los perfiles
ordenan los activos por nivel de riesgo y la correlación, por lo que los mueve**. Son clasificaciones
complementarias.

![Grupos por correlación frente a perfiles](docs/figuras/02_correlacion_vs_perfiles.png)

### El resultado central: la correlación subestima las caídas conjuntas

Sobre los 38.781 pares de activos, la probabilidad media de **caer juntos** (0,228) supera a la de **subir
juntos** (0,198) y a la que implicaría una relación normal con la misma correlación (0,186). Las caídas
conjuntas superan a las de la normal en el **79 % de los pares**, de media un 23 % por encima, mientras que las
subidas conjuntas apenas se separan de ella. El patrón se repite en todos los niveles de correlación: **la
dependencia entre activos se refuerza en los días malos**, justo cuando la diversificación más importa.

![Caídas y subidas conjuntas según la correlación](docs/figuras/02_caidas_vs_correlacion.png)

Frente al S&P 500, las **acciones** caen con el mercado bastante más de lo que suben con él (0,34 frente a 0,27
de media), mientras que las **criptomonedas** son prácticamente simétricas (0,26 frente a 0,27):

![Caídas y subidas conjuntas con el S&P 500](docs/figuras/02_caidas_con_el_mercado.png)

Agrupar por caídas conjuntas en lugar de por correlación reorganiza parte de los bloques (índice de Rand
ajustado de 0,47): **la tecnología se divide** en semiconductores por un lado y software y grandes tecnológicas
por otro, **las utilities forman su propio grupo** y **la banca europea cae junto con los metales y la
minería**.

![Grupos por correlación frente a grupos por caídas conjuntas](docs/figuras/02_correlacion_vs_caidas.png)

---

## 3. Mes a mes y fuera de muestra

El análisis del apartado 1 es una fotografía de dos años. Aquí se repite **cada fin de mes**, de noviembre de 2025 a
noviembre de 2026, recalculando los estadísticos con los **dos años anteriores** y sin usar información futura.
Se comparan dos enfoques: el **congelado**, que aplica el modelo del estudio a los datos de cada mes, y el
**adaptativo**, que reestima el escalado y KMeans cada mes.

![Tamaño de cada grupo cada fin de mes](docs/figuras/03_tamano_grupos.png)

El **modelo congelado es estable**: cada mes cambia de grupo entre el 4 % y el 11 % de los activos. El
**adaptativo** reproduce los cinco perfiles durante los primeros meses, pero **se rompe en la segunda mitad de
2026**: Micron (+595 % en dos años) y Moderna (+473 %) se alejan tanto del resto que KMeans les dedica grupos
casi propios y redistribuye a todos los demás. Es una limitación conocida de KMeans con variables de colas
gruesas, que una única fotografía no permitía ver.

![Estabilidad de la clasificación mes a mes](docs/figuras/03_estabilidad.png)

En un año, el **27 %** de los activos cambia de grupo según el modelo congelado. Los grupos más estables son el
especulativo (89 % de sus activos sigue en él) y el defensivo (84 %):

![Migraciones entre grupos en un año](docs/figuras/03_migraciones.png)

### ¿Anticipa la clasificación el riesgo?

Sí, pero no mejor que la regla más simple. Fuera de muestra, el grupo defensivo sigue siendo el menos volátil
en el mes siguiente y el especulativo, el más volátil. Sin embargo, los cinco perfiles explican el **35 %** de
las diferencias de volatilidad del mes siguiente, frente al **42 %** de cinco quintiles de volatilidad pasada:
la volatilidad es muy persistente, y una sola variable bien elegida la anticipa mejor que una combinación de
ocho.

![Riesgo del mes siguiente según el grupo](docs/figuras/03_riesgo_siguiente_mes.png)

---

## 4. Aplicación: Hierarchical Risk Parity

La aplicación más extendida del clustering jerárquico en la gestión de carteras es el **Hierarchical Risk
Parity** (HRP), de López de Prado (2016). Reparte el capital en tres pasos:

1. **Árbol.** Clustering jerárquico de los activos por correlación, como en el apartado 2.
2. **Reordenación.** Los activos se ordenan según las hojas del árbol, de modo que los parecidos quedan juntos.
3. **Bisección recursiva.** La lista se divide en dos mitades, cada una recibe un peso inversamente proporcional
   a su varianza, y el proceso se repite dentro de cada mitad hasta llegar a los activos.

Así, cada activo solo compite por el peso con activos parecidos, sin invertir la matriz de covarianzas (lo que
vuelve inestables las carteras de Markowitz) y sin estimar rentabilidades. HRP no promete más rentabilidad,
sino **menos riesgo fuera de muestra**, y así se evalúa aquí.

Se prueban tres versiones: la **original**, la de **Ward con correlación** (el árbol del apartado 2) y la de
**Ward con caídas conjuntas**, en la línea de Lohre, Rother y Schäfer (2020). Se comparan con las referencias
de la literatura:

- **1/N**, que según DeMiguel, Garlappi y Uppal (2009) es muy difícil de batir fuera de muestra.
- **Volatilidad inversa** y **varianza inversa**. La varianza inversa es exactamente lo que HRP aplica dentro de
  cada rama, así que la diferencia entre ambas mide lo que aporta el árbol.
- **Mínima varianza** sin ventas en corto, con la covarianza encogida de Ledoit y Wolf.
- **500 carteras con pesos al azar** sobre los mismos activos.

Cada fin de mes, de noviembre de 2025 a noviembre de 2026, los pesos se calculan con los dos años anteriores,
la cartera se compra a ese cierre y se mantiene hasta el mes siguiente, sin costes de transacción. Los perfiles
del apartado 1 no se usan para construir carteras: agrupan los activos por su nivel de riesgo, no por cómo se
mueven juntos, que es lo que importa para diversificar.

![Resultados de las carteras fuera de muestra](docs/figuras/04_resultados_carteras.png)

| Cartera | Volatilidad | Máxima caída | 10 peores días del SPY | Rentabilidad | Activos efectivos | Rotación mensual |
|---|---:|---:|---:|---:|---:|---:|
| 1/N | 12,9 % | -9,4 % | -1,67 % | 17,3 % | 279 | 4 % |
| Volatilidad inversa | 10,9 % | -7,6 % | -1,21 % | 18,3 % | 245 | 4 % |
| Varianza inversa | 10,1 % | -6,3 % | -0,87 % | 17,7 % | 185 | 3 % |
| Mínima varianza | **7,6 %** | **-4,8 %** | **-0,44 %** | 19,4 % | 16 | 9 % |
| HRP original | 9,7 % | -5,9 % | -0,82 % | 16,7 % | 135 | 14 % |
| HRP Ward (correlación) | 9,9 % | -6,4 % | -0,86 % | 15,4 % | 140 | 14 % |
| HRP Ward (caídas conjuntas) | 10,0 % | -6,0 % | -0,78 % | 17,7 % | 147 | 16 % |
| Carteras al azar (90 % central) | 12,7 – 13,6 % | -10,4 – -8,5 % | -1,77 – -1,55 % | 12,6 – 21,9 % | | |

*Activos efectivos: número de activos de una cartera equiponderada con la misma concentración (1 / suma de los
pesos al cuadrado).*

- **Todas las carteras que usan el riesgo de los activos reducen la volatilidad** frente a 1/N y frente a
  cualquier cartera al azar: la volatilidad es muy persistente y basta con conocerla para repartir mejor el riesgo.
- **HRP apenas mejora a la varianza inversa**: tiene caídas y volatilidad parecidas (9,7–10,0 % frente a
  10,1 %), pero rota unas cinco veces más. El árbol aporta poco sobre lo que ya hace la volatilidad de cada activo.
- **La mínima varianza es la de menor riesgo**, pero concentra la cartera en unos 16 activos efectivos. HRP queda
  en un punto intermedio entre diversificación y riesgo: ese es su argumento práctico, no la rentabilidad.
- **Construir el árbol con las caídas conjuntas no cambia el resultado** con un año de datos.
- **Ninguna rentabilidad se distingue del azar.**

![Evolución de las carteras fuera de muestra](docs/figuras/04_evolucion_carteras.png)

La diferencia entre HRP y la varianza inversa se ve en dónde ponen el peso. HRP reduce el peso de los bloques
cuyos activos se mueven muy juntos, como la banca de EE. UU. (3,3 % frente al 6,9 %), porque juntos diversifican
poco, y lo traslada a bloques más heterogéneos, como el de calidad (33,5 % frente al 26,1 %). La mínima varianza,
en cambio, pone dos tercios de la cartera en los bloques defensivo y de calidad.

![Peso medio de cada bloque de activos según el método](docs/figuras/04_pesos_por_bloque.png)

El resultado no depende del periodo: con una ventana de un año, que permite evaluar 24 meses (de diciembre de
2024 a noviembre de 2026), el orden de las volatilidades se repite (mínima varianza 9,2 %, HRP 11,7–11,8 %,
varianza inversa 12,1 %, 1/N 15,6 %), y la ventaja de HRP sobre la varianza inversa vuelve a ser de menos de
medio punto.

### ¿Por qué todas las carteras baten al S&P 500?

El S&P 500 subió un 8,4 % en el periodo, menos que cualquiera de las carteras y que todas las carteras al azar.
No es mérito de ningún método, sino del universo y de la forma de ponderar. El S&P 500 pondera por
capitalización, y a las grandes tecnológicas que más pesan en el índice les fue mal en conjunto: de media
perdieron un 1 %. Las carteras de este análisis reparten el peso entre todos los activos, y la acción mediana del
universo subió un 16,6 %; el 63 % de las acciones batió al índice. Es el mismo fenómeno que llevó al S&P 500
equiponderado por delante del índice ponderado por capitalización durante buena parte de 2026. Por eso, las
referencias adecuadas son 1/N y las carteras al azar con los mismos activos, no el S&P 500.

![El universo de activos frente al S&P 500](docs/figuras/04_universo_frente_al_sp500.png)

**En conclusión,** HRP es una forma razonable y estable de repartir el riesgo, en línea con una evidencia
publicada que es mixta, pero en este universo y este año no mejora de forma apreciable a la varianza inversa.
Para conclusiones firmes haría falta un periodo largo, con varios ciclos de mercado, y un universo libre de sesgo
de supervivencia.

<details>
<summary><b>Referencias</b></summary>

- DeMiguel, V., Garlappi, L. y Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the
  1/N portfolio strategy? *Review of Financial Studies*, 22(5).
- Ledoit, O. y Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices.
  *Journal of Multivariate Analysis*, 88(2).
- Lohre, H., Rother, C. y Schäfer, K. A. (2020). Hierarchical risk parity: accounting for tail dependencies in
  multi-asset multi-factor allocations. En *Machine Learning for Asset Management*, Wiley.
- López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of
  Portfolio Management*, 42(4).

</details>

---

## Sobre los datos

Los precios diarios proceden de **Yahoo Finance**, descargados con la librería
[`yfinance`](https://github.com/ranaroussi/yfinance), y **no se incluyen en este repositorio**: las condiciones
de uso de Yahoo no permiten redistribuirlos. Por eso aquí solo se publican el código, las figuras y la
composición de los grupos, y los cuadernos no muestran tablas de precios. Al ejecutarlos, los precios se
descargan en una copia local que Git ignora. Más detalles en [`data/README.md`](data/README.md).

**Por qué los resultados no son reproducibles al 100 %.** Yahoo reajusta sus series históricas y retira los
tickers que dejan de cotizar o cambian de nombre, de modo que una descarga posterior puede dar cifras
ligeramente distintas o no incluir algún activo. Los cambios de ticker conocidos están anotados en
[`config/universo.csv`](config/universo.csv). Las fechas están fijadas en [`config/config.yaml`](config/config.yaml) y las versiones de las librerías en
[`requirements.txt`](requirements.txt), de modo que las diferencias que aparezcan se deberán solo a los datos.

## Cómo ejecutarlo

Requiere Python 3.12.

```bash
git clone https://github.com/ZalduendoMillanDS/clustering-financiero-cuantitativo.git
cd clustering-financiero-cuantitativo
python -m venv .venv
.venv\Scripts\activate          # en macOS o Linux: source .venv/bin/activate
pip install -r requirements.txt jupyterlab
python scripts/descargar_datos.py
jupyter lab notebooks
```

`yfinance` no es una herramienta oficial de Yahoo: quien descargue los datos debe respetar las condiciones de
uso de Yahoo, que los limitan al uso personal. Todas las decisiones metodológicas (fechas, número de grupos,
parámetros de DBSCAN, ventanas) están en `config/config.yaml`. Los tests usan datos simulados y no necesitan
conexión: `pip install -r requirements-dev.txt` y `pytest`.

## Estructura

```
├── config/              config.yaml (decisiones metodológicas) y universo.csv (activos y cambios de ticker)
├── data/                solo README.md; los precios se descargan aquí y no se publican
├── docs/figuras/        figuras de este informe, generadas por los cuadernos
├── notebooks/           cuadernos 01 a 04
├── scripts/             descarga de datos, ejecución de los cuadernos y comprobaciones de seguridad
├── src/clustering_financiero/   datos, estadísticos, perfiles, dependencia, ventanas rodantes, carteras (HRP) y gráficos
└── tests/               pruebas con datos simulados
```

## Licencia y autoría

- **Código:** licencia [MIT](LICENSE).
- **Textos y figuras:** licencia [CC BY-NC 4.0](LICENCIA-CONTENIDO.md) (uso no comercial).
- **Datos de mercado:** no incluidos; pertenecen a Yahoo y a sus proveedores, y se rigen por sus condiciones.

Autor: [**ZalduendoMillanDS**](https://github.com/ZalduendoMillanDS). Adaptación de un trabajo académico propio
sobre clustering de activos financieros.
