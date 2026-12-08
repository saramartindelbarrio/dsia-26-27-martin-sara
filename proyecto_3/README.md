# Meteora — Proyecto III

**Predicción de nubosidad y apoyo a la observación astronómica mediante aprendizaje automático e inteligencia artificial generativa.**

## 1. Descripción y motivación

Proyecto desarrollado en Python cuyo objetivo es ayudar a interpretar las condiciones meteorológicas para la observación del cielo nocturno.

El sistema combina:

- Previsiones meteorológicas obtenidas mediante Open-Meteo.
- Un modelo Random Forest entrenado localmente con scikit-learn para estimar la nubosidad.
- La API de Light Pollution Map como fuente principal para estimar el brillo del cielo, el SQM y la clase Bortle; VIIRS aporta radiancia nocturna como referencia complementaria si la API no está disponible.
- Cálculos astronómicos para determinar la noche astronómica y planificar el calendario de meteoros mediante la altura del radiante. La web muestra también la fase y presencia de la Luna como contexto, pero no las utiliza para calcular la valoración de observación.
- Un modelo generativo NVIDIA Nemotron, mediante API, para producir explicaciones comprensibles de los resultados.

La motivación del proyecto es comprobar si un modelo de aprendizaje automático puede mejorar las previsiones originales de nubosidad y presentar sus resultados de manera útil para una persona interesada en la astronomía.

El Proyecto III amplía la base del Proyecto II y completa Meteora como una solución de extremo a extremo: pipeline reproducible, API FastAPI, aplicación Streamlit y despliegue web.

## 2. Fuentes de datos

### 2.1. Open-Meteo Previous Runs API

Se utiliza para obtener previsiones meteorológicas históricas con distintos horizontes de antelación, de uno a siete días.

Variables de entrada:

- Temperatura a 2 metros.
- Velocidad del viento a 10 metros.
- Precipitación.
- Humedad relativa a 2 metros.
- Punto de rocío a 2 metros.
- Nubosidad prevista por Open-Meteo.
- Horizonte de predicción (`lead_days`).

Documentación: https://open-meteo.com/en/docs/previous-runs-api

Fecha de descarga: 11/11/2026 (Datos -inicio 2024-01-26 --fin 2026-10-31)

### 2.2. Open-Meteo Historical Weather API / ERA5

Se utiliza como referencia histórica de nubosidad (`cloud_cover_actual`) para entrenar y evaluar el modelo.

ERA5 proporciona datos de reanálisis meteorológico. En este proyecto se emplean como referencia para comparar las previsiones, no como observaciones instrumentales directas de cada localidad.

Documentación: https://open-meteo.com/en/docs/historical-weather-api

Fecha de descarga: 11/11/2026 (Datos -inicio 2024-01-26 --fin 2026-10-31)

### 2.3. Open-Meteo Forecast API y Geocoding API

Durante la inferencia operativa se utilizan para:

- Localizar una ciudad o municipio.
- Obtener coordenadas y zona horaria.
- Descargar las previsiones meteorológicas actuales.

Documentación:

- https://open-meteo.com/en/docs
- https://open-meteo.com/en/docs/geocoding-api

### 2.4. Light Pollution Map: fuente principal de contaminación lumínica

Meteora consulta la API **Light Pollution Map** para obtener el brillo artificial del cielo en las coordenadas elegidas. Utiliza la capa `sb_2025` y una consulta puntual (`qt=point`). La API devuelve brillo artificial en mcd/m²; Meteora lo transforma en un SQM estimado y obtiene una clase Bortle aproximada. Estos resultados son estimaciones derivadas de un modelo, no mediciones directas desde el suelo.

La petición requiere la variable `LIGHTPOLLUTIONMAP_API_KEY`. El endpoint utilizado es [`https://www.lightpollutionmap.info/api/queryraster`](https://www.lightpollutionmap.info/api/queryraster). La documentación indica que se debe atribuir la fuente a **Jurij Stare, Light Pollution Map**: [lightpollutionmap.info](https://www.lightpollutionmap.info/).

Si la API no está disponible o se agota su cuota, SQM y Bortle quedan sin evaluar en esa consulta.

### 2.5. VIIRS como fuente complementaria: preparación y cobertura

Como apoyo independiente se mantiene el producto anual **VIIRS Nighttime Lights de 2025**, del Earth Observation Group (EOG). Si Light Pollution Map no responde, la aplicación puede mostrar la radiancia VIIRS disponible para la ubicación. VIIRS no reemplaza la consulta principal: mide radiancia detectada por satélite y no permite obtener directamente el SQM ni la clase Bortle que calcula Light Pollution Map.

Se utiliza un raster local de radiancia nocturna media anual, enmascarado para reducir determinadas fuentes de iluminación no representativas.

**Preparación del raster**

Debido al tamaño del producto original, se ha utilizado **QGIS** para generar un GeoTIFF reducido al área de interés del proyecto.

El procedimiento seguido ha sido:

1. Descargar el raster VIIRS anual de 2025 desde el EOG.
2. Abrir el archivo raster en QGIS.
3. Recortar el raster mediante una extensión geográfica que abarcase España, incluyendo las Islas Canarias y las Islas Baleares.
4. Utilizar los siguientes límites geográficos aproximados:
   - Longitud mínima: -19°.
   - Longitud máxima: 5°.
   - Latitud mínima: 27°.
   - Latitud máxima: 45°.
5. Guardar el raster resultante en formato GeoTIFF, con sistema de coordenadas EPSG:4326, en:

   `data/viirs/espana_viirs.tif`

**Cobertura y limitaciones**

El raster se ha preparado para cubrir España, incluyendo los territorios insulares. Por tanto, esta es la zona de interés para la consulta de contaminación lumínica en la versión actual de Meteora.

El recorte es rectangular y se define mediante coordenadas geográficas, por lo que también puede incluir zonas de países vecinos. La presencia de un valor válido depende de la cobertura del raster y de los píxeles disponibles.

Los valores consultados representan **radiancia nocturna en nW/cm²/sr**. No son predicciones de iluminación futura, ni mediciones directas del brillo del cielo desde el suelo, ni equivalencias automáticas con la escala Bortle.

Para ampliar la cobertura geográfica sería necesario preparar otros recortes o disponer de una fuente de datos alternativa.

Fuente: https://eogdata.mines.edu/products/vnl/

### 2.6. Licencias y condiciones de uso

**Open-Meteo — Datos meteorológicos**

Las previsiones meteorológicas históricas y actuales utilizadas se han obtenido mediante las APIs de Open-Meteo.

Los datos proporcionados por Open-Meteo se distribuyen bajo la licencia **Creative Commons Attribution 4.0 International (CC BY 4.0)**, que permite su reutilización y transformación siempre que se reconozca la fuente y se indiquen las modificaciones realizadas.

- **Fuente:** [Open-Meteo](https://open-meteo.com/)
- **Licencia:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Condiciones oficiales:** [Licencia de Open-Meteo](https://open-meteo.com/en/license)

**Atribución:** Datos meteorológicos proporcionados por [Open-Meteo.com](https://open-meteo.com/).

**Referencia bibliográfica:**

Zippenfenig, P. (2023). *Open-Meteo.com Weather API* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649

Los datos históricos de referencia se han obtenido mediante la Historical Weather API de Open-Meteo, sin realizar descargas directas desde Copernicus Climate Data Store.

**Earth Observation Group (EOG) — VIIRS Nighttime Lights**

Los datos de radiancia nocturna utilizados en Meteora proceden del producto **VIIRS Nighttime Lights (VNL)** del Earth Observation Group (EOG), Payne Institute for Public Policy, Colorado School of Mines.

El EOG incluye VIIRS Nighttime Lights entre los productos distribuidos bajo la licencia **Creative Commons Attribution 4.0 International (CC BY 4.0)**, que permite copiar, modificar y redistribuir los datos siempre que se reconozca su procedencia y se indiquen las modificaciones realizadas.

Para este proyecto se ha utilizado un producto anual de 2025, recortado geográficamente mediante QGIS para generar el archivo `data/viirs/espana_viirs.tif`.

- **Fuente:** [Earth Observation Group — VIIRS Nighttime Lights](https://eogdata.mines.edu/products/vnl/)
- **Licencia:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Documento oficial de licencias:** [EOG Products — Data Access and Licensing](https://eogdata.mines.edu/files/EOG_products_CC_License.pdf)

**Atribución del producto derivado:**

Este producto se ha elaborado utilizando datos VIIRS Nighttime Lights (VNL) producidos por el Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines. El raster original se ha recortado mediante QGIS para su utilización en Meteora.

**Referencia bibliográfica:**

Elvidge, C. D., Baugh, K., Zhizhin, M., Hsu, F. C., & Ghosh, T. (2017). *VIIRS night-time lights*. International Journal of Remote Sensing, 38, 5860–5879.

**Light Pollution Map — API de brillo del cielo**

La documentación de la API no identifica una licencia específica para el servicio de consulta ni para la capa procesada `sb_2025`. Indica que los datos son de uso gratuito, pero el servicio requiere una clave personal y el nivel gratuito permite hasta 1.000 consultas al día. Consulta la [documentación de la API](https://www.lightpollutionmap.info/api-html/doc-rasterquery.html) y la [ayuda sobre origen y atribuciones](https://www.lightpollutionmap.info/help.html).

La ayuda solicita como atribución base **Jurij Stare, www.lightpollutionmap.info**. Si se muestran datos de las capas **VIIRS** o **Sky Brightness**, pide añadir también el crédito **“NASA's Black Marble nighttime lights product”**. Meteora muestra ambas fuentes; por eso estos créditos aparecen junto a sus datos en la interfaz. Esta atribución no implica que la API sb_2025 tenga una licencia CC BY: su documentación no especifica una licencia propia.

### 2.7. Fuentes del calendario de meteoros

Meteora combina dos fuentes para mostrar períodos de actividad y noches de máximo:

- **MeteorShowerCal:** proporciona el catálogo de lluvias, sus períodos recurrentes de actividad y datos del radiante. Sus datos se ofrecen bajo **CC BY 4.0**; la interfaz atribuye el catálogo a MeteorShowerCal.
- **Space Calendar — Luke Korth:** aporta fechas publicadas de noches de máximo. El proyecto fuente utiliza licencia **MIT**. Meteora no extrapola máximos para años que no aparecen en la fuente.

Estas fuentes cumplen funciones distintas: los períodos de actividad no se presentan como fechas exactas de máximo.

## 3. Arquitectura y pipeline

Meteora tiene dos flujos relacionados: el entrenamiento reproducible del modelo y la aplicación que sirve predicciones y análisis astronómicos. Los diagramas muestran las fuentes externas, los componentes internos y el recorrido hasta la interfaz.

### 3.1. Entrenamiento y evaluación del modelo

```mermaid
flowchart LR
    PR["Open-Meteo Previous Runs<br/>previsiones históricas"]
    ERA5["Open-Meteo Historical Weather / ERA5<br/>nubosidad de referencia"]
    CLI["CLI: meteora/__main__.py<br/>python -m meteora pipeline"]
    DESC["meteora/descargar_datos.py<br/>Descarga histórica"]
    PROC["meteora/procesar_datos.py<br/>Preparación y unión"]
    DEV["Conjunto de desarrollo<br/>localidades de entrenamiento y fechas anteriores a 2026"]
    VALID["meteora/evaluar_modelo.py<br/>python -m meteora validar<br/>TimeSeriesSplit · subcomando separado"]
    RF["meteora/entrenar_modelo.py<br/>Entrenamiento Random Forest"]
    ART["models/random_forest.joblib<br/>models/metadata.json"]
    TEST["meteora/evaluacion_final.py<br/>Evaluación en test temporal, geográfico y combinado"]

    PR --> DESC
    ERA5 --> DESC
    CLI --> DESC --> PROC --> DEV
    DEV --> RF
    DEV --> VALID
    VALID -. "configuración seleccionada" .-> RF
    RF --> ART --> TEST
```

La selección de hiperparámetros se ejecuta con `python -m meteora validar`, separada del comando `pipeline`. El pipeline descarga los históricos —o reutiliza los CSV locales con `--sin-descarga`—, procesa los datos, entrena el modelo y evalúa el artefacto en los conjuntos reservados. Las etapas y los errores se registran con `logging`.

### 3.2. Predicción y análisis en la aplicación

```mermaid
flowchart LR
    USER["Persona usuaria"] --> WEB["Streamlit<br/>inicio.py + observacion.py · Render"]
    WEB --> STATUS["Estado del sistema<br/>inicio.py<br/>/health + /modelo + /metrics"]
    STATUS --> API["FastAPI<br/>api.py · Render · API_BASE_URL"]
    API --> GEO["Geocoding API<br/>meteora/descargar_datos.py · Open-Meteo"]
    API --> FORECAST["Forecast API<br/>meteora/descargar_datos.py · Open-Meteo"]
    GEO --> PRED["Predicción horaria<br/>meteora/predecir.py<br/>lead_days = 0: Open-Meteo<br/>lead_days > 0: Random Forest"]
    FORECAST --> PRED
    ART["models/random_forest.joblib<br/>models/metadata.json"] -. "carga para inferencia" .-> PRED
    PRED --> RESULT["Respuesta JSON de predicciones"] --> WEB

    WEB --> SELECT["Selección de hora<br/>envía los valores ya calculados"]
    SELECT --> REC["api.py<br/>POST /recomendacion"]
    REC --> ASTRO["Oscuridad astronómica<br/>meteora/recomendador.py · Astral"]
    REC --> LIGHT["Contaminación lumínica<br/>meteora/cliente_lightpollution.py<br/>VIIRS: meteora/cliente_viirs.py"]
    ASTRO --> RULES["Valoración determinista<br/>meteora/recomendador.py<br/>oscuridad + nubosidad + Bortle"]
    LIGHT --> RULES
    RULES --> IA["Explicación<br/>meteora/cliente_ia.py · NVIDIA real o mock"] --> WEB

    API --> CAL["Catálogo: meteora/calendario_online.py<br/>Máximos: meteora/maximos_space_calendar.py"]
    CAL --> WINDOWS["Franjas: meteora/horarios_meteoros.py<br/>oscuridad solar + altura del radiante<br/>Luna como contexto; nubosidad opcional"]
    WINDOWS --> WEB
```

En la recomendación, Streamlit envía a `/recomendacion` la predicción que ya tiene en pantalla; esa petición no vuelve a consultar Open-Meteo. Para el calendario, la API calcula las franjas según la oscuridad solar y la altura del radiante; la información lunar se muestra como contexto y la nubosidad puede consultarse de forma opcional.

## 4. Instalación y configuración

Meteora utiliza **Python 3.12** y las dependencias especificadas en `requirements.txt`.

Los siguientes comandos están preparados para Windows utilizando Git Bash y deben ejecutarse desde la carpeta `proyecto_3`.

### 4.1. Crear el entorno virtual

```bash
python -m venv .venv
```

### 4.2. Activar el entorno virtual

```bash
source .venv/Scripts/activate
```

### 4.3. Instalar las dependencias

```bash
python -m pip install -r requirements.txt
```
### 4.4. Configurar las variables de entorno

Crear un archivo `.env` en la raíz de `proyecto_3` tomando como referencia `.env.example`.

```dotenv
NVIDIA_API_KEY=
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
LIGHTPOLLUTIONMAP_API_KEY=
```

La variable `NVIDIA_API_KEY` solo es necesaria para utilizar el modo real de la API de NVIDIA. Para ejecutar el modo simulado (`mock`) no se necesita una clave.

La variable `LIGHTPOLLUTIONMAP_API_KEY` permite consultar la fuente principal de brillo del cielo, SQM y Bortle. Si no está configurada o la API no está disponible, esos valores quedan sin evaluar; VIIRS puede seguir mostrando su radiancia como dato complementario, pero no sustituye al SQM ni a Bortle.

En Render, configura `NVIDIA_API_KEY` y `LIGHTPOLLUTIONMAP_API_KEY` como variables privadas del servicio de FastAPI. No las incluyas en Git.

El archivo `.env` contiene información privada y está excluido de Git mediante `.gitignore`.

### 4.5. Requisitos de datos y modelo

Para realizar predicciones es necesario disponer de los siguientes archivos, incluidos en el repositorio:

- `models/random_forest.joblib`
- `models/metadata.json`

El modelo Random Forest ya está entrenado y guardado, por lo que no es necesario volver a entrenarlo para realizar predicciones.

Para consultar información de radiancia nocturna también se utiliza el archivo `data/viirs/espana_viirs.tif`, preparado a partir del producto satelital original mediante QGIS y almacenado con Git LFS. Tras clonar, ejecuta `git lfs install` y `git lfs pull` desde la raíz del repositorio. GitHub Actions descarga el raster con LFS para las pruebas de VIIRS.

El conjunto de datos históricos completo no es necesario para ejecutar predicciones con el modelo guardado, pero sí para reproducir el proceso de entrenamiento y evaluación.

### 4.6. Arrancar FastAPI y Streamlit

Ejecuta estos comandos desde `proyecto_3` en dos terminales con las dependencias instaladas.

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run inicio.py
```

Abre la [web local de Meteora](http://127.0.0.1:8501). Puedes consultar el [estado de FastAPI](http://127.0.0.1:8000/health), la [información del modelo](http://127.0.0.1:8000/modelo), las [métricas](http://127.0.0.1:8000/metrics) y la [documentación interactiva](http://127.0.0.1:8000/docs). Streamlit utiliza `http://127.0.0.1:8000` por defecto. Si arrancas la API en otra dirección, configura `API_BASE_URL` en la terminal de Streamlit.

### 4.7. Despliegue público en Render

- **Aplicación Streamlit:** [Meteora web](https://meteora-web.onrender.com/).
- **API FastAPI — documentación interactiva y endpoints:** [/docs](https://meteora-api-mk8d.onrender.com/docs).
- **Estado de la API:** [/health](https://meteora-api-mk8d.onrender.com/health).
- **Información del modelo:** [/modelo](https://meteora-api-mk8d.onrender.com/modelo).
- **Métricas operativas:** [/metrics](https://meteora-api-mk8d.onrender.com/metrics).

El endpoint `/metrics` devuelve contadores agregados del proceso actual: peticiones, errores HTTP y latencia media. Se reinician al reiniciar o desplegar la API y excluyen las consultas de monitorización.

La aplicación web desplegada consulta el backend de FastAPI. Las claves de NVIDIA y Light Pollution Map se configuran como variables privadas del servicio y no se incluyen en el repositorio.

#### Comprobación rápida de la API

Puedes comprobar que la API está activa y que el modelo está cargado con estas dos peticiones. No consultan Open-Meteo:

```bash
curl -i https://meteora-api-mk8d.onrender.com/health
curl -i https://meteora-api-mk8d.onrender.com/modelo
```

En PowerShell de Windows, usa `curl.exe` en lugar de `curl`. En el plan gratuito, la primera petición puede tardar mientras Render inicia el servicio.

#### Recrear el despliegue desde el repositorio

El archivo [`render.yaml`](../render.yaml), situado en la raíz del repositorio, describe los servicios de Meteora para poder recrearlos en Render mediante un Blueprint. El archivo por sí solo no despliega ni modifica los servicios.

Al crear el Blueprint, configura en Render las variables marcadas como `sync: false`, incluidas `API_BASE_URL`, `PYTHON_VERSION`, `NVIDIA_MODEL`, `NVIDIA_API_KEY` y `LIGHTPOLLUTIONMAP_API_KEY`. Introduce las claves privadas directamente en Render; no las añadas al repositorio.

## 5. Configuración de la API de IA

Meteora utiliza **NVIDIA** como proveedor de IA generativa, una alternativa a Hugging Face permitida por el enunciado.

- **Proveedor:** NVIDIA.
- **Modelo:** `nvidia/nemotron-3.5-super-vl-120b-a12b`.
- **Tarea:** generación de explicaciones en lenguaje natural mediante *chat completions*.
- **Cliente:** `meteora/cliente_ia.py`.
- **SDK:** `openai`, configurado para utilizar el endpoint de NVIDIA.

El sistema dispone de dos modos de funcionamiento:

- **Modo `mock`:** genera una respuesta simulada sin consultar la API de NVIDIA ni requerir una clave privada.
- **Modo `real`:** utiliza la API de NVIDIA para generar explicaciones a partir de los resultados calculados por Meteora.

La configuración de las credenciales se explica en el **apartado 4.4**. Para evitar respuestas cortadas, la solicitud a NVIDIA limita la explicación a 130 palabras y, si el proveedor indica que alcanzó el límite de salida, la aplicación conserva solo frases completas.

Las llamadas a la API real de NVIDIA incluyen un control de errores de comunicación, como problemas de conexión, tiempos de espera o respuestas HTTP fallidas. Estos errores se gestionan mediante la excepción `AIClientError`, permitiendo identificar los fallos del servicio externo.

Para la generación de explicaciones se utiliza `temperature=0.3`, con el objetivo de favorecer respuestas más consistentes y ajustadas a los datos meteorológicos y astronómicos proporcionados. Esta configuración no garantiza por sí sola la ausencia de información incorrecta.

El modelo generativo NVIDIA no calcula la nubosidad ni sustituye al Random Forest. Su función es explicar en lenguaje natural los resultados meteorológicos y astronómicos obtenidos por el sistema.

## 6. Preparación de datos y entrenamiento

Desde `proyecto_3`, el comando único descarga los históricos, procesa los CSV, entrena Random Forest y lo evalúa frente a Open-Meteo.

```bash
python -m meteora pipeline --inicio 2024-01-26 --fin 2026-10-31
```

El pipeline escribe el conjunto procesado, el modelo y los resultados de la evaluación. Si ya tienes los CSV históricos en `data/raw/`, ejecuta `python -m meteora pipeline --sin-descarga`. Usa `python -m meteora --help` para ver las etapas individuales, la inferencia y la generación de explicaciones.

### 6.1. Descargar los datos históricos

```bash
python -m meteora descargar historicos --inicio 2024-01-26 --fin 2026-10-31
```

Los datos se obtienen para siete localidades:

- A Coruña.
- Madrid.
- León.
- Barcelona.
- Almería.
- Granada.
- Santa Cruz de Tenerife.

Las descargas históricas se guardan en `data/raw/`.

La disponibilidad y los límites de las APIs pueden requerir repetir o completar las descargas.

### 6.2. Procesar los datos

```bash
python -m meteora procesar
```

El script prepara las variables meteorológicas, normaliza las fechas y combina las previsiones históricas con los datos de referencia.

El resultado es:

```text
data/processed/datos_ml.csv
```

El conjunto construido contiene aproximadamente 1,18 millones de registros, correspondientes a distintos horizontes de predicción.

### 6.3. División de los datos: entrenamiento, validación y test

Para evaluar la capacidad de generalización del modelo Random Forest, se ha realizado una separación temporal y geográfica de los datos.

El conjunto original contiene información meteorológica de siete localidades: A Coruña, Madrid, León, Barcelona, Almería, Granada y Santa Cruz de Tenerife, con previsiones históricas correspondientes a horizontes de uno a siete días.

La división se ha realizado de la siguiente manera:

| Conjunto | Localidades | Período | Finalidad |
|---|---|---|---|
| Entrenamiento y validación | A Coruña, Madrid, León, Almería y Santa Cruz de Tenerife | Antes del 01/01/2026 | Entrenar el modelo y seleccionar hiperparámetros |
| Test temporal | Las cinco localidades de entrenamiento | Desde el 01/01/2026 | Comprobar la generalización a fechas no utilizadas durante el entrenamiento |
| Test geográfico | Barcelona y Granada | Antes del 01/01/2026 | Comprobar la generalización a localidades no utilizadas durante el entrenamiento |
| Test combinado | Barcelona y Granada | Desde el 01/01/2026 | Comprobar la generalización simultánea a nuevas localidades y fechas |

Los datos de Barcelona y Granada, así como los registros de 2026, se han reservado para la evaluación final y no se han utilizado para ajustar los hiperparámetros.

Dentro del conjunto de desarrollo se ha aplicado validación cruzada temporal para seleccionar la configuración del Random Forest.

Esta estrategia permite analizar por separado la generalización temporal y geográfica del modelo, evitando utilizar los conjuntos de test final durante su selección.

### 6.4. Validación y selección de hiperparámetros

```bash
python -m meteora validar
```

La selección de hiperparámetros se realiza únicamente con los datos de desarrollo: las cinco localidades de entrenamiento y fechas anteriores a 2026.

Se utiliza `TimeSeriesSplit` con cuatro particiones temporales y una separación de 168 horas entre entrenamiento y validación. La división se efectúa sobre las marcas temporales únicas para mantener agrupados los registros correspondientes a una misma hora, incluidos los distintos horizontes de predicción.

Se comparan diferentes combinaciones de parámetros de `RandomForestRegressor`, utilizando como referencia (*baseline*) las previsiones originales de nubosidad de Open-Meteo.

Para cada configuración se calculan las métricas MSE, MAE, RMSE y R².

La selección del modelo se basa en el menor MSE medio de validación. La configuración finalmente seleccionada fue:

| Hiperparámetro | Valor |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | 8 |
| `min_samples_leaf` | 20 |

Una vez seleccionados los hiperparámetros, el modelo definitivo se entrena con todos los registros del conjunto de entrenamiento y desarrollo.

Los conjuntos de test temporal, geográfico y combinado permanecen reservados hasta la evaluación final del modelo.

#### 6.4.1  Justificación de la métrica principal: MSE

Se ha seleccionado el **error cuadrático medio (MSE)** como métrica principal para comparar los modelos y elegir los hiperparámetros del Random Forest.

Esta elección se debe al objetivo: proporcionar estimaciones de nubosidad útiles para planificar la observación astronómica. En este contexto, se considera especialmente importante reducir los errores de predicción de gran magnitud, ya que una diferencia elevada entre la nubosidad prevista y la real puede llevar al usuario a interpretar incorrectamente las condiciones del cielo.

El MSE eleva los errores al cuadrado, por lo que penaliza proporcionalmente más los errores grandes que los pequeños. Así, se prioriza un modelo que reduzca los errores cuadráticos, aunque pueda presentar un error absoluto medio ligeramente superior.

No obstante, también se calculan el MAE, el RMSE y el R² para ofrecer una evaluación más completa y evitar que la selección dependa de una única métrica.


### 6.5. Entrenar el modelo definitivo

```bash
python -m meteora entrenar
```

Configuración seleccionada:

| Parámetro | Valor |
|---|---|
| Algoritmo | `RandomForestRegressor` |
| `n_estimators` | 100 |
| `max_depth` | 8 |
| `min_samples_leaf` | 20 |
| `random_state` | 42 |

Se utilizan 593.040 registros de entrenamiento, correspondientes a cinco localidades y fechas anteriores a 2026.

Los archivos generados son:

```text
models/random_forest.joblib
models/metadata.json
```

El modelo se carga mediante `joblib` durante la inferencia.

## 7. Evaluación final del modelo

La evaluación final se ejecuta por separado de los tests unitarios:

```bash
python -m meteora evaluar
```

Se utilizan tres escenarios de prueba:

1. **Temporal:** fechas de 2026 de las cinco localidades utilizadas en entrenamiento.
2. **Geográfico:** Barcelona y Granada, con fechas anteriores a 2026.
3. **Combinado:** Barcelona y Granada, con fechas de 2026.

Los conjuntos de evaluación final no se utilizan para seleccionar los hiperparámetros.

### 7.1. Resultados globales

| Escenario | Modelo | MSE | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Temporal | Open-Meteo | 1337,74 | 24,24 | 36,58 | 0,1491 |
| Temporal | Random Forest | 1013,96 | 25,72 | 31,84 | 0,3551 |
| Geográfico | Open-Meteo | 1425,71 | 25,23 | 37,76 | 0,1223 |
| Geográfico | Random Forest | 1049,70 | 26,68 | 32,40 | 0,3538 |
| Combinado | Open-Meteo | 1395,74 | 24,72 | 37,36 | 0,1524 |
| Combinado | Random Forest | 1048,62 | 26,58 | 32,38 | 0,3632 |

#### 7.2 Interpretación de los resultados

El Random Forest consigue reducir el MSE respecto a Open-Meteo en los tres escenarios de evaluación, con mejoras aproximadas del 24 % al 26 %. También presenta valores más bajos de RMSE y mayores de R².
Los resultados también muestran que el error aumenta con el horizonte de predicción. Random Forest obtiene un MSE inferior al de Open-Meteo en los siete horizontes evaluados.
Sin embargo, el MAE es ligeramente superior al de Open-Meteo en los tres escenarios globales. Esto indica que, aunque el modelo reduce el error cuadrático, no mejora el error absoluto medio.

Por tanto, **la elección del Random Forest se justifica por el objetivo de priorizar la reducción de errores grandes de nubosidad, y no porque supere a Open-Meteo en todas las métricas**.

Como limitación, el MSE penaliza los errores grandes independientemente de su dirección. En futuras versiones podría estudiarse específicamente la frecuencia de predicciones que indican poca nubosidad cuando las condiciones reales son mucho más desfavorables.

El modelo no elimina la incertidumbre meteorológica y no garantiza predicciones exactas.

### 7.3 Archivos de resultados disponibles

Los resultados completos de la evaluación se encuentran en el archivo [`resultados_finales.xlsx`](data/processed/evaluacion_final/resultados_finales.xlsx).

Este Excel permite consultar las métricas **MSE, MAE, RMSE y R²** del modelo Random Forest y compararlas con las previsiones originales de Open-Meteo en los tres escenarios de evaluación: temporal, geográfico y combinado.

De esta forma, los resultados presentados en este README pueden consultarse directamente en el archivo generado por el pipeline de evaluación.


## 8. Predicciones operativas

Para generar predicciones de una localidad:

```bash
python -m meteora predecir --ubicacion "La Hiruela"
```

También puede indicarse el país:

```bash
python -m meteora predecir --ubicacion Lisboa --pais PT
```

El sistema busca las coordenadas de la localidad, descarga las previsiones y aplica el Random Forest guardado. Si Open-Meteo limita temporalmente las peticiones (HTTP 429) y no hay caché con horas futuras, la API devuelve un error identificable y Streamlit recomienda esperar antes de volver a intentarlo. Si hay una previsión guardada utilizable, se muestra como desactualizada con su fecha de obtención.

Las predicciones se almacenan en un archivo CSV dentro de `data/processed/`.

Entre sus columnas se incluyen:

- `time`: fecha y hora en UTC.
- `lead_days`: horizonte aproximado de predicción.
- `cloud_cover_forecast`: nubosidad original de Open-Meteo.
- `cloud_cover_predicted`: nubosidad utilizada por Meteora.
- `metodo`: `random_forest` u `open_meteo`.
- `zona_horaria`: zona horaria local.
- `latitud` y `longitud`: coordenadas de la localidad.

En operación, `lead_days` cuenta bloques completos de 24 horas desde la descarga del pronóstico hasta la hora prevista. Si se reutiliza el CSV de caché, se conserva la referencia temporal de ese mismo pronóstico. Para el horizonte 0 se usa Open-Meteo directamente. Previous Runs define horizontes fijos respecto a la hora prevista, y la API de previsión actual no identifica en esta respuesta la inicialización de cada dato. La hora de descarga se utiliza como aproximación al horizonte de entrenamiento.

### 8.1. Cobertura geográfica

Las predicciones meteorológicas se generan mediante la API de Open-Meteo y el modelo Random Forest, por lo que no dependen directamente del raster VIIRS.

Sin embargo, **la información adicional sobre radiancia nocturna está limitada al área cubierta por el archivo `espana_viirs.tif`**, preparado principalmente para España, incluidas las Islas Canarias y Baleares.

Para localidades fuera de dicha cobertura, Meteora no puede obtener un valor de VIIRS a partir del raster actual. Esta limitación afecta al componente de contaminación lumínica, no necesariamente a la generación de la predicción meteorológica.

La consulta del raster no debe utilizar valores inventados para localidades sin datos disponibles.


### 8.2. Archivos de ejemplo y resultados

El repositorio incluye los siguientes archivos de ejemplo y resultados:

- **`data/processed/muestra_datos_ml.xlsx`:** muestra representativa de los datos usados para entrenar el modelo, preparada para consultar sus variables. Es un archivo de ejemplo; el pipeline genera el dataset completo en `data/processed/datos_ml.csv`.
- **`data/processed/comparacion_hiperparametros/resumen_hiperparametros.xlsx`:** resumen de los resultados de la comparación de hiperparámetros del modelo Random Forest.
- **`data/processed/evaluacion_final/resultados_finales.xlsx`:** contiene las métricas MSE, MAE, RMSE y R² de Random Forest y Open-Meteo en los tres escenarios de evaluación: temporal, geográfico y combinado.
Los CSV operativos de predicciones se generan al ejecutar `python -m meteora predecir` y se guardan en `data/processed/`. El patrón `data/processed/predicciones_*.csv` está excluido por `.gitignore`; por tanto, el CSV de La Hiruela es un ejemplo local y no forma parte del repositorio.

Estos archivos permiten examinar los datos y resultados principales sin necesidad de ejecutar el pipeline histórico completo. En la aplicación, el desplegable **Cómo interpretar la comparación de modelos** resume el escenario combinado: Random Forest obtiene RMSE 32,38 pp frente a 37,36 pp de Open-Meteo, mientras que Open-Meteo obtiene menor MAE (24,72 pp frente a 26,58 pp). Son métricas del conjunto de prueba, no el error de una hora concreta.

### 8.3. Franjas del calendario de meteoros

Cada franja muestra la fase lunar aproximada y cuánto tiempo pasa la Luna sobre el horizonte, estimado a partir de las muestras de la franja. La Luna se presenta como contexto para interpretar la observación: no interviene en la valoración de condiciones ni en la selección de franjas favorables. Estas se determinan por la oscuridad solar y la altura del radiante. La web solicita además la nubosidad horaria de Open-Meteo con `incluir_nubosidad=true` en `/visibilidad-meteoros`; cuando solo parte de la franja tiene previsión, indica esa cobertura.

### 8.4. Criterios de la recomendación astronómica

La valoración la calcula Meteora mediante reglas deterministas; NVIDIA solo explica el resultado. Se aplican estos criterios:

| Condición | Valoración |
|---|---|
| No hay noche astronómica (el Sol está por encima de −18°) | Desfavorable: todavía no hay oscuridad astronómica. |
| Nubosidad igual o superior al 70 % | Poco favorable. |
| Clase Bortle aproximada igual o superior a 8 | Poco favorable por contaminación lumínica muy elevada. |
| Nubosidad superior al 30 % y menor del 70 % | Intermedia. |
| Noche astronómica, nubosidad de hasta el 30 % y Bortle de 1 a 3 | Favorable. |
| Noche astronómica, nubosidad de hasta el 30 % y Bortle de 4 a 7 | Intermedia: pueden observarse objetos brillantes, con limitaciones para los débiles. |

Si no hay datos de Bortle, Meteora valora la oscuridad y la nubosidad disponibles, pero indica que la contaminación lumínica no se ha evaluado.

## 9. Explicaciones mediante NVIDIA

Una vez generado el CSV, es posible solicitar una explicación simulada:

```bash
python -m meteora explicar --ubicacion "La Hiruela" --lead-days 3 --mock
```

Para usar la API real de NVIDIA:

```bash
python -m meteora explicar --ubicacion "La Hiruela" --lead-days 3 --real
```

Para generar la explicación, el cliente envía a NVIDIA la ubicación y la fecha y hora consultadas, la nubosidad de Open-Meteo, la nubosidad seleccionada por Meteora (Open-Meteo o Random Forest) y la evaluación determinista del recomendador.

Esta evaluación puede incluir:

- **Astral:** altura del Sol para determinar si existe oscuridad astronómica.
- **Light Pollution Map:** estimaciones de SQM y clase Bortle, usadas como fuente principal para valorar la contaminación lumínica.
- **VIIRS:** radiancia nocturna detectada por satélite, como dato complementario; no se convierte directamente en Bortle.

Meteora calcula la recomendación a partir de las condiciones disponibles; NVIDIA solo la explica en lenguaje natural. Si falta algún dato, la explicación debe indicarlo y no inventar valores. La Luna se muestra como contexto en la interfaz, pero no se envía a NVIDIA ni interviene en esta valoración.

El modo `mock` evita la petición a NVIDIA, pero no sustituye las peticiones de Open-Meteo necesarias para generar previamente un CSV actualizado.

El parámetro `--lead-days` indica el **horizonte de predicción**, es decir, con cuántos días de antelación se realiza la previsión meteorológica que queremos consultar.

Por ejemplo, `--lead-days 3` selecciona las predicciones correspondientes al horizonte aproximado de tres días. El sistema utiliza la nubosidad de ese horizonte para elaborar la recomendación astronómica y generar la explicación.

Se pueden consultar los horizontes disponibles en el CSV generado previamente.

### 9.1. Consulta por fecha y hora

Además de seleccionar una predicción mediante `--lead-days`, Meteora permite consultar una **fecha y hora concretas**, utilizando la zona horaria local de la ubicación.

Por ejemplo, para consultar las condiciones de observación astronómica en La Hiruela el **26 de noviembre de 2026 a las 23:00**:

```bash
python -m meteora explicar --ubicacion "La Hiruela" --fecha 2026-11-26 --hora 23 --real
```

También es posible utilizar el modo simulado:

```bash
python -m meteora explicar --ubicacion "La Hiruela" --fecha 2026-11-26 --hora 23 --mock
```

El sistema selecciona la predicción correspondiente a esa fecha y hora del CSV generado previamente, teniendo en cuenta la zona horaria de la localidad.

De esta forma, el usuario no necesita calcular manualmente el horizonte `lead_days` cuando desea consultar una hora concreta.

Para ambas opciones es necesario haber generado previamente el CSV de predicciones con `python -m meteora predecir`.

### 9.2. Integración de Astral, Light Pollution Map y VIIRS

`meteora/recomendador.py` calcula la altura del Sol con Astral. Se considera que hay noche astronómica cuando la altura solar es igual o inferior a **−18°**. La recomendación combina ese estado con la nubosidad y la clase Bortle aproximada.

`meteora/cliente_lightpollution.py` consulta la capa `sb_2025` de Light Pollution Map. A partir del brillo artificial recibido, Meteora estima el SQM y una clase Bortle aproximada. Es la fuente principal de contaminación lumínica; sus valores son orientativos, no mediciones directas desde el suelo. La clase Bortle sí interviene en la valoración determinista.

`meteora/cliente_viirs.py` utiliza `rasterio` para consultar la radiancia del raster local. VIIRS es un dato complementario: se muestra y puede incluirse en la explicación, pero no se convierte en Bortle ni determina la valoración.

La fase y la posición lunar se calculan para mostrarlas como contexto en la interfaz y el calendario; no se envían a NVIDIA ni afectan a la valoración de observación.

## 10. Pruebas automatizadas

Se utiliza `pytest` para comprobar el funcionamiento de los distintos componentes. Se han implementado pruebas unitarias, pruebas de integración con servicios simulados y pruebas específicas de carga e inferencia del modelo Random Forest.

| Archivo | Función |
|---|---|
| `tests/test_api.py` | Comprueba los endpoints de salud, modelo, predicción, recomendación y calendario de meteoros, incluidos errores y zonas horarias. |
| `tests/test_calendario_online.py` | Comprueba la transformación y descarga del catálogo de lluvias, su caché y el manejo de errores y cambios de año. |
| `tests/test_cli.py` | Comprueba que el pipeline ejecuta sus etapas en orden y se detiene si falla una. |
| `tests/test_descargar_datos.py` | Comprueba los reintentos ante errores HTTP temporales y la propagación de errores no reintentables, sin realizar peticiones reales. |
| `tests/test_horarios_meteoros.py` | Comprueba el cálculo de franjas según oscuridad y altura del radiante, el contexto lunar y la validación de fechas y zonas horarias. |
| `tests/test_integracion_API_simulada.py` | Comprueba el flujo de predicción con servicios externos simulados. |
| `tests/test_lightpollution.py` | Comprueba la conversión SQM, la clasificación Bortle y el manejo simulado de la API de Light Pollution Map. |
| `tests/test_maximos_space_calendar.py` | Comprueba la normalización de máximos, el filtrado de eventos y el uso de caché ante errores remotos. |
| `tests/test_metricas.py` | Comprueba el cálculo de las métricas. |
| `tests/test_nvidia.py` | Comprueba prompts, modo mock, validaciones, integración con CSV, respuestas simuladas y gestión de errores de NVIDIA. |
| `tests/test_predecir.py` | Comprueba la carga del modelo sklearn y su inferencia. |
| `tests/test_procesar_datos.py` | Comprueba la combinación de Open-Meteo Previous Runs y ERA5, los siete horizontes de predicción y la detección de fechas duplicadas. |
| `tests/test_recomendacion_conjunta.py` | Comprueba cómo se combinan los factores de la recomendación astronómica. |
| `tests/test_viirs.py` | Comprueba la lectura del raster VIIRS y los casos relacionados con el recomendador. |

### 10.1. Ejecutar todos los tests

Desde la raíz del proyecto:

```bash
python -m pytest -v
```

### 10.2. Ejecutar los tests unitarios

Para ejecutar las pruebas de métricas y las comprobaciones unitarias de NVIDIA y VIIRS, excluyendo las pruebas de integración y las de carga e inferencia del modelo:

```bash
python -m pytest tests/test_metricas.py tests/test_nvidia.py tests/test_viirs.py -k "not integracion" -v
```

Esta selección comprueba las métricas y las pruebas unitarias seleccionadas de NVIDIA y VIIRS, excluyendo los casos identificados por el filtro indicado.

### 10.3. Ejecutar los tests de integración

Para ejecutar el flujo de predicción con Open-Meteo simulado:

```bash
python -m pytest tests/test_integracion_API_simulada.py -v
```

También se puede ejecutar específicamente mediante su marcador `integracion`:

```bash
python -m pytest -m integracion -v
```

Este último se puede realizar porque tiene aplicado `@pytest.mark.integracion`.

La prueba utiliza `monkeypatch` para simular las respuestas de geocodificación y previsión de Open-Meteo, y `tmp_path` para comprobar la generación del CSV sin modificar los archivos habituales del proyecto.

### 10.4. Ejecutar los tests de carga e inferencia del modelo sklearn

```bash
python -m pytest tests/test_predecir.py -v
```

Este archivo incluye dos pruebas principales:

- `test_modelo_guardado_carga`: comprueba que el modelo Random Forest guardado en formato `joblib` puede cargarse correctamente.
- `test_inferencia_con_modelo_real`: comprueba que el modelo realiza predicciones válidas y que se utiliza para los horizontes correspondientes, manteniendo la previsión de Open-Meteo en el horizonte 0.

### 10.5. Simulación de servicios externos

Las pruebas automatizadas utilizan respuestas simuladas y `monkeypatch` para evitar peticiones reales a los servicios externos.

Esto permite ejecutar los tests sin consumir créditos de NVIDIA ni depender de la disponibilidad de las APIs.

La evaluación científica completa del Random Forest se realiza por separado mediante:

```bash
python -m meteora evaluar
```

Este script calcula MSE, MAE, RMSE y R² en los conjuntos de test temporal, geográfico y combinado. No forma parte de la batería habitual de pytest.

## 11. Integración continua

[![CI Meteora Proyecto III](https://github.com/saramartindelbarrio/dsia-26-27-martin-sara/actions/workflows/tests_proyecto_3.yml/badge.svg)](https://github.com/saramartindelbarrio/dsia-26-27-martin-sara/actions/workflows/tests_proyecto_3.yml)

El workflow [CI Meteora Proyecto III](../.github/workflows/tests_proyecto_3.yml) se ejecuta en GitHub Actions cuando hay cambios en `proyecto_3` o en el propio workflow y se suben a `main` o se abre o actualiza una pull request hacia `main`. También se puede lanzar desde la pestaña **Actions**.

El workflow instala las dependencias con Python 3.12, ejecuta las pruebas del apartado 10 y arranca FastAPI y Streamlit para comprobar que ambos responden por HTTP. FastAPI también comprueba que el archivo del modelo está disponible en `/health`. Estas comprobaciones funcionan sin credenciales privadas.

Para ejecutar las pruebas en local, usa este comando desde `proyecto_3` con las dependencias instaladas.

```bash
python -m pytest -q
```

La evaluación final del modelo requiere el conjunto de datos históricos completo y se ejecuta por separado mediante `python -m meteora evaluar`.

### 11.1. Uso del modo mock en CI

Las pruebas automatizadas ejecutadas en GitHub Actions utilizan el modo `mock` para comprobar la integración con NVIDIA sin realizar peticiones reales a su API ni necesitar credenciales.

Las pruebas que simulan el cliente de NVIDIA mediante `monkeypatch` tampoco realizan conexiones externas. El modo real queda reservado para ejecuciones con una clave de API válida.

## 12. Limitaciones

El proyecto presenta las siguientes limitaciones:

- La precisión meteorológica es limitada y las predicciones contienen errores.
- Random Forest mejora el MSE global frente a Open-Meteo, pero empeora el MAE global.
- Las localidades de prueba permiten estudiar la generalización, pero no garantizan la precisión en cualquier municipio.
- El horizonte operativo usa la hora de descarga del pronóstico como aproximación a la hora de inicialización.
- ERA5 es una referencia de reanálisis, no una medición directa de nubosidad en cada emplazamiento.
- VIIRS mide radiancia observada desde satélite; no proporciona directamente una clase Bortle.
- Las explicaciones de NVIDIA pueden variar y no deben considerarse mediciones adicionales.
- Los servicios externos pueden presentar errores de conexión, límites de uso o cambios de disponibilidad.

## 13. Aportaciones del Proyecto III

Proyecto III reutiliza los datos, el modelo y la evaluación del Proyecto II y los integra en un producto de extremo a extremo:

- Un paquete `meteora` y un CLI con subcomandos para descargar, procesar, entrenar, evaluar y realizar predicciones; las operaciones y errores se registran con `logging`.
- Una API FastAPI con predicciones, recomendaciones astronómicas, estado del servicio y endpoints para el calendario de lluvias, sus máximos y las franjas de observación.
- Light Pollution Map como fuente principal para estimar brillo del cielo, SQM y Bortle; VIIRS aporta radiancia nocturna como referencia complementaria.
- Una aplicación Streamlit que consume la API real: permite navegar desde la página de inicio, buscar localidades, consultar predicciones horarias, interpretar la comparación entre Open-Meteo y Random Forest, generar recomendaciones y explorar el calendario de meteoros.
- Una sección de estado del sistema en Streamlit que muestra la salud de la API, la disponibilidad y los metadatos del modelo, y métricas agregadas.
- Despliegue de la API FastAPI y la aplicación Streamlit en Render; los enlaces están en el apartado 4.7.
- Un cliente de IA con contrato común, proveedor `mock` para pruebas y NVIDIA para explicar los resultados calculados por Meteora.
- Pruebas automatizadas y GitHub Actions, que ejecuta `pytest` y comprueba el arranque de FastAPI y Streamlit.
- Manejo de límites 429 de Open-Meteo mediante el tiempo indicado por el proveedor y, cuando hay datos disponibles, reutilización de una previsión en caché con un aviso en la web.

## 14. Uso de IA durante el desarrollo

La utilización de herramientas de IA para apoyar el desarrollo y la documentación, así como la descripción del proveedor y el modelo generativo integrados en Meteora, se detallan en:

[AI_USAGE.md](AI_USAGE.md)

## 15. Referencias

- [Open-Meteo](https://open-meteo.com/)
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). ERA5 se obtiene a través de esta API; el proyecto no descarga directamente del Copernicus Climate Data Store.
- [Open-Meteo Forecast API](https://open-meteo.com/en/docs) y [Geocoding API](https://open-meteo.com/en/docs/geocoding-api)
- [Earth Observation Group — VIIRS Nighttime Lights](https://eogdata.mines.edu/products/vnl/) y [licencia de datos EOG](https://eogdata.mines.edu/files/EOG_products_CC_License.pdf)
- [Light Pollution Map — Query Raster API](https://www.lightpollutionmap.info/api-html/doc-rasterquery.html) y [ayuda sobre atribuciones](https://www.lightpollutionmap.info/help.html)
- Crédito solicitado para capas VIIRS o Sky Brightness: “NASA's Black Marble nighttime lights product”.
- [MeteorShowerCal API](https://meteorshowercal.com/api/docs/) — catálogo y períodos de actividad, CC BY 4.0.
- [Space Calendar — Luke Korth](https://space-calendar.lukekorth.com/feed.json?c=meteor-showers) — noches de máximo, licencia MIT.
- [scikit-learn](https://scikit-learn.org/)
- [NVIDIA Build](https://build.nvidia.com/)
- [Astral](https://astral.readthedocs.io/)
- [pytest](https://docs.pytest.org/)






