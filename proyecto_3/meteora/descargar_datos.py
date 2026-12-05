# 1. Descarga de datos para el modelo:
# 1.1 Previous Runs que son las previsiones históricas de los 1-7 días anterioes que uso para entrenar el modelo
# 1.2 ERA5 es la nubosidad histórica con la que comparo las previsiones (Y)

# 2. Descarga de datos para previsiones en el momento
# 2.1 Forecast API


import logging
import os
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

from .config import DIRECTORIO_PROYECTO, UBICACIONES, VARIABLES, VARIABLES_ERA5

# CONFIGURACIÓN
URL_PREVIOUS = "https://previous-runs-api.open-meteo.com/v1/forecast"
URL_ERA5 = "https://archive-api.open-meteo.com/v1/archive"
URL_FORECAST = "https://api.open-meteo.com/v1/forecast"
DIAS_PRONOSTICO = 7
MAX_ESPERA_REINTENTO_429 = 20

CARPETA_DATOS = DIRECTORIO_PROYECTO / "data/raw"


logger = logging.getLogger(__name__)

# FUNCIÓN COMÚN: CONSULTAR UNA API


def _segundos_retry_after(valor):
    """Interpretar Retry-After como segundos o fecha HTTP."""
    if not valor:
        return None

    try:
        return max(0.0, float(valor))
    except (TypeError, ValueError):
        try:
            fecha = parsedate_to_datetime(valor)
        except (TypeError, ValueError, OverflowError):
            return None

        if fecha.tzinfo is None:
            fecha = fecha.replace(tzinfo=timezone.utc)
        return max(0.0, (fecha - datetime.now(timezone.utc)).total_seconds())


def consultar_api(url, parametros, *, timeout=(15, 180), max_intentos=3):

    errores_reintentables = {429, 500, 502, 503, 504}

    for intento in range(1, max_intentos + 1):
        espera_indicada = None
        try:
            logger.info("Consultando %s | Intento %s/%s", url, intento, max_intentos)

            respuesta = requests.get(url, params=parametros, timeout=timeout)

            respuesta.raise_for_status()

            try:
                datos = respuesta.json()

            except requests.exceptions.JSONDecodeError:
                logger.warning(
                    "Open-Meteo devolvió un JSON no válido "
                    "(HTTP %s). Contenido inicial: %s",
                    respuesta.status_code,
                    respuesta.text[:200],
                )
                raise

            if datos.get("error"):
                raise ValueError(datos.get("reason", "Error de Open-Meteo"))

            if "hourly" not in datos or "time" not in datos["hourly"]:
                raise ValueError("La API no devolvió datos horarios.")

            return datos

        except requests.exceptions.HTTPError as error:
            codigo = error.response.status_code

            # No reintentar errores HTTP permanentes.
            if codigo not in errores_reintentables:
                logger.error("Error HTTP no reintentable (%s): %s", codigo, error)
                raise

            logger.warning(
                "Error HTTP temporal (%s) | Intento %s/%s: %s",
                codigo,
                intento,
                max_intentos,
                error,
            )

            if intento == max_intentos:
                logger.error(
                    "No se pudo completar la consulta después de %s intentos.",
                    max_intentos,
                )
                raise

            if codigo == 429:
                espera_indicada = _segundos_retry_after(
                    error.response.headers.get("Retry-After")
                )
                if espera_indicada is None:
                    logger.warning(
                        "Open-Meteo devolvió 429 sin Retry-After; "
                        "no se repetirá la consulta ahora."
                    )
                    raise
                if espera_indicada > MAX_ESPERA_REINTENTO_429:
                    logger.warning(
                        "Open-Meteo solicita esperar %.1f s; "
                        "se usará caché anterior si está disponible.",
                        espera_indicada,
                    )
                    raise

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.JSONDecodeError,
        ) as error:
            logger.warning(
                "Error de conexión o respuesta | Intento %s/%s: %s",
                intento,
                max_intentos,
                error,
            )

            if intento == max_intentos:
                logger.error(
                    "No se pudo completar la consulta después de %s intentos.",
                    max_intentos,
                )
                raise

        # Esperar antes del siguiente intento.
        espera = espera_indicada if espera_indicada is not None else 5 * intento

        logger.info("Esperando %s segundos antes de reintentar.", espera)

        time.sleep(espera)


# FUNCIÓN COMÚN: GUARDAR EN CSV


def guardar_csv(datos, nombre_archivo):
    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(datos["hourly"])

    # Guardamos todas las fechas en UTC.
    df["time"] = pd.to_datetime(df["time"], utc=True)

    ruta = CARPETA_DATOS / nombre_archivo
    df.to_csv(ruta, index=False)

    logger.info("Guardado: %s", ruta)
    logger.info("Filas: %s | Columnas: %s", *df.shape)

    return df


def descargar_por_tramos(url, parametros, nombre_archivo):
    inicio = pd.Timestamp(parametros["start_date"])
    fin = pd.Timestamp(parametros["end_date"])

    carpeta_tramos = CARPETA_DATOS / "tramos"
    carpeta_tramos.mkdir(parents=True, exist_ok=True)

    bloques = []
    fecha_inicio = inicio

    while fecha_inicio <= fin:
        # Tramos de hasta
        fecha_fin = min(fecha_inicio + timedelta(days=29), fin)

        nombre_tramo = (
            f"{Path(nombre_archivo).stem}_{fecha_inicio:%Y%m%d}_{fecha_fin:%Y%m%d}.csv"
        )
        ruta_tramo = carpeta_tramos / nombre_tramo

        if ruta_tramo.exists():
            bloque = pd.read_csv(ruta_tramo, parse_dates=["time"])

            horas_esperadas = pd.date_range(
                start=fecha_inicio,
                end=fecha_fin + timedelta(days=1) - timedelta(hours=1),
                freq="h",
                tz="UTC",
            )

            fechas = pd.DatetimeIndex(pd.to_datetime(bloque["time"], utc=True))

            if (
                len(fechas) == len(horas_esperadas)
                and fechas.is_unique
                and fechas.sort_values().equals(horas_esperadas)
                and set(parametros["hourly"].split(",")).issubset(bloque.columns)
            ):
                logger.info("Reutilizando %s", ruta_tramo)
            else:
                logger.warning("Tramo incompleto: %s", ruta_tramo)
                ruta_tramo.unlink()
                bloque = None

        else:
            bloque = None

        if bloque is None:
            params_tramo = parametros.copy()
            params_tramo["start_date"] = fecha_inicio.strftime("%Y-%m-%d")
            params_tramo["end_date"] = fecha_fin.strftime("%Y-%m-%d")

            datos = consultar_api(url, params_tramo)

            bloque = pd.DataFrame(datos["hourly"])
            bloque["time"] = pd.to_datetime(bloque["time"], utc=True)

            horas_esperadas = (fecha_fin - fecha_inicio).days * 24 + 24

            if len(bloque) != horas_esperadas:
                raise ValueError(
                    f"Tramo incompleto: {ruta_tramo}. "
                    f"Esperadas {horas_esperadas} horas, "
                    f"recibidas {len(bloque)}."
                )

            bloque.to_csv(ruta_tramo, index=False)
            logger.info("Tramo guardado: %s", ruta_tramo)
            time.sleep(2)
        bloques.append(bloque)
        fecha_inicio = fecha_fin + timedelta(days=1)

    df_final = pd.concat(bloques, ignore_index=True)

    df_final = (
        df_final.drop_duplicates(subset=["time"])
        .sort_values("time")
        .reset_index(drop=True)
    )

    ruta_final = CARPETA_DATOS / nombre_archivo
    df_final.to_csv(ruta_final, index=False)

    logger.info("Archivo completo: %s", ruta_final)
    logger.info("Total de filas: %s", len(df_final))

    return df_final


# 1. PREVIOUS RUNS


def descargar_previous_runs(nombre, latitud, longitud, inicio, fin, modelo=None):
    # Seis variables para cada horizonte de 1 a 7 días.
    variables_previous = [
        f"{variable}_previous_day{dia}" for variable in VARIABLES for dia in range(1, 8)
    ]

    parametros = {
        "latitude": latitud,
        "longitude": longitud,
        "start_date": inicio,
        "end_date": fin,
        "hourly": ",".join(variables_previous),
        "timezone": "GMT",
    }

    if modelo:
        parametros["models"] = modelo
    return descargar_por_tramos(URL_PREVIOUS, parametros, f"{nombre}_previous_runs.csv")


# 2. HISTORICAL WEATHER - ERA5
def descargar_era5(nombre, latitud, longitud, inicio, fin):
    parametros = {
        "latitude": latitud,
        "longitude": longitud,
        "start_date": inicio,
        "end_date": fin,
        "hourly": ",".join(VARIABLES_ERA5),
        "models": "era5",
        "timezone": "GMT",
    }
    return descargar_por_tramos(URL_ERA5, parametros, f"{nombre}_era5.csv")


# 3. FORECAST API - PRONÓSTICO ACTUAL


def descargar_forecast(
    nombre,
    latitud,
    longitud,
    modelo=None,
    guardar=True,
    usar_cache=True,
    *,
    timeout=(15, 180),
    max_intentos=3,
):
    """
    Consultar Open-Meteo reutilizando previsiones recientes.

    guardar: permite conservar el CSV del Proyecto II.
    usar_cache: reutiliza y actualiza el CSV como caché.
    """

    duracion_cache = 3600  # 1 hora

    # Separar también los archivos por modelo meteorológico.
    sufijo = f"_{modelo}" if modelo else ""
    ruta_cache = CARPETA_DATOS / f"{nombre}{sufijo}_forecast.csv"

    # 1. Cargar la última caché válida, aunque haya expirado.
    datos_cache = None
    antiguedad_cache = None
    if usar_cache and ruta_cache.exists():
        try:
            with ruta_cache.open("rb") as archivo:
                obtenido_en = os.fstat(archivo.fileno()).st_mtime
                datos = pd.read_csv(archivo)

            columnas_necesarias = {"time", *VARIABLES}
            if datos.empty or not columnas_necesarias.issubset(datos.columns):
                raise ValueError("CSV incompleto o vacío")

            datos["time"] = pd.to_datetime(datos["time"], utc=True, errors="raise")
            datos.attrs["obtenido_en_utc"] = pd.Timestamp(
                obtenido_en, unit="s", tz="UTC"
            )
            antiguedad_cache = max(0.0, time.time() - obtenido_en)
            datos_cache = datos

            if antiguedad_cache < duracion_cache:
                datos.attrs["cache_antigua"] = False
                logger.info("CACHE HIT | Open-Meteo | %s", nombre)
                return datos

            logger.info("CACHE EXPIRED | Open-Meteo | %s", nombre)
        except (OSError, ValueError, KeyError) as error:
            logger.warning("Caché inválida para %s: %s", nombre, error)
            datos_cache = None
            antiguedad_cache = None

    # 2. Consultar Open-Meteo cuando no hay caché válida.
    logger.info(
        "CACHE MISS | Open-Meteo | %s",
        nombre,
    )

    parametros = {
        "latitude": latitud,
        "longitude": longitud,
        "hourly": ",".join(VARIABLES),
        "forecast_days": DIAS_PRONOSTICO,
        "timezone": "GMT",
    }

    if modelo:
        parametros["models"] = modelo

    try:
        respuesta = consultar_api(
            URL_FORECAST, parametros, timeout=timeout, max_intentos=max_intentos
        )
    except requests.HTTPError as error:
        codigo = error.response.status_code if error.response is not None else None
        cache_sigue_vigente = (
            datos_cache is not None
            and (datos_cache["time"] > pd.Timestamp.now(tz="UTC")).any()
        )
        if usar_cache and codigo == 429 and cache_sigue_vigente:
            datos_cache.attrs["cache_antigua"] = True
            logger.warning(
                "CACHE STALE | Open-Meteo | %s | edad_min=%.1f | HTTP 429",
                nombre,
                (antiguedad_cache or 0.0) / 60,
            )
            return datos_cache
        raise
    datos_obtenidos_en = pd.Timestamp.now(tz="UTC")

    datos = pd.DataFrame(respuesta["hourly"])

    datos["time"] = pd.to_datetime(
        datos["time"],
        utc=True,
    )

    # 3. Guardar para próximas consultas.
    # La caché se conserva aunque el llamador no quiera
    # generar los CSV de resultados del Proyecto II.
    if guardar or usar_cache:
        CARPETA_DATOS.mkdir(
            parents=True,
            exist_ok=True,
        )

        with NamedTemporaryFile(dir=ruta_cache.parent, delete=False) as archivo:
            ruta_temporal = Path(archivo.name)
        try:
            datos.to_csv(ruta_temporal, index=False)
            instante = datos_obtenidos_en.timestamp()
            os.utime(ruta_temporal, (instante, instante))
            datos_obtenidos_en = pd.Timestamp(
                ruta_temporal.stat().st_mtime, unit="s", tz="UTC"
            )
            ruta_temporal.replace(ruta_cache)
        finally:
            ruta_temporal.unlink(missing_ok=True)

        logger.info(
            "CACHE UPDATED | Open-Meteo | %s",
            ruta_cache,
        )

    datos.attrs["obtenido_en_utc"] = datos_obtenidos_en
    datos.attrs["cache_antigua"] = False
    return datos


# EJECUCIÓN DEL SCRIPT


def descargar_ubicaciones(modo, inicio, fin, modelo=None):
    for ubicacion in UBICACIONES:
        nombre = ubicacion["nombre"]
        latitud = ubicacion["latitud"]
        longitud = ubicacion["longitud"]

        logger.info("Descargando datos de %s", nombre)

        if modo == "historicos":
            descargar_previous_runs(nombre, latitud, longitud, inicio, fin, modelo)

            descargar_era5(nombre, latitud, longitud, inicio, fin)

        elif modo == "forecast":
            descargar_forecast(nombre, latitud, longitud, modelo)

    logger.info("Todas las descargas han finalizado")
