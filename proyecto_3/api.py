import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from meteora.calendario_online import (
    ErrorCalendario,
    obtener_calendario,
    periodos_en_anio,
)
from meteora.cliente_ia import (
    AIClientError,
    AIRateLimitError,
    explicar_nubosidad,
)
from meteora.cliente_lightpollution import LightPollutionError, consultar_brillo
from meteora.cliente_viirs import consultar_viirs
from meteora.descargar_datos import DIAS_PRONOSTICO, descargar_forecast
from meteora.horarios_meteoros import (
    DatosRadianteNoDisponibles,
    calcular_desde_api,
    posicion_lunar,
)
from meteora.maximos_space_calendar import (
    ErrorMaximosSpaceCalendar,
    obtener_maximos,
)
from meteora.predecir import listar_ubicaciones, predecir_ubicacion
from meteora.recomendador import calcular_oscuridad, recomendar_observacion

BASE_DIR = Path(__file__).resolve().parent
MODELO = BASE_DIR / "models" / "random_forest.joblib"
METADATA = BASE_DIR / "models" / "metadata.json"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("meteora.api")

app = FastAPI(
    title="Meteora",
    version="0.2.0",
    description="Predicción de nubosidad para observación astronómica",
)


_INICIO_PROCESO_UTC = datetime.now(timezone.utc)
_INICIO_PROCESO_MONOTONICO = monotonic()
_METRICAS_LOCK = Lock()
_METRICAS = {"requests_total": 0, "errors_total": 0, "latency_total_ms": 0.0}
_RUTAS_EXCLUIDAS_METRICAS = {
    "/health",
    "/metrics",
    "/modelo",
    "/docs",
    "/redoc",
    "/openapi.json",
}


@app.middleware("http")
async def registrar_metricas(request: Request, call_next):
    """Registra contadores y latencia agregados, sin guardar datos de solicitudes."""
    if request.url.path in _RUTAS_EXCLUIDAS_METRICAS:
        return await call_next(request)

    inicio = perf_counter()
    codigo_estado = 500
    try:
        respuesta = await call_next(request)
        codigo_estado = respuesta.status_code
        return respuesta
    finally:
        latencia_ms = (perf_counter() - inicio) * 1000
        with _METRICAS_LOCK:
            _METRICAS["requests_total"] += 1
            _METRICAS["errors_total"] += int(codigo_estado >= 400)
            _METRICAS["latency_total_ms"] += latencia_ms


@app.get("/metrics")
def metricas():
    """Devuelve métricas agregadas en memoria desde el inicio de este proceso."""
    with _METRICAS_LOCK:
        resumen = _METRICAS.copy()

    peticiones = resumen["requests_total"]
    errores = resumen["errors_total"]
    return {
        "scope": "proceso actual; se reinicia al reiniciar o desplegar",
        "started_at_utc": _INICIO_PROCESO_UTC.isoformat(),
        "uptime_seconds": round(monotonic() - _INICIO_PROCESO_MONOTONICO, 2),
        "requests_total": peticiones,
        "errors_total": errores,
        "error_rate_percent": (
            round(errores / peticiones * 100, 2) if peticiones else 0.0
        ),
        "average_latency_ms": (
            round(resumen["latency_total_ms"] / peticiones, 2) if peticiones else 0.0
        ),
    }


class PrediccionHora(BaseModel):
    time: str
    lead_days: int
    cloud_cover_forecast: float
    cloud_cover_predicted: float
    metodo: str
    estado_solar: str
    altura_sol: float
    es_noche_astronomica: bool


class PrediccionRespuesta(BaseModel):
    ubicacion: str
    pais: str | None
    zona_horaria: str
    latitud: float
    longitud: float
    total: int
    predicciones: list[PrediccionHora]
    pronostico_desactualizado: bool = False
    pronostico_obtenido_en_utc: str | None = None


@app.get("/lluvias-meteoros")
def consultar_lluvias(anio: int | None = Query(default=None, ge=2020, le=2100)):
    """Obtener las lluvias desde el CSV descargado de Internet."""
    try:
        calendario = obtener_calendario()
    except ErrorCalendario:
        logger.exception("No se pudo obtener el calendario de meteoros")
        raise HTTPException(
            status_code=503,
            detail="Calendario astronómico no disponible",
        ) from None

    anio = anio if anio is not None else date.today().year

    lluvias = [
        {
            **lluvia,
            "periodos": periodos_en_anio(lluvia, anio),
        }
        for lluvia in calendario["lluvias"]
    ]

    return {
        **calendario,
        "anio_consultado": anio,
        "lluvias": lluvias,
        "total": len(lluvias),
    }


@app.get("/lluvias-meteoros/{codigo}")
def consultar_detalle_lluvia(codigo: str):
    """Consultar una lluvia por su código astronómico."""
    try:
        calendario = obtener_calendario()
    except ErrorCalendario:
        logger.exception("No se pudo obtener el calendario de meteoros")
        raise HTTPException(
            status_code=503,
            detail="Calendario astronómico no disponible",
        ) from None

    for lluvia in calendario["lluvias"]:
        if lluvia["codigo"].upper() == codigo.upper():
            return {
                **lluvia,
                "atribucion": calendario["atribucion"],
                "nota": calendario["nota"],
            }

    raise HTTPException(
        status_code=404,
        detail="Lluvia de meteoros no encontrada",
    )


def agregar_nubosidad_franjas(
    franjas: list[dict], latitud: float, longitud: float, *, ahora=None
) -> None:
    """Cruza en UTC las franjas con las horas del pronóstico de Open-Meteo."""
    if ahora is None:
        ahora = pd.Timestamp.now(tz="UTC")
    limite = ahora.normalize() + timedelta(days=DIAS_PRONOSTICO)
    ventanas = []
    for franja in franjas:
        inicio = pd.Timestamp(franja["inicio"]).tz_convert("UTC")
        fin = pd.Timestamp(franja["fin"]).tz_convert("UTC")
        franja["nubosidad"] = {"estado": "fuera_de_pronostico"}
        if fin > ahora and inicio < limite:
            horas = pd.date_range(inicio.floor("h"), fin, freq="h", inclusive="left")
            ventanas.append((franja, horas))
            franja["nubosidad"] = {"estado": "sin_datos"}

    if not ventanas:
        return

    try:
        pronostico = descargar_forecast(
            nombre=f"calendario_{latitud}_{longitud}",
            latitud=latitud,
            longitud=longitud,
            timeout=(4, 6),
            max_intentos=1,
        )
        horas_utc = pd.to_datetime(pronostico["time"], utc=True, errors="coerce")
        porcentajes = pd.to_numeric(pronostico["cloud_cover"], errors="coerce")
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        logger.warning(
            "Nubosidad del calendario no disponible: %s", type(error).__name__
        )
        return

    nubes = pd.Series(porcentajes.to_numpy(), index=horas_utc)
    nubes = nubes[
        (nubes.index >= ahora.floor("h"))
        & (nubes.index < limite)
        & nubes.between(0, 100)
    ]
    nubes = nubes[~nubes.index.duplicated(keep="last")]
    for franja, horas in ventanas:
        con_datos = nubes.reindex(horas).dropna()
        if not con_datos.empty:
            franja["nubosidad"] = {
                "estado": "disponible",
                "minima": float(con_datos.min()),
                "maxima": float(con_datos.max()),
                "horas_con_datos": len(con_datos),
                "horas_totales": len(horas),
            }


@app.get("/visibilidad-meteoros")
def consultar_visibilidad_meteoros(
    codigo: str = Query(min_length=3, max_length=3, pattern=r"^[A-Za-z]{3}$"),
    fecha: date = Query(),
    latitud: float = Query(ge=-90, le=90),
    longitud: float = Query(ge=-180, le=180),
    zona_horaria: str = Query(min_length=1, max_length=100),
    incluir_nubosidad: bool = False,
):
    """Calcula franjas geométricas con contexto lunar y nubosidad opcional."""

    # Validar que la lluvia existe y está activa en la fecha.
    try:
        calendario = obtener_calendario()
    except ErrorCalendario:
        logger.exception("No se pudo consultar el catálogo de meteoros")
        raise HTTPException(
            status_code=503,
            detail="Calendario astronómico no disponible",
        ) from None

    lluvia = next(
        (
            evento
            for evento in calendario["lluvias"]
            if evento.get("codigo", "").upper() == codigo.upper()
        ),
        None,
    )

    if lluvia is None:
        raise HTTPException(
            status_code=404,
            detail="Lluvia de meteoros no encontrada",
        )

    periodos = [
        periodo
        for anio_periodo in (
            fecha.year - 1,
            fecha.year,
            fecha.year + 1,
        )
        for periodo in periodos_en_anio(lluvia, anio_periodo)
    ]

    activa = any(
        date.fromisoformat(periodo["inicio"])
        <= fecha
        <= date.fromisoformat(periodo["fin"])
        for periodo in periodos
    )

    if not activa:
        raise HTTPException(
            status_code=422,
            detail=("Esta lluvia de meteoros no está activa en la fecha seleccionada."),
        )

    try:
        resultado = calcular_desde_api(
            codigo=codigo.upper(),
            fecha_local=fecha,
            latitud=latitud,
            longitud=longitud,
            zona_horaria=zona_horaria,
        )

    except (ValueError, DatosRadianteNoDisponibles) as exc:
        logger.warning(
            "No se pudo calcular la visibilidad de %s: %s",
            codigo,
            exc,
        )
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except requests.RequestException:
        logger.exception("Error del servicio astronómico externo")
        raise HTTPException(
            status_code=502,
            detail="Servicio astronómico no disponible",
        ) from None

    if incluir_nubosidad:
        agregar_nubosidad_franjas(resultado["franjas_favorables"], latitud, longitud)
    return resultado


@app.get("/maximos-meteoros")
def consultar_maximos_meteoros(
    anio: int = Query(ge=2020, le=2100),
):
    """Consultar máximos anuales publicados por Space Calendar."""
    try:
        return obtener_maximos(anio)

    except ErrorMaximosSpaceCalendar:
        logger.exception("No se pudieron obtener los máximos de Space Calendar")
        raise HTTPException(
            status_code=503,
            detail="No están disponibles los máximos astronómicos",
        ) from None


@app.get("/health")
def health():
    """Comprobación de disponibilidad sin depender de APIs externas."""
    if not MODELO.is_file() or not METADATA.is_file():
        logger.error("Falta el modelo o sus metadatos")
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    return {"status": "ok", "modelo_disponible": True}


@app.get("/ubicaciones")
def ubicaciones(
    nombre: str = Query(min_length=2, max_length=100),
    pais: str = Query(default="ES", pattern=r"^[A-Za-z]{2}$"),
):
    """Devolver localidades disponibles para elegir coordenadas."""

    nombre = nombre.strip()

    if len(nombre) < 2:
        raise HTTPException(
            status_code=422,
            detail="La localidad debe tener al menos 2 caracteres",
        )

    try:
        resultados = listar_ubicaciones(nombre, pais)

        return {
            "total": len(resultados),
            "ubicaciones": [
                {
                    "resultado": indice,
                    "id": lugar.get("id"),
                    "nombre": lugar["name"],
                    "region": lugar.get("admin1", ""),
                    "pais": lugar.get("country", ""),
                    "latitud": lugar["latitude"],
                    "longitud": lugar["longitude"],
                    "zona_horaria": lugar.get("timezone", "UTC"),
                }
                for indice, lugar in enumerate(resultados, start=1)
            ],
        }

    except requests.RequestException:
        logger.exception("Error consultando geocodificación")
        raise HTTPException(
            status_code=502,
            detail="No se pudieron consultar las localidades",
        ) from None

    except Exception:
        logger.exception("Error buscando localidades")
        raise HTTPException(
            status_code=500,
            detail="Error interno buscando localidades",
        ) from None


@app.get("/modelo")
def modelo():
    if not MODELO.is_file() or not METADATA.is_file():
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    try:
        with METADATA.open(encoding="utf-8") as archivo:
            info = json.load(archivo)
        return {
            "algoritmo": info["algoritmo"],
            "features": info["features"],
            "target": info["target"],
            "n_filas_entrenamiento": info.get("n_filas"),
        }
    except (OSError, ValueError, KeyError):
        logger.exception("Error al leer metadatos del modelo")
        raise HTTPException(
            status_code=503, detail="Metadatos no disponibles"
        ) from None


@app.get("/prediccion", response_model=PrediccionRespuesta)
def prediccion(
    ubicacion: str = Query(default="Madrid", min_length=2, max_length=100),
    pais: str | None = Query(default="ES", pattern=r"^[A-Za-z]{2}$"),
    resultado: int = Query(default=1, ge=1, le=10),
):
    """Consulta Open-Meteo y aplica el Random Forest del Proyecto II."""
    ubicacion = ubicacion.strip()
    if len(ubicacion) < 2:
        raise HTTPException(status_code=422, detail="La ubicación es demasiado corta")

    logger.info(
        "Solicitada predicción para %s (país=%s, resultado=%d)",
        ubicacion,
        pais,
        resultado,
    )
    try:
        df = predecir_ubicacion(
            ubicacion=ubicacion,
            pais=pais,
            resultado=resultado,
            guardar_csv=False,
        )
        if df.empty:
            raise ValueError("No hay predicciones disponibles")

        df = df.sort_values("time")

        primera = df.iloc[0]
        latitud = float(primera["latitud"])
        longitud = float(primera["longitud"])

        filas = []

        for fila in df.itertuples(index=False):
            instante = pd.Timestamp(fila.time)

            if instante.tzinfo is None:
                raise ValueError("Las predicciones deben incluir zona horaria.")

            instante_utc = instante.tz_convert("UTC")

            estado_solar, altura_sol = calcular_oscuridad(
                latitud=latitud,
                longitud=longitud,
                fecha_utc=instante_utc,
            )

            filas.append(
                PrediccionHora(
                    time=instante_utc.isoformat(),
                    lead_days=int(fila.lead_days),
                    cloud_cover_forecast=float(fila.cloud_cover_forecast),
                    cloud_cover_predicted=float(fila.cloud_cover_predicted),
                    metodo=str(fila.metodo),
                    estado_solar=estado_solar,
                    altura_sol=altura_sol,
                    es_noche_astronomica=(estado_solar == "noche astronómica"),
                )
            )

        return PrediccionRespuesta(
            ubicacion=ubicacion,
            pais=pais.upper() if pais else None,
            zona_horaria=str(primera["zona_horaria"]),
            latitud=float(primera["latitud"]),
            longitud=float(primera["longitud"]),
            total=len(filas),
            predicciones=filas,
            pronostico_desactualizado=bool(
                df.attrs.get("pronostico_desactualizado", False)
            ),
            pronostico_obtenido_en_utc=(
                pd.Timestamp(df.attrs["obtenido_en_utc"]).isoformat()
                if df.attrs.get("obtenido_en_utc") is not None
                else None
            ),
        )
    except (ValueError, FileNotFoundError) as exc:
        logger.warning("Predicción no disponible para %s: %s", ubicacion, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.HTTPError as error:
        codigo_http = error.response.status_code if error.response is not None else None
        if codigo_http == 429:
            logger.warning("Open-Meteo | Límite temporal de peticiones (HTTP 429)")
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "open_meteo_rate_limit",
                    "message": (
                        "Open-Meteo ha limitado temporalmente las peticiones. "
                        "Espera un poco y vuelve a intentarlo."
                    ),
                },
            ) from None
        logger.exception("Error HTTP consultando servicio meteorológico/geocodificación")
        raise HTTPException(
            status_code=502, detail="No se pudo consultar el servicio meteorológico"
        ) from None
    except requests.RequestException:
        logger.exception("Error consultando servicio meteorológico/geocodificación")
        raise HTTPException(
            status_code=502, detail="No se pudo consultar el servicio meteorológico"
        ) from None
    except Exception:
        logger.exception("Error interno generando predicción")
        raise HTTPException(
            status_code=500, detail="Error interno al generar la predicción"
        ) from None


class SolicitudRecomendacion(BaseModel):
    ubicacion: str
    time: str
    zona_horaria: str = "UTC"
    latitud: float
    longitud: float
    cloud_cover_forecast: float
    cloud_cover_predicted: float
    metodo: str
    mock: bool = True
    usar_viirs: bool = True
    usar_lightpollution: bool = False


@app.post("/recomendacion")
def recomendacion(solicitud: SolicitudRecomendacion):
    """Combina una predicción elegida con Astral, fuentes lumínicas e IA."""
    from math import isfinite

    if not solicitud.ubicacion.strip() or solicitud.metodo not in (
        "open_meteo",
        "random_forest",
    ):
        raise HTTPException(status_code=422, detail="Ubicación o método inválido")
    if not (
        isfinite(solicitud.latitud)
        and -90 <= solicitud.latitud <= 90
        and isfinite(solicitud.longitud)
        and -180 <= solicitud.longitud <= 180
    ):
        raise HTTPException(status_code=422, detail="Coordenadas inválidas")
    if not (
        isfinite(solicitud.cloud_cover_forecast)
        and 0 <= solicitud.cloud_cover_forecast <= 100
        and isfinite(solicitud.cloud_cover_predicted)
    ):
        raise HTTPException(status_code=422, detail="Nubosidad inválida")

    # El Random Forest es un regresor: puede devolver valores fuera de [0, 100].
    nubosidad = max(0.0, min(100.0, solicitud.cloud_cover_predicted))
    try:
        instante = pd.Timestamp(solicitud.time)

        if pd.isna(instante) or instante.tzinfo is None:
            raise ValueError("La fecha debe ser válida e incluir una zona horaria.")

        try:
            zona = ZoneInfo(solicitud.zona_horaria)
        except (ZoneInfoNotFoundError, ValueError, TypeError):
            raise ValueError("La zona horaria indicada no es válida.") from None

        # Normalizar el instante para los cálculos astronómicos.
        instante_utc = instante.tz_convert("UTC")

        # Convertir ese mismo instante a la hora local del usuario.
        instante_local = instante_utc.tz_convert(zona)

        fecha_local_texto = instante_local.strftime("%d/%m/%Y a las %H:%M (%Z, UTC%z)")

        logger.info(
            "Fecha de recomendación | UTC=%s | Local=%s | Zona=%s",
            instante_utc.isoformat(),
            instante_local.isoformat(),
            solicitud.zona_horaria,
        )

        datos_viirs = None
        if solicitud.usar_viirs:
            try:
                datos_viirs = consultar_viirs(solicitud.latitud, solicitud.longitud)
            except (OSError, ValueError) as error:
                logger.warning("VIIRS no disponible: %s", error)

        datos_lum = None
        if solicitud.usar_lightpollution:
            try:
                datos_lum = consultar_brillo(solicitud.longitud, solicitud.latitud)
            except (LightPollutionError, ValueError) as error:
                logger.warning(
                    "Light Pollution Map no disponible: %s", type(error).__name__
                )

        resultado = recomendar_observacion(
            nubosidad=nubosidad,
            latitud=solicitud.latitud,
            longitud=solicitud.longitud,
            fecha_utc=instante_utc,
            datos_viirs=datos_viirs,
            datos_lightpollution=datos_lum,
        )
        luna = posicion_lunar(
            instante_utc.to_pydatetime(), solicitud.latitud, solicitud.longitud
        )
        explicacion = explicar_nubosidad(
            ubicacion=solicitud.ubicacion,
            fecha=fecha_local_texto,
            nubosidad_forecast=solicitud.cloud_cover_forecast,
            nubosidad_predicted=nubosidad,
            metodo=solicitud.metodo,
            mock=solicitud.mock,
            recomendacion=resultado["texto"],
        )
        logger.info(
            "Recomendación generada | localidad=%s | modo=%s",
            solicitud.ubicacion,
            "mock" if solicitud.mock else "real",
        )
        return {
            "recomendacion": resultado,
            "explicacion": explicacion,
            "modo_ia": "mock" if solicitud.mock else "nvidia",
            "luna": luna,
        }
    except (ValueError, TypeError) as error:
        logger.warning("Solicitud de recomendación inválida: %s", error)
        raise HTTPException(status_code=422, detail=str(error)) from None

    except AIRateLimitError:
        logger.warning("NVIDIA | Límite de peticiones alcanzado")
        raise HTTPException(
            status_code=429,
            detail=(
                "NVIDIA ha alcanzado su límite de peticiones. "
                "Prueba más tarde o utiliza el modo mock."
            ),
        ) from None

    except AIClientError as error:
        causa = error.__cause__
        tipo_error = type(causa).__name__ if causa else type(error).__name__
        causa_interna = causa.__cause__ if causa else None
        tipo_causa = (
            type(causa_interna).__name__ if causa_interna else "no disponible"
        )
        codigo_http = getattr(causa, "status_code", None)
        logger.error(
            "NVIDIA | Error del proveedor | tipo=%s | codigo_http=%s | tipo_causa=%s",
            tipo_error,
            codigo_http if codigo_http is not None else "no disponible",
            tipo_causa,
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "No se pudo obtener la explicación de NVIDIA. "
                "Puedes utilizar el modo mock."
            ),
        ) from None

    except Exception:
        logger.exception("Error interno generando recomendación")
        raise HTTPException(
            status_code=500, detail="No se pudo generar la recomendación"
        ) from None
