"""Máximos anuales de lluvias de meteoros desde el JSON de Space Calendar.

Fuente: https://space-calendar.lukekorth.com/feed.json?c=meteor-showers
Licencia del proyecto fuente: MIT. Mantener atribución en el README.

El servicio publica *noches de máximo*, no períodos completos de actividad.
No se extrapolan fechas para años ausentes.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from time import time_ns

import requests

from .config import DIRECTORIO_PROYECTO

URL_SPACE_CALENDAR = "https://space-calendar.lukekorth.com/feed.json?c=meteor-showers"
ARCHIVO_CACHE = DIRECTORIO_PROYECTO / "data" / "maximos_meteoros_space_calendar.json"
HORAS_CACHE = 24
FUENTE = "Space Calendar — Luke Korth (licencia MIT)"

# Identificadores estables del catálogo MeteorShowerCal. No contiene fechas.
CODIGOS = {
    "quadrantid": "QUA",
    "lyrid": "LYR",
    "eta aquariid": "ETA",
    "eta aquarid": "ETA",
    "southern delta aquariid": "SDA",
    "delta aquariid": "SDA",
    "delta aquarid": "SDA",
    "perseid": "PER",
    "orionid": "ORI",
    "leonid": "LEO",
    "geminid": "GEM",
    "ursid": "URS",
}


class ErrorMaximosSpaceCalendar(RuntimeError):
    """La fuente remota o su estructura no permite obtener máximos fiables."""


def _fecha(valor):
    """Lee una fecha ISO, incluso si viene como fecha-hora o campo anidado."""
    if isinstance(valor, dict):
        valor = valor.get("dateTime") or valor.get("date") or valor.get("datetime")
    if not isinstance(valor, str):
        return None
    try:
        return date.fromisoformat(valor[:10]).isoformat()
    except ValueError:
        return None


def _codigo(titulo):
    nombre = re.sub(r"[^a-z ]", " ", titulo.lower().replace("æ", "ae"))
    nombre = " ".join(nombre.split())
    # Comprobar el nombre específico antes del genérico (Delta Aquariids).
    for palabra, codigo in sorted(
        CODIGOS.items(), key=lambda p: len(p[0]), reverse=True
    ):
        if palabra in nombre:
            return codigo
    return None


def normalizar_eventos(datos):
    """Validar el formato y devolver los máximos con un esquema único.

    Conserva los eventos no reconocidos fuera del resultado, para evitar asociar
    fechas equivocadas. Si no puede interpretar ninguno, rechaza la descarga.
    """
    if not isinstance(datos, dict) or not isinstance(datos.get("events"), list):
        raise ErrorMaximosSpaceCalendar("El JSON no contiene una lista 'events' válida")
    if not datos["events"]:
        raise ErrorMaximosSpaceCalendar("La fuente no ha proporcionado eventos")
    resultado = []
    for evento in datos["events"]:
        if not isinstance(evento, dict):
            continue
        titulo = evento.get("title") or evento.get("summary") or evento.get("name")
        if not isinstance(titulo, str):
            continue
        if "meteor" not in titulo.lower() and "shower" not in titulo.lower():
            # Es un feed filtrado, pero un título imprevisto no es máximo verificado.
            continue
        codigo = _codigo(titulo)
        inicio = _fecha(
            evento.get("start")
            or evento.get("startDate")
            or evento.get("start_date")
            or evento.get("date")
            or evento.get("startTime")
            or evento.get("start_time")
        )
        if not codigo or not inicio:
            continue
        # Los eventos de máximo son de un día; no se infiere que dure dos noches.
        resultado.append(
            {
                "codigo": codigo,
                "nombre_fuente": titulo,
                "inicio": inicio,
                "fin": inicio,
                "fuente": FUENTE,
                "url_fuente": URL_SPACE_CALENDAR,
            }
        )
    if not resultado:
        raise ErrorMaximosSpaceCalendar(
            "No se identificaron máximos: revisar nombres y fechas del JSON original"
        )
    unicos = {(e["codigo"], e["inicio"]): e for e in resultado}
    return sorted(unicos.values(), key=lambda e: (e["inicio"], e["codigo"]))


def _cache_valida(ruta, horas):
    if not ruta.is_file():
        return False
    modificacion_ns = ruta.stat().st_mtime_ns
    antiguedad = (time_ns() - modificacion_ns) / 1_000_000_000
    return 0 <= antiguedad < horas * 3600


def _leer_cache(ruta):
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        maximos = datos.get("maximos")
        if not isinstance(maximos, list) or not maximos:
            return None
        if not all(
            isinstance(e, dict) and e.get("codigo") and _fecha(e.get("inicio"))
            for e in maximos
        ):
            return None
        return maximos
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def obtener_maximos(
    anio: int, ruta_cache: Path | None = None, horas_cache: int = HORAS_CACHE
):
    """Descargar a demanda, guardar copia y filtrar solo el año solicitado."""
    if not isinstance(anio, int) or not 2020 <= anio <= 2100:
        raise ValueError("El año debe estar entre 2020 y 2100")
    ruta = Path(ruta_cache) if ruta_cache is not None else ARCHIVO_CACHE
    maximos = _leer_cache(ruta)
    pendiente = False
    if maximos is None or not _cache_valida(ruta, horas_cache):
        try:
            respuesta = requests.get(
                URL_SPACE_CALENDAR,
                timeout=20,
                headers={"User-Agent": "Meteora/1.0"},
            )
            respuesta.raise_for_status()
            maximos_nuevos = normalizar_eventos(respuesta.json())
            ruta.parent.mkdir(parents=True, exist_ok=True)
            temporal = ruta.with_suffix(ruta.suffix + ".tmp")
            temporal.write_text(
                json.dumps({"maximos": maximos_nuevos}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporal.replace(ruta)
            maximos = maximos_nuevos
        except (
            requests.RequestException,
            ValueError,
            ErrorMaximosSpaceCalendar,
            OSError,
        ) as exc:
            if maximos is None:
                raise ErrorMaximosSpaceCalendar(
                    "No se pueden obtener máximos de Space Calendar y no hay caché válida"
                ) from exc
            pendiente = True
    filtrados = [e for e in maximos if e["inicio"].startswith(f"{anio}-")]
    return {
        "anio": anio,
        "total": len(filtrados),
        "maximos": filtrados,
        "actualizacion_pendiente": pendiente,
        "fuente": FUENTE,
        "url_fuente": URL_SPACE_CALENDAR,
        "nota": "Solo máximos publicados; no se extrapolan fechas a otros años.",
    }
