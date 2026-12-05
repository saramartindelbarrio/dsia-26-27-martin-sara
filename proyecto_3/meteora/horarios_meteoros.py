"""Horarios ASTRONÓMICOS aproximados de un radiante de meteoros.

Usa ascensión recta y declinación externas (grados, sistema ecuatorial),
coordenadas y zona horaria del observador, y la elevación solar de Astral.
No usa previsión meteorológica, luminosidad urbana ni ranking de ciudades.

Las coordenadas de la lluvia se consideran fijas durante la noche elegida;
para afinar el resultado se necesitaría corregir la deriva del radiante.
Fuente sugerida: https://meteorshowercal.com/api/docs/ (CC BY 4.0).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from astral import Observer, moon

API_URL = "https://meteorshowercal.com/api/v1/shower"
FUENTE = "MeteorShowerCal (CC BY 4.0): https://meteorshowercal.com/"
FASES_LUNARES = (
    "Luna nueva",
    "Creciente",
    "Cuarto creciente",
    "Gibosa creciente",
    "Luna llena",
    "Gibosa menguante",
    "Cuarto menguante",
    "Menguante",
)


class DatosRadianteNoDisponibles(ValueError):
    """No hay coordenadas suficientes para calcular una franja."""


def _numero(valor, nombre: str, inferior: float, superior: float) -> float:
    if isinstance(valor, bool):
        raise ValueError(f"{nombre}: se esperaba un número")
    try:
        numero = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre}: se esperaba un número") from exc
    if not math.isfinite(numero) or not inferior <= numero <= superior:
        raise ValueError(f"{nombre}: fuera del rango [{inferior}, {superior}]")
    return numero


def _fecha(valor: date | str) -> date:
    if isinstance(valor, datetime):
        raise ValueError("La fecha debe indicarse sin hora")
    if isinstance(valor, date):
        return valor
    try:
        return date.fromisoformat(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError("Fecha inválida; formato YYYY-MM-DD") from exc


def altura_radiante(
    instante_utc: datetime,
    latitud: float,
    longitud: float,
    ascension_recta_grados: float,
    declinacion_grados: float,
) -> float:
    """Altura aproximada del radiante (grados); GMST en UTC, sin astropy.

    La posición ecuatorial se considera fija durante esta noche y no se
    corrige por refracción atmosférica, precesión ni deriva diaria.
    """
    if not isinstance(instante_utc, datetime) or instante_utc.tzinfo is None:
        raise ValueError("El instante debe incluir zona horaria")
    lat = math.radians(_numero(latitud, "Latitud", -90, 90))
    lon = _numero(longitud, "Longitud", -180, 180)
    ra = _numero(ascension_recta_grados, "Ascensión recta (grados)", 0, 360)
    dec = math.radians(_numero(declinacion_grados, "Declinación", -90, 90))

    utc = instante_utc.astimezone(UTC)
    jd = utc.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    gmst = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t
        - t**3 / 38710000.0
    ) % 360.0
    angulo_horario = math.radians((gmst + lon - ra + 180) % 360 - 180)
    seno = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(
        angulo_horario
    )
    return math.degrees(math.asin(max(-1.0, min(1.0, seno))))


def _elevacion_sol(instante_utc: datetime, lat: float, lon: float) -> float:
    """Calcula elevación aparente solar con Astral, instalado en Meteora."""
    try:
        from astral.sun import elevation
    except ImportError as exc:
        raise RuntimeError(
            "Falta Astral: comprueba las dependencias del proyecto"
        ) from exc
    return elevation(Observer(latitude=lat, longitude=lon), instante_utc)


def _fase_lunar(instante_utc: datetime) -> str:
    fase = moon.phase(instante_utc.date())
    indice = int((fase + 1.75) // 3.5) % len(FASES_LUNARES)
    return FASES_LUNARES[indice]


def posicion_lunar(instante: datetime, latitud: float, longitud: float) -> dict:
    """Devuelve la fase aproximada y si la Luna está por encima del horizonte."""
    if instante.tzinfo is None:
        raise ValueError("El instante debe incluir zona horaria")
    instante_utc = instante.astimezone(UTC)
    observador = Observer(latitude=latitud, longitude=longitud)
    return {
        "fase": _fase_lunar(instante_utc),
        "sobre_horizonte": moon.elevation(observador, instante_utc) > 0,
    }


def _resumir_franja(
    inicio: datetime,
    fin: datetime,
    zona: ZoneInfo,
    observador: Observer,
    paso: timedelta,
) -> dict:
    centro = inicio + (fin - inicio) / 2
    sobre_horizonte = timedelta()
    instante = inicio
    while instante < fin:
        siguiente = min(instante + paso, fin)
        if moon.elevation(observador, instante + (siguiente - instante) / 2) > 0:
            sobre_horizonte += siguiente - instante
        instante = siguiente

    return {
        "inicio": inicio.astimezone(zona).isoformat(timespec="minutes"),
        "fin": fin.astimezone(zona).isoformat(timespec="minutes"),
        "duracion_minutos": round((fin - inicio).total_seconds() / 60),
        "luna": {
            "fase": _fase_lunar(centro),
            "minutos_sobre_horizonte": round(sobre_horizonte.total_seconds() / 60),
        },
    }


def calcular_horarios(
    fecha_local: date | str,
    latitud: float,
    longitud: float,
    zona_horaria: str,
    ascension_recta_grados: float,
    declinacion_grados: float,
    *,
    paso_minutos: int = 30,
    umbral_radiante_grados: float = 20.0,
    elevacion_sol_fn=None,
) -> dict:
    """Evalúa la noche que empieza en `fecha_local` (18:00 a 12:00).

    Cada muestra representa el centro de un intervalo de `paso_minutos`.
    Intervalos favorables: Sol <= -18° y radiante >= umbral.
    Se devuelve la hora local con su offset, para evitar ambigüedad DST.
    """
    fecha = _fecha(fecha_local)
    lat = _numero(latitud, "Latitud", -90, 90)
    lon = _numero(longitud, "Longitud", -180, 180)
    ra = _numero(ascension_recta_grados, "Ascensión recta (grados)", 0, 360)
    dec = _numero(declinacion_grados, "Declinación", -90, 90)
    umbral = _numero(umbral_radiante_grados, "Umbral del radiante", 0, 90)
    if (
        not isinstance(paso_minutos, int)
        or isinstance(paso_minutos, bool)
        or not 1 <= paso_minutos <= 60
        or 60 % paso_minutos
    ):
        raise ValueError("paso_minutos debe dividir 60 y estar entre 1 y 60")
    try:
        zona = ZoneInfo(zona_horaria)
    except (ZoneInfoNotFoundError, TypeError, ValueError) as exc:
        raise ValueError("Zona horaria IANA inválida") from exc

    inicio_local = datetime(fecha.year, fecha.month, fecha.day, 18, tzinfo=zona)
    fin_fecha = fecha + timedelta(days=1)
    fin_local = datetime(
        fin_fecha.year, fin_fecha.month, fin_fecha.day, 12, tzinfo=zona
    )
    inicio_utc = inicio_local.astimezone(UTC)
    fin_utc = fin_local.astimezone(UTC)
    solar = elevacion_sol_fn if elevacion_sol_fn is not None else _elevacion_sol

    muestras = []
    paso = timedelta(minutes=paso_minutos)
    instante = inicio_utc
    while instante < fin_utc:
        siguiente = min(instante + paso, fin_utc)
        centro = instante + (siguiente - instante) / 2
        alt_sol = float(solar(centro, lat, lon))
        if not math.isfinite(alt_sol):
            raise ValueError("Elevación solar inválida")
        alt_radiante = altura_radiante(centro, lat, lon, ra, dec)
        oscuridad = alt_sol <= -18.0
        radiante_elevado = alt_radiante >= umbral
        muestras.append(
            {
                "desde": instante.astimezone(zona).isoformat(timespec="minutes"),
                "hasta": siguiente.astimezone(zona).isoformat(timespec="minutes"),
                "desde_utc": instante.isoformat(timespec="minutes"),
                "hasta_utc": siguiente.isoformat(timespec="minutes"),
                "altura_radiante_grados": round(alt_radiante, 1),
                "elevacion_solar_grados": round(alt_sol, 1),
                "oscuridad_astronomica": oscuridad,
                "radiante_favorable": radiante_elevado,
                "franja_favorable": oscuridad and radiante_elevado,
                "_inicio": instante,
                "_fin": siguiente,
            }
        )
        instante = siguiente

    franjas = []
    observador = Observer(latitude=lat, longitude=lon)
    comienzo = None
    final = None
    for muestra in muestras:
        if muestra["franja_favorable"]:
            if comienzo is None:
                comienzo = muestra["_inicio"]
            final = muestra["_fin"]
        elif comienzo is not None:
            franjas.append(_resumir_franja(comienzo, final, zona, observador, paso))
            comienzo = final = None
    if comienzo is not None:
        franjas.append(_resumir_franja(comienzo, final, zona, observador, paso))

    for muestra in muestras:
        del muestra["_inicio"]
        del muestra["_fin"]
    return {
        "fecha_local": fecha.isoformat(),
        "zona_horaria": zona_horaria,
        "latitud": lat,
        "longitud": lon,
        "ascension_recta_grados": ra,
        "declinacion_grados": dec,
        "umbral_radiante_grados": umbral,
        "paso_minutos": paso_minutos,
        "horas_oscuridad_astronomica": round(
            sum(
                (
                    datetime.fromisoformat(x["hasta_utc"])
                    - datetime.fromisoformat(x["desde_utc"])
                ).total_seconds()
                / 3600
                for x in muestras
                if x["oscuridad_astronomica"]
            ),
            2,
        ),
        "horas_favorables": round(sum(x["duracion_minutos"] for x in franjas) / 60, 2),
        "franjas_favorables": franjas,
        "muestras": muestras,
        "mensaje": (
            "Hay intervalos con oscuridad astronómica y el radiante elevado."
            if franjas
            else "No hay intervalos que cumplan ambos criterios esa noche."
        ),
        "advertencia": (
            "Franjas geométricas por oscuridad solar y altura del radiante. La fase y la altura "
            "lunares son aproximadas. El relieve, la luz artificial y la deriva del radiante "
            "quedan fuera del cálculo."
        ),
    }


def _coordenada(objeto: dict, nombres: tuple[str, ...]):
    for nombre in nombres:
        valor = objeto.get(nombre)
        if isinstance(valor, (float, int)) and not isinstance(valor, bool):
            return valor
    return None


def extraer_radiante(respuesta: dict) -> dict:
    """Extrae RA/Dec de un detalle API cuando estén presentes EN GRADOS.

    No convierte horas de ascensión recta ni interpreta campos ambiguos.
    El esquema de detalle puede evolucionar; fallamos con error explícito.
    """
    if not isinstance(respuesta, dict):
        raise DatosRadianteNoDisponibles("Detalle astronómico inválido")
    candidatos = [respuesta]
    shower = respuesta.get("shower")
    if isinstance(shower, dict):
        candidatos.append(shower)
    for objeto in tuple(candidatos):
        rad = objeto.get("radiant")
        if isinstance(rad, dict):
            candidatos.append(rad)
    for objeto in candidatos:
        ra = _coordenada(objeto, ("ra", "raDeg", "ra_deg", "radiantRa", "radiantRA"))
        dec = _coordenada(
            objeto, ("dec", "decDeg", "dec_deg", "radiantDec", "radiantDEC")
        )
        if ra is not None and dec is not None:
            try:
                ra = _numero(ra, "RA", 0, 360)
                dec = _numero(dec, "Dec", -90, 90)
            except ValueError as exc:
                raise DatosRadianteNoDisponibles(
                    "Coordenadas del radiante inválidas"
                ) from exc
            return {"ascension_recta_grados": ra, "declinacion_grados": dec}
    raise DatosRadianteNoDisponibles(
        "La respuesta no incluye RA y Dec numéricas en grados. "
        "Consulta los campos publicados por la fuente antes de calcular horarios."
    )


def descargar_radiante(codigo: str, *, sesion=None) -> dict:
    """Obtiene SOLO los elementos astronómicos de la ficha del evento.

    No consulta nubosidad ni utiliza la recomendación de la API externa.
    """
    if not isinstance(codigo, str) or len(codigo) != 3 or not codigo.isalpha():
        raise ValueError("Se necesita el código IAU de tres letras (ej. GEM)")
    cliente = sesion if sesion is not None else requests
    try:
        resp = cliente.get(
            f"{API_URL}/{codigo.upper()}",
            timeout=15,
            headers={
                "User-Agent": "Meteora-educational/1.0 (https://meteorshowercal.com/)"
            },
        )
        resp.raise_for_status()
        datos = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise DatosRadianteNoDisponibles(
            "No se pudo consultar la fuente astronómica"
        ) from exc
    return {"codigo": codigo.upper(), **extraer_radiante(datos), "fuente": FUENTE}


def calcular_desde_api(
    codigo: str,
    fecha_local: date | str,
    latitud: float,
    longitud: float,
    zona_horaria: str,
    *,
    sesion=None,
) -> dict:
    """Atajo sin acoplarse a FastAPI, geocodificación ni al dashboard."""
    radiante = descargar_radiante(codigo, sesion=sesion)
    resultado = calcular_horarios(
        fecha_local,
        latitud,
        longitud,
        zona_horaria,
        radiante["ascension_recta_grados"],
        radiante["declinacion_grados"],
    )
    return {"codigo": radiante["codigo"], "fuente": radiante["fuente"], **resultado}
