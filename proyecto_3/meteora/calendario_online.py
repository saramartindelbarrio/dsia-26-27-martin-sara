"""Catálogo de lluvias descargado de MeteorShowerCal y almacenado como CSV.

La fuente expone ventanas de actividad anuales (MM-DD), NO fechas exactas
para cada máximo futuro. El código nunca inventa esas fechas.

Datos: https://meteorshowercal.com/api/docs/ (CC BY 4.0).
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests

from .config import DIRECTORIO_PROYECTO

FUENTE_URL = "https://meteorshowercal.com/api/v1/showers"
ATRIBUCION = "MeteorShowerCal (CC BY 4.0): https://meteorshowercal.com/"
LICENCIA_URL = "https://creativecommons.org/licenses/by/4.0/"
CSV_PREDETERMINADO = DIRECTORIO_PROYECTO / "data" / "meteor_shower_calendar.csv"
COLUMNAS = [
    "codigo",
    "nombre",
    "inicio_mmdd",
    "fin_mmdd",
    "maximo_fecha",
    "declinacion_radiante",
    "zhr_ideal",
    "url_evento",
    "fuente_url",
    "fecha_descarga_utc",
]


class ErrorCalendario(RuntimeError):
    """No se puede obtener un calendario válido."""


def _mes_dia(valor: object) -> str:
    if not isinstance(valor, str):
        raise ValueError("El período de actividad no tiene formato MM-DD")
    try:
        datetime.strptime("2000-" + valor, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Fecha MM-DD inválida: {valor!r}") from exc
    return valor


def _declinacion(registro: dict) -> str:
    """Admite variantes de nombres documentales; sin valor devuelve vacío."""
    radiant = registro.get("radiant")
    candidatos = [
        radiant.get("dec") if isinstance(radiant, dict) else None,
        radiant.get("declination") if isinstance(radiant, dict) else None,
        registro.get("radiantDec"),
        registro.get("dec"),
        registro.get("declination"),
        registro.get("decDeg"),
    ]
    for valor in candidatos:
        if isinstance(valor, (float, int)) and not isinstance(valor, bool):
            if math.isfinite(float(valor)) and -90 <= float(valor) <= 90:
                return str(float(valor))
    return ""


def transformar_respuesta(
    datos: dict, descargado_en: datetime | None = None
) -> list[dict]:
    """Normaliza la respuesta online sin crear máximos inexistentes."""
    if not isinstance(datos, dict) or not isinstance(datos.get("showers"), list):
        raise ErrorCalendario("La fuente no ha devuelto un catálogo válido")
    descargado_en = descargado_en or datetime.now(UTC)
    marca = descargado_en.astimezone(UTC).isoformat()
    resultado = []
    for shower in datos["showers"]:
        if not isinstance(shower, dict):
            continue
        activo = shower.get("active") or {}
        if not isinstance(activo, dict):
            continue
        codigo = shower.get("code")
        nombre = shower.get("name")
        if (
            not isinstance(codigo, str)
            or not codigo.isalpha()
            or not isinstance(nombre, str)
            or not nombre.strip()
        ):
            continue
        try:
            inicio = _mes_dia(activo.get("start"))
            fin = _mes_dia(activo.get("end"))
        except ValueError:
            continue
        zhr = shower.get("zhr")
        zhr = (
            str(zhr)
            if isinstance(zhr, (int, float)) and not isinstance(zhr, bool)
            else ""
        )
        resultado.append(
            {
                "codigo": codigo.upper(),
                "nombre": nombre.strip(),
                "inicio_mmdd": inicio,
                "fin_mmdd": fin,
                "maximo_fecha": "",  # La lista pública NO da un pico anual exacto.
                "declinacion_radiante": _declinacion(shower),
                "zhr_ideal": zhr,
                "url_evento": str(shower.get("url") or ""),
                "fuente_url": FUENTE_URL,
                "fecha_descarga_utc": marca,
            }
        )
    if not resultado:
        raise ErrorCalendario("No se encontraron lluvias con fechas válidas")
    return sorted(resultado, key=lambda x: (x["inicio_mmdd"], x["codigo"]))


def descargar_calendario(
    *, sesion=None, destino: Path | str = CSV_PREDETERMINADO
) -> list[dict]:
    """Consulta Internet, valida y guarda el CSV de forma atómica."""
    cliente = sesion if sesion is not None else requests
    try:
        respuesta = cliente.get(
            FUENTE_URL,
            timeout=15,
            headers={
                "User-Agent": "Meteora-educational/1.0 (https://meteorshowercal.com/)"
            },
        )
        respuesta.raise_for_status()
        filas = transformar_respuesta(respuesta.json())
    except (requests.RequestException, ValueError, TypeError) as exc:
        raise ErrorCalendario("No se pudo descargar el calendario astronómico") from exc
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    nombre_temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=destino.parent,
            prefix="calendario_",
            suffix=".tmp",
            delete=False,
        ) as archivo:
            nombre_temporal = archivo.name
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
            escritor.writeheader()
            escritor.writerows(filas)
        os.replace(nombre_temporal, destino)
    finally:
        if nombre_temporal and os.path.exists(nombre_temporal):
            os.remove(nombre_temporal)
    return filas


def leer_csv(ruta: Path | str = CSV_PREDETERMINADO) -> list[dict]:
    with Path(ruta).open("r", encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        if not set(COLUMNAS).issubset(lector.fieldnames or []):
            raise ErrorCalendario("CSV sin las columnas necesarias")
        filas = list(lector)
    if not filas:
        raise ErrorCalendario("El CSV está vacío")
    return filas


def obtener_calendario(
    *,
    ruta: Path | str = CSV_PREDETERMINADO,
    dias_actualizacion: int = 7,
    sesion=None,
) -> dict:
    """Actualiza el CSV cuando caduca y conserva copia si Internet falla."""
    ruta = Path(ruta)
    caducado = (
        not ruta.is_file()
        or datetime.now(UTC).timestamp() - ruta.stat().st_mtime
        >= timedelta(days=dias_actualizacion).total_seconds()
    )
    aviso = None
    if caducado:
        try:
            descargar_calendario(sesion=sesion, destino=ruta)
        except ErrorCalendario:
            if not ruta.is_file():
                raise
            aviso = "No se pudo actualizar Internet; se muestra la copia local."
    try:
        filas = leer_csv(ruta)
    except (OSError, ErrorCalendario) as exc:
        raise ErrorCalendario("No hay un CSV local válido") from exc
    return {
        "lluvias": filas,
        "total": len(filas),
        "actualizacion_pendiente": aviso is not None,
        "aviso": aviso,
        "atribucion": ATRIBUCION,
        "licencia": LICENCIA_URL,
        "nota": (
            "Las fechas MM-DD son períodos recurrentes de actividad; "
            "NO son fechas oficiales de máximos para el año actual."
        ),
    }


def periodos_en_anio(lluvia: dict, anio: int) -> list[dict]:
    """Convierte ventanas MM-DD en intervalos anuales, incluidos cruces de año.

    La fecha es orientativa; la fuente no proporciona un máximo anual exacto.
    """

    def fecha(mmdd, year):
        mes, dia = map(int, mmdd.split("-"))
        # Febrero 29 en año no bisiesto no se inventa como fecha posible.
        return date(year, mes, dia)

    resultado = []
    for inicial in (anio - 1, anio):
        try:
            inicio = fecha(lluvia["inicio_mmdd"], inicial)
            fin = fecha(lluvia["fin_mmdd"], inicial)
            if fin < inicio:
                fin = fecha(lluvia["fin_mmdd"], inicial + 1)
        except ValueError:
            continue
        if inicio.year <= anio <= fin.year:
            resultado.append({"inicio": inicio.isoformat(), "fin": fin.isoformat()})
    return resultado
