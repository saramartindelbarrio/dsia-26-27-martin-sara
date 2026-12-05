import logging
import math
import os

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()

URL_API = "https://www.lightpollutionmap.info/api/queryraster"


class LightPollutionError(Exception):
    """Error al consultar Light Pollution Map."""


def convertir_a_sqm(brillo_artificial):
    """Convertir brillo artificial (mcd/m²) a SQM estimado."""
    brillo = float(brillo_artificial)

    if not math.isfinite(brillo) or brillo < 0:
        raise ValueError("El brillo artificial debe ser válido y no negativo.")

    return math.log10((brillo + 0.171168465) / 108000000) / -0.4


def consultar_brillo(longitud, latitud):
    """Consultar brillo artificial y calcular SQM estimado."""

    longitud = float(longitud)
    latitud = float(latitud)

    if not (
        math.isfinite(longitud)
        and math.isfinite(latitud)
        and -180 <= longitud <= 180
        and -90 <= latitud <= 90
    ):
        logger.warning("Coordenadas geográficas no válidas")
        raise ValueError("Coordenadas geográficas no válidas.")

    api_key = os.getenv("LIGHTPOLLUTIONMAP_API_KEY")

    if not api_key:
        logger.error("Falta LIGHTPOLLUTIONMAP_API_KEY")
        raise LightPollutionError("Falta LIGHTPOLLUTIONMAP_API_KEY en el archivo .env.")

    parametros = {
        "ql": "sb_2025",
        "qt": "point",
        "qd": f"{longitud},{latitud}",
        "key": api_key,
    }

    logger.info(
        "Consultando Light Pollution Map | capa=%s | lon=%s | lat=%s",
        "sb_2025",
        longitud,
        latitud,
    )

    try:
        respuesta = requests.get(
            URL_API,
            params=parametros,
            timeout=20,
        )
        respuesta.raise_for_status()

    except requests.RequestException as error:
        # No registrar la URL completa: contiene la API key.
        logger.error(
            "Error HTTP al consultar Light Pollution Map: %s",
            type(error).__name__,
        )
        raise LightPollutionError(
            "No se pudo consultar la API de Light Pollution Map."
        ) from None

    contenido = respuesta.text.strip()

    errores = (
        "Invalid or missing authentication",
        "Invalid authentication",
        "Daily quota exceeded",
        "Invalid request",
        "Invalid topology",
        "Error.",
    )

    if any(contenido.startswith(error) for error in errores):
        if contenido.startswith("Daily quota exceeded"):
            logger.warning("Light Pollution Map | Cuota diaria agotada")

            raise LightPollutionError(
                "Se ha alcanzado el límite diario de Light Pollution Map."
            )

        logger.error("Light Pollution Map | Respuesta de error del proveedor")

        raise LightPollutionError(
            "Light Pollution Map no ha podido completar la consulta."
        )

    try:
        brillo = float(contenido)
        sqm = convertir_a_sqm(brillo)

    except (ValueError, OverflowError):
        logger.error("Light Pollution Map devolvió un valor no válido")
        raise LightPollutionError(
            "La API no devolvió un valor válido de brillo artificial."
        ) from None

    logger.info(
        "Consulta completada | brillo=%.4f mcd/m² | SQM=%.2f",
        brillo,
        sqm,
    )

    bortle, descripcion = clasificar_bortle(sqm)

    return {
        "fuente": "Light Pollution Map",
        "capa": "sb_2025",
        "brillo_artificial_mcd_m2": brillo,
        "sqm_estimado": round(sqm, 2),
        "bortle_aproximado": bortle,
        "clase_bortle": descripcion,
    }


def clasificar_bortle(sqm):
    """Devolver clase Bortle y descripción aproximadas."""
    sqm = float(sqm)

    if not math.isfinite(sqm):
        raise ValueError("El SQM debe ser válido.")

    if sqm >= 21.99:
        return "1", "Cielo oscuro excelente"
    if sqm >= 21.89:
        return "2", "Cielo verdaderamente oscuro"
    if sqm >= 21.69:
        return "3", "Cielo rural"
    if sqm >= 20.49:
        return "4", "Transición rural/suburbana"
    if sqm >= 19.5:
        return "5", "Cielo suburbano"
    if sqm >= 18.94:
        return "6", "Cielo suburbano luminoso"
    if sqm >= 18.38:
        return "7", "Transición suburbana/urbana"

    return "8-9", "Cielo urbano"
