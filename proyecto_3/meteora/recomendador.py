"""Recomendador astronómico basado en reglas (no altera el Random Forest)."""

import math
from dataclasses import dataclass

import pandas as pd

BORTLE_MUY_ALTO = 8


@dataclass(frozen=True)
class ValoracionObservacion:
    nivel: str
    titulo: str
    motivo: str
    separador: str = ": "
    motivo_adicional: str = ""

    @property
    def conclusion(self) -> str:
        return f"{self.titulo}{self.separador}{self.motivo}"

    @property
    def resumen(self) -> str:
        return self.motivo[:1].upper() + self.motivo[1:] + self.motivo_adicional


def clase_bortle_inferior(datos_luz: dict | None) -> int | None:
    if datos_luz is None:
        return None
    clase = int(str(datos_luz["bortle_aproximado"]).split("-")[0])
    if not 1 <= clase <= 9:
        raise ValueError("Clase Bortle no válida.")
    return clase


def valorar_observacion(
    estado: str, nubosidad: float, clase_bortle: int | None
) -> ValoracionObservacion:
    luz_muy_alta = clase_bortle is not None and clase_bortle >= BORTLE_MUY_ALTO
    if estado != "noche astronómica":
        return ValoracionObservacion(
            "desfavorable",
            "No es noche astronómica",
            "Espera a que termine el crepúsculo para observar objetos débiles.",
            ". ",
        )
    if nubosidad >= 70:
        return ValoracionObservacion(
            "desfavorable",
            "Poco favorable",
            "la nubosidad elevada dificultará la observación.",
            motivo_adicional=" La luz artificial también limita la visibilidad de objetos débiles."
            if luz_muy_alta
            else "",
        )
    if luz_muy_alta:
        return ValoracionObservacion(
            "desfavorable",
            "Poco favorable para estrellas y objetos débiles",
            "contaminación lumínica muy elevada.",
        )
    if nubosidad > 30:
        motivo = "la nubosidad puede dificultar la observación."
        if clase_bortle is not None and clase_bortle >= 6:
            motivo += " Además, la contaminación lumínica limita la visibilidad de objetos débiles."
        return ValoracionObservacion("intermedia", "Condiciones intermedias", motivo)
    if clase_bortle is None:
        return ValoracionObservacion(
            "favorable",
            "Nubosidad favorable y oscuridad astronómica",
            "No se dispone de una clasificación Bortle; la contaminación lumínica no está evaluada.",
            ". ",
        )
    if clase_bortle <= 3:
        return ValoracionObservacion(
            "favorable",
            "Condiciones favorables",
            "poca nubosidad, oscuridad astronómica y baja contaminación lumínica estimada.",
        )
    if clase_bortle <= 5:
        return ValoracionObservacion(
            "intermedia",
            "Condiciones favorables para objetos brillantes",
            "con limitaciones para objetos débiles por contaminación lumínica.",
            ", ",
        )
    return ValoracionObservacion(
        "intermedia",
        "Observación limitada por contaminación lumínica",
        "Pueden observarse objetos brillantes, pero será difícil distinguir objetos débiles.",
        ". ",
    )


def calcular_oscuridad(latitud, longitud, fecha_utc):
    """Clasifica la altura solar. Requiere astral instalado."""
    from astral import Observer
    from astral.sun import elevation

    fecha = pd.Timestamp(fecha_utc)
    if fecha.tzinfo is None:
        raise ValueError("La fecha de observación debe incluir zona horaria.")
    altura = float(
        elevation(
            Observer(latitude=float(latitud), longitude=float(longitud)),
            fecha.to_pydatetime(),
        )
    )
    if altura <= -18:
        estado = "noche astronómica"
    elif altura < 0:
        estado = "crepúsculo"
    else:
        estado = "día"
    return estado, round(altura, 2)


def recomendar_observacion(
    nubosidad, latitud, longitud, fecha_utc, datos_viirs=None, datos_lightpollution=None
):
    """Combinar nubosidad, oscuridad y radiancia VIIRS."""

    nubosidad = float(nubosidad)

    if not math.isfinite(nubosidad) or not 0 <= nubosidad <= 100:
        raise ValueError("La nubosidad debe estar entre 0 y 100.")

    estado, altura_sol = calcular_oscuridad(latitud, longitud, fecha_utc)

    # La conclusión se calculará después de procesar
    # la contaminación lumínica para valorar todos los factores.
    # Información de contaminación lumínica
    if datos_viirs is None:
        texto_viirs = "Radiancia VIIRS no disponible."
    else:
        radiancia = float(datos_viirs["radiancia"])

        if not math.isfinite(radiancia):
            raise ValueError("Radiancia VIIRS no válida.")

        texto_viirs = (
            f"Radiancia nocturna VIIRS: "
            f"{radiancia:.2f} nW/cm²/sr. "
            f"Fuente: {datos_viirs['fuente']}, "
            f"año {datos_viirs['anio']}. "
            "Es iluminación detectada desde satélite, "
            "no una clase Bortle ni una medida directa "
            "del brillo del cielo."
        )

    # Información de Light Pollution Map
    if datos_lightpollution is None:
        texto_lightpollution = "SQM y clase Bortle no disponibles."
    else:
        sqm = float(datos_lightpollution["sqm_estimado"])

        if not math.isfinite(sqm):
            raise ValueError("SQM estimado no válido.")

        bortle = datos_lightpollution["bortle_aproximado"]
        descripcion = datos_lightpollution["clase_bortle"]

        texto_lightpollution = (
            f"SQM estimado: {sqm:.2f} mag/arcsec². "
            f"Bortle aproximado: {bortle} "
            f"({descripcion}). "
            "Valores orientativos calculados mediante "
            "un modelo de brillo artificial del cielo, "
            "no mediciones directas."
        )

    clase_bortle = clase_bortle_inferior(datos_lightpollution)
    conclusion = valorar_observacion(estado, nubosidad, clase_bortle).conclusion

    texto = (
        f"Oscuridad: {estado} "
        f"(altura solar {altura_sol:.2f}°). "
        f"Nubosidad estimada: {nubosidad:.1f} %. "
        f"{texto_lightpollution} "
        f"{texto_viirs} "
        f"Recomendación: {conclusion}"
    )

    return {
        "estado": estado,
        "altura_sol": altura_sol,
        "nubosidad": nubosidad,
        "datos_viirs": datos_viirs,
        "datos_lightpollution": datos_lightpollution,
        "conclusion": conclusion,
        "texto": texto,
    }
