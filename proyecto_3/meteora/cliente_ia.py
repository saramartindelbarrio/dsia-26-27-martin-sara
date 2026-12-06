"""Contrato y proveedores para las explicaciones de Meteora."""

import os
import re
from dataclasses import dataclass
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError, RateLimitError

from .config import DIRECTORIO_PROYECTO

load_dotenv(DIRECTORIO_PROYECTO / ".env")


class AIClientError(RuntimeError):
    """El proveedor de IA no pudo completar la explicación."""


class AIRateLimitError(AIClientError):
    """El proveedor ha alcanzado su límite de peticiones."""


@dataclass(frozen=True)
class SolicitudExplicacion:
    ubicacion: str
    fecha: str
    nubosidad_forecast: float
    nubosidad_predicted: float
    metodo: str
    recomendacion: str | None = None

    def __post_init__(self):
        for valor in (self.nubosidad_forecast, self.nubosidad_predicted):
            if not 0 <= valor <= 100:
                raise ValueError("La nubosidad debe estar entre 0 y 100.")
        if self.metodo not in ("open_meteo", "random_forest"):
            raise ValueError(f"Método desconocido: {self.metodo}")


class ClienteIA(Protocol):
    def explicar(self, solicitud: SolicitudExplicacion) -> str:
        """Generar una explicación a partir de una predicción y su contexto."""
        ...


class ClienteMock:
    def explicar(self, solicitud: SolicitudExplicacion) -> str:
        if solicitud.metodo == "open_meteo":
            texto = (
                f"En {solicitud.ubicacion}, para {solicitud.fecha}, Open-Meteo "
                f"prevé un {solicitud.nubosidad_forecast:.1f} % de nubosidad. "
                "Esta es la predicción final de Meteora."
            )
        else:
            texto = (
                f"En {solicitud.ubicacion}, para {solicitud.fecha}, Open-Meteo "
                f"prevé un {solicitud.nubosidad_forecast:.1f} % de nubosidad, "
                f"mientras que Meteora estima un {solicitud.nubosidad_predicted:.1f} % "
                "mediante Random Forest."
            )

        if solicitud.nubosidad_predicted < 30:
            valoracion = "Se espera relativamente poca nubosidad."
        elif solicitud.nubosidad_predicted < 70:
            valoracion = "Puede haber nubes que dificulten la observación."
        else:
            valoracion = "La nubosidad podría dificultar mucho la observación."

        explicacion = f"{texto} {valoracion}"
        if solicitud.recomendacion is not None:
            explicacion += f"\n\n{solicitud.recomendacion}"
        return explicacion


class ClienteNVIDIA:
    def explicar(self, solicitud: SolicitudExplicacion) -> str:
        token = os.getenv("NVIDIA_API_KEY")
        if not token:
            raise ValueError("Falta NVIDIA_API_KEY en el archivo .env.")

        modelo = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
        prompt = crear_prompt(
            solicitud.ubicacion,
            solicitud.fecha,
            solicitud.nubosidad_forecast,
            solicitud.nubosidad_predicted,
            solicitud.metodo,
            recomendacion=solicitud.recomendacion,
        )
        cliente = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=token,
            timeout=60,
            max_retries=2,
        )
        try:
            respuesta = cliente.chat.completions.create(
                model=modelo,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                top_p=0.95,
                max_tokens=600,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                stream=False,
            )
        except RateLimitError as error:
            raise AIRateLimitError(
                "NVIDIA ha alcanzado su límite de peticiones. "
                "Inténtalo más tarde o utiliza el modo mock."
            ) from error
        except OpenAIError as error:
            raise AIClientError(
                "No se pudo obtener una respuesta de NVIDIA."
            ) from error

        eleccion = respuesta.choices[0] if respuesta.choices else None
        texto = eleccion.message.content if eleccion else None
        if not texto or not texto.strip():
            raise ValueError("NVIDIA devolvió una respuesta vacía.")

        texto = texto.strip()
        if getattr(eleccion, "finish_reason", None) == "length":
            cierres = list(re.finditer(r"[.!?](?=\s|$)", texto))
            if not cierres:
                raise AIClientError(
                    "NVIDIA agotó el límite antes de completar una frase."
                )
            texto = texto[: cierres[-1].end()].rstrip()
            texto += "\n\nLa explicación se resumió para evitar dejar una frase incompleta."
        return texto


def elegir_cliente(mock: bool) -> ClienteIA:
    return ClienteMock() if mock else ClienteNVIDIA()


def explicar_nubosidad(
    ubicacion: str,
    fecha: str,
    nubosidad_forecast: float,
    nubosidad_predicted: float,
    metodo: str,
    mock: bool = True,
    recomendacion: str | None = None,
    *,
    cliente: ClienteIA | None = None,
) -> str:
    """Validar la predicción y delegar la explicación en el proveedor elegido."""
    solicitud = SolicitudExplicacion(
        ubicacion=ubicacion,
        fecha=fecha,
        nubosidad_forecast=float(nubosidad_forecast),
        nubosidad_predicted=float(nubosidad_predicted),
        metodo=metodo,
        recomendacion=recomendacion,
    )
    proveedor = cliente if cliente is not None else elegir_cliente(mock)
    return proveedor.explicar(solicitud)


def crear_prompt(
    ubicacion,
    fecha,
    nubosidad_forecast,
    nubosidad_predicted,
    metodo,
    recomendacion=None,
):
    """Preparar la explicación para NVIDIA."""

    if metodo == "open_meteo":
        informacion = (
            f"Nubosidad prevista por Open-Meteo: "
            f"{nubosidad_forecast:.1f} %. "
            "Meteora utiliza directamente esta previsión."
        )

    elif metodo == "random_forest":
        informacion = (
            f"Nubosidad original de Open-Meteo: "
            f"{nubosidad_forecast:.1f} %. "
            f"Nubosidad estimada por el Random Forest "
            f"de Meteora: {nubosidad_predicted:.1f} %."
        )

    else:
        raise ValueError(f"Método desconocido: {metodo}")

    return (
        "Eres Meteora, un asistente especializado "
        "en observación astronómica.\n\n"
        "Tu tarea es explicar si las condiciones previstas "
        "son adecuadas para observar estrellas en una "
        "ubicación y hora determinadas.\n\n"
        "DATOS DE LA CONSULTA:\n"
        f"Ubicación: {ubicacion}\n"
        f"Fecha y hora local: {fecha}\n"
        f"{informacion}\n\n"
        "EVALUACIÓN ASTRONÓMICA CALCULADA:\n"
        f"{recomendacion or 'No disponible'}\n\n"
        "INSTRUCCIONES:\n"
        "1. Responde siempre en español, de forma clara "
        "y con lenguaje sencillo.\n"
        "2. Explica cómo influye la nubosidad en la "
        "observación de estrellas.\n"
        "3. Explica si existe oscuridad astronómica "
        "según la evaluación proporcionada.\n"
        "4. Si hay datos de SQM o Bortle, explica "
        "cómo influye la contaminación lumínica. "
        "Indica que son estimaciones, no mediciones "
        "directas.\n"
        "5. Si hay datos VIIRS, explica que representan "
        "radiancia nocturna detectada por satélite. "
        "No conviertas directamente VIIRS en Bortle.\n"
        "6. Utiliza la evaluación astronómica calculada "
        "para explicar la conclusión final. "
        "No sustituyas sus reglas por criterios inventados.\n"
        "7. Si falta información sobre algún factor, "
        "indica que no se ha evaluado. No inventes "
        "datos de Luna, lluvia, viento o contaminación "
        "lumínica.\n"
        "8. Distingue entre las predicciones de Open-Meteo "
        "y Random Forest. No afirmes que Random Forest "
        "es siempre más preciso.\n"
        "9. Termina con una recomendación breve "
        "para la persona que quiere observar estrellas.\n"
        "10. No garantices que las condiciones "
        "meteorológicas previstas se cumplan.\n"
        "11. Responde en un máximo de 130 palabras. "
        "Usa una o dos frases breves por apartado y "
        "termina siempre las frases. Resume los datos "
        "si hay demasiada información.\n\n"
        "FORMATO OBLIGATORIO:\n"
        "Utiliza Markdown para dar formato a la respuesta.\n"
        "Escribe las fechas en formato DD/MM/AAAA y las horas en formato de 24 horas (HH:MM).\n"
        "Escribe cada título en negrita usando **texto**.\n"
        "Deja una línea en blanco después de cada título "
        "y entre las secciones.\n\n"
        "Sigue exactamente esta estructura:\n\n"
        "**1. Nubosidad**\n\n"
        "Indica el porcentaje previsto y cómo afecta "
        "a la observación.\n\n"
        "**2. Oscuridad astronómica**\n\n"
        "Indica si existe oscuridad suficiente "
        "según Astral.\n\n"
        "**3. Contaminación lumínica**\n\n"
        "Resume SQM, Bortle o VIIRS solo si están "
        "disponibles. Si faltan datos, indícalo.\n\n"
        "**4. Recomendación final**\n\n"
        "Indica claramente si las condiciones son "
        "favorables, intermedias o poco favorables, "
        "basándote en la evaluación calculada.\n\n"
        "Sustituye las instrucciones de cada sección "
        "por la explicación correspondiente. "
        "No añadas introducciones, despedidas "
        "ni información repetida."
    )
