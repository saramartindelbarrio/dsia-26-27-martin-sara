"""Portada de Meteora y acceso a sus dos herramientas."""

import base64
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from observacion import (
    API_BASE_URL,
    consultar_api,
    mostrar_calendario,
    mostrar_predicciones,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@st.cache_data(show_spinner=False)
def preparar_imagen(ruta: str) -> str:
    """Prepara una fotografía 16:9 para la portada."""
    with Image.open(ruta) as original:
        imagen = ImageOps.fit(
            original.convert("RGB"), (960, 540), method=Image.Resampling.LANCZOS
        )
        buffer = BytesIO()
        imagen.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def mostrar_foto(ruta: Path, descripcion: str) -> None:
    if ruta.is_file():
        imagen = preparar_imagen(str(ruta))
        st.html(
            f'<img class="foto-tarjeta" src="data:image/jpeg;base64,{imagen}" '
            f'alt="{descripcion}">'
        )


def aplicar_estilo() -> None:
    """Añade el fondo estrellado al tema nativo de Streamlit."""
    st.html(
        """
        <style>
        .stApp {
            background-image:
                radial-gradient(circle at 5% 10%, #a78bfa88 0 1px, transparent 1.6px),
                radial-gradient(circle at 14% 34%, #a78bfa55 0 1px, transparent 1.6px),
                radial-gradient(circle at 9% 91%, #a78bfa88 0 .8px, transparent 1.4px),
                radial-gradient(circle at 23% 72%, #c4b5fd88 0 1.2px, transparent 1.8px),
                radial-gradient(circle at 32% 18%, #a78bfa88 0 1px, transparent 1.6px),
                radial-gradient(circle at 41% 55%, #c4b5fd55 0 1px, transparent 1.6px),
                radial-gradient(circle at 49% 89%, #a78bfa88 0 1.2px, transparent 1.8px),
                radial-gradient(circle at 58% 27%, #c4b5fd55 0 1px, transparent 1.6px),
                radial-gradient(circle at 66% 64%, #a78bfa55 0 1px, transparent 1.6px),
                radial-gradient(circle at 74% 12%, #c4b5fd88 0 1.2px, transparent 1.8px),
                radial-gradient(circle at 82% 83%, #a78bfa88 0 1px, transparent 1.6px),
                radial-gradient(circle at 91% 42%, #c4b5fd88 0 1px, transparent 1.6px),
                radial-gradient(circle at 97% 70%, #a78bfa88 0 1.2px, transparent 1.8px);
            background-attachment: fixed;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1080px;
            margin-inline: auto;
            padding-top: 2rem;
        }
        [data-testid="stMain"] [data-testid="stMainBlockContainer"] :is(h1, h2, h3, h4, h5, h6),
        [data-testid="stExpander"] summary p {
            color: #d8b4fe;
            color: light-dark(#5b2992, #d8b4fe);
        }
        .stApp
        :is([data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"]):not(:where(.st-key-calendario_meteoros *)):enabled {
            background: #c4b5fd;
            border-color: #c4b5fd;
            color: #17112e;
        }
        .stApp
        :is([data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"]):not(:where(.st-key-calendario_meteoros *)):enabled:is(:hover, :focus-visible) {
            background: #ddd6fe;
            border-color: #ddd6fe;
        }
        </style>
        """
    )


def portada() -> None:
    st.html(
        """
        <style>
        .meteora-hero {
            text-align: center;
            padding: 1rem 0 1.6rem;
        }
        .meteora-hero h1 {
            font-size: clamp(2.4rem, 5vw, 4rem);
            margin: 0;
            line-height: 1.15;
        }
        .meteora-hero p { margin: .55rem 0 0; }
        .st-key-tarjeta_prediccion,
        .st-key-tarjeta_estrellas {
            background: linear-gradient(145deg, #17172f, #0d142b);
            border: 1px solid #6d5a94;
            border-radius: 1.25rem;
            color: #f5f3ff;
            color-scheme: dark;
            padding: 1.25rem;
        }
        .foto-tarjeta {
            display: block;
            width: 100%;
            aspect-ratio: 16 / 9;
            object-fit: cover;
            border-radius: .8rem;
        }
        .titulo-tarjeta {
            font-size: 1.45rem;
            line-height: 1.25;
            margin: 0;
            padding: 0;
        }
        .descripcion-tarjeta {
            color: #ddd6fe;
            margin: .45rem 0 0;
        }
        :is(.st-key-tarjeta_prediccion, .st-key-tarjeta_estrellas) button {
            min-height: 2.875rem;
        }
        </style>
        <div class="meteora-hero">
            <h1>🌙 Meteora</h1>
            <p>Planifica tu próxima noche de observación.</p>
        </div>
        """
    )

    izquierda, derecha = st.columns(2, gap="large")
    with izquierda, st.container(key="tarjeta_prediccion"):
        mostrar_foto(ASSETS_DIR / "tarjeta_estrellas.avif", "Cielo estrellado")
        st.html(
            '<h2 class="titulo-tarjeta">Predicciones</h2>'
            '<p class="descripcion-tarjeta">Consulta la nubosidad y las mejores '
            "horas de oscuridad astronómica en tu localidad.</p>"
        )
        if st.button(
            "Ver predicciones",
            key="abrir_predicciones",
            type="primary",
            width="stretch",
        ):
            st.switch_page(pagina_prediccion)

    with derecha, st.container(key="tarjeta_estrellas"):
        mostrar_foto(ASSETS_DIR / "tarjeta_lluvia_estrellas.jpg", "Lluvia de meteoros")
        st.html(
            '<h2 class="titulo-tarjeta">Lluvia de estrellas</h2>'
            '<p class="descripcion-tarjeta">Consulta cuándo hay lluvias de meteoros '
            "y a qué hora puedes observarlas.</p>"
        )
        if st.button(
            "Ver calendario", key="abrir_calendario", type="primary", width="stretch"
        ):
            st.switch_page(pagina_estrellas)

    st.page_link(
        pagina_estado,
        label="Consultar estado del servicio",
        icon=":material/monitor_heart:",
    )


def mostrar_estado_sistema() -> None:
    """Muestra salud, metadatos del modelo y métricas agregadas de FastAPI."""
    st.title("Estado del sistema")
    st.write(
        "Disponibilidad de la API, estado del modelo y métricas agregadas del proceso."
    )
    st.caption(f"Backend: `{API_BASE_URL}`")

    if st.button(
        "Actualizar estado",
        type="primary",
        key="actualizar_estado_sistema",
    ):
        st.rerun()

    respuestas = {}
    for nombre, ruta in (
        ("salud", "/health"),
        ("modelo", "/modelo"),
        ("metricas", "/metrics"),
    ):
        try:
            respuestas[nombre] = consultar_api(ruta)
        except RuntimeError as error:
            respuestas[nombre] = None
            st.error(f"No se pudo consultar `{ruta}`: {error}")

    salud = respuestas["salud"] or {}
    modelo = respuestas["modelo"] or {}
    metricas = respuestas["metricas"] or {}
    api_activa = salud.get("status") == "ok"
    modelo_disponible = bool(salud.get("modelo_disponible"))

    estado, artefacto, algoritmo = st.columns(3)
    estado.metric("API", "Activa" if api_activa else "No disponible")
    artefacto.metric(
        "Modelo", "Disponible" if modelo_disponible else "No disponible"
    )
    algoritmo.metric("Algoritmo", modelo.get("algoritmo", "No disponible"))

    peticiones, errores, latencia = st.columns(3)
    peticiones.metric("Peticiones atendidas", metricas.get("requests_total", "—"))
    errores.metric(
        "Respuestas de error (HTTP)", metricas.get("errors_total", "—")
    )
    latencia_ms = metricas.get("average_latency_ms")
    latencia.metric(
        "Latencia media",
        f"{latencia_ms:.1f} ms" if isinstance(latencia_ms, (int, float)) else "—",
    )

    if metricas:
        st.caption(
            f"Errores: {metricas.get('error_rate_percent', '—')} % · "
            f"Tiempo activo: {metricas.get('uptime_seconds', '—')} s · "
            f"Inicio UTC: {metricas.get('started_at_utc', 'No disponible')}"
        )
        st.info(
            "Las métricas son contadores en memoria de este proceso: se reinician al "
            "reiniciar o desplegar la API. No incluyen las consultas de monitorización."
        )

    with st.expander("Detalles del modelo", expanded=False):
        st.write("**Variable objetivo:**", modelo.get("target", "No disponible"))
        st.write(
            "**Filas de entrenamiento:**",
            modelo.get("n_filas_entrenamiento", "No disponible"),
        )
        st.write("**Variables:**", ", ".join(modelo.get("features", [])))


st.set_page_config(page_title="Meteora", page_icon="🌙", layout="wide")

pagina_inicio = st.Page(portada, title="Inicio", icon="🏠", default=True)
pagina_prediccion = st.Page(
    mostrar_predicciones, title="Predicciones", icon="☁️", url_path="dashboard"
)
pagina_estrellas = st.Page(
    lambda: mostrar_calendario(pagina_prediccion),
    title="Lluvia de estrellas",
    url_path="calendario_estrellas",
)
pagina_estado = st.Page(
    mostrar_estado_sistema,
    title="Estado del sistema",
    url_path="estado",
)

pagina = st.navigation(
    [pagina_inicio, pagina_prediccion, pagina_estrellas, pagina_estado], position="hidden"
)
aplicar_estilo()
if pagina is not pagina_inicio:
    st.page_link(pagina_inicio, label="Volver a Inicio", icon=":material/arrow_back:")
pagina.run()

