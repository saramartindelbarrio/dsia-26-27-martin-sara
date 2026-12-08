"""Predicciones y calendario de observación astronómica en Streamlit."""

import calendar
import json
import logging
import os
from collections import defaultdict
from datetime import date, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from meteora.recomendador import (
    BORTLE_MUY_ALTO,
    clase_bortle_inferior,
    valorar_observacion,
)

logger = logging.getLogger("meteora.dashboard")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
FORMATO_FECHA = "%d/%m/%Y"
FORMATO_FECHA_HORA = f"{FORMATO_FECHA} %H:%M"
NOMBRES_METODO = {"open_meteo": "Open-Meteo", "random_forest": "Random Forest"}
DESCRIPCION_VIIRS = "Indica cuánta luz nocturna detecta el satélite. Meteora consulta un mapa local de España."
DESCRIPCION_LPM = "Estima el brillo del cielo (SQM) y su clase Bortle, que orienta sobre qué tan oscuro es."


class ErrorAPI(RuntimeError):
    """Error estructurado devuelto por la API de Meteora."""

    def __init__(
        self,
        mensaje: str,
        *,
        codigo: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(mensaje)
        self.codigo = codigo
        self.status_code = status_code


def consultar_api(
    ruta: str,
    parametros: dict | None = None,
    payload: dict | None = None,
    *,
    timeout: int = 90,
) -> dict:
    """Consulta el backend; no genera predicciones dentro del dashboard."""
    url = f"{API_BASE_URL}{ruta}"
    try:
        respuesta = (
            requests.post(url, json=payload, timeout=timeout)
            if payload is not None
            else requests.get(url, params=parametros, timeout=timeout)
        )
        respuesta.raise_for_status()
        return respuesta.json()
    except requests.HTTPError as exc:
        logger.warning("Error HTTP consultando %s: %s", ruta, exc)
        detalle = None
        if exc.response is not None:
            try:
                detalle = exc.response.json().get("detail")
            except (ValueError, AttributeError):
                pass
        if isinstance(detalle, dict):
            mensaje = detalle.get("message", "La API devolvió un error.")
            raise ErrorAPI(
                mensaje,
                codigo=detalle.get("code"),
                status_code=exc.response.status_code if exc.response else None,
            ) from exc
        raise RuntimeError(f"La API devolvió un error: {detalle or str(exc)}") from exc
    except requests.RequestException as exc:
        logger.exception("No se pudo acceder al backend %s", url)
        raise RuntimeError(
            "No se puede conectar con FastAPI. Comprueba que el backend esté iniciado y API_BASE_URL sea correcto."
        ) from exc
    except ValueError as exc:
        logger.exception("Respuesta JSON incorrecta de %s", ruta)
        raise RuntimeError(
            "La API ha devuelto una respuesta que no es JSON válido."
        ) from exc


def buscar_localidad(
    seccion: str, localidad_inicial: str = "", pais_inicial: str = ""
) -> tuple[bool, dict | None, dict | None]:
    """Devuelve si se buscó, los parámetros de búsqueda y la localidad elegida."""
    clave_busqueda = f"{seccion}_busqueda"
    clave_resultado = f"{seccion}_resultado_localidad"
    busqueda = st.session_state.get(clave_busqueda)
    if busqueda:
        consulta_anterior, _ = busqueda
        localidad_inicial, pais_inicial = (
            consulta_anterior["nombre"],
            consulta_anterior["pais"],
        )

    with st.form(f"{seccion}_formulario_localidad"):
        ciudad, codigo = st.columns([3, 1])
        localidad = ciudad.text_input(
            "Localidad",
            value=localidad_inicial,
            max_chars=100,
            key=f"{seccion}_localidad",
        )
        pais = codigo.text_input(
            "País (ISO 2 letras)",
            value=pais_inicial,
            max_chars=2,
            placeholder="ES",
            key=f"{seccion}_pais",
        )
        buscar = st.form_submit_button("Buscar localidades")

    if buscar:
        st.session_state.pop(clave_busqueda, None)
        st.session_state.pop(clave_resultado, None)
        localidad, pais = localidad.strip(), pais.strip().upper()
        if (
            len(localidad) < 2
            or len(pais) != 2
            or not (pais.isascii() and pais.isalpha())
        ):
            st.error("Introduce una localidad y un código de país de dos letras.")
            return buscar, None, None

        consulta = {"nombre": localidad, "pais": pais}
        with st.spinner("Buscando localidades..."):
            try:
                localidades = consultar_api("/ubicaciones", consulta)["ubicaciones"]
            except RuntimeError as error:
                st.error(str(error))
                return buscar, None, None
        st.session_state[clave_busqueda] = (consulta, localidades)

    busqueda = st.session_state.get(clave_busqueda)
    if not busqueda:
        return buscar, None, None

    consulta, localidades = busqueda
    if not localidades:
        st.warning("No se encontraron localidades.")
        return buscar, consulta, None

    indice = st.selectbox(
        "Localidades encontradas",
        range(len(localidades)),
        format_func=lambda i: (
            ", ".join(
                localidades[i][campo]
                for campo in ("nombre", "region", "pais")
                if localidades[i].get(campo)
            )
            + f" ({localidades[i]['latitud']:.5f}, {localidades[i]['longitud']:.5f})"
        ),
        key=clave_resultado,
    )
    return buscar, consulta, localidades[indice]


def mostrar_grafico_nubosidad(df: pd.DataFrame) -> None:
    grafico = df[
        ["hora_texto", "nubosidad_modelo_visual", "nubosidad_open_meteo"]
    ].rename(
        columns={
            "nubosidad_modelo_visual": "Predicción final",
            "nubosidad_open_meteo": "Open-Meteo",
        }
    )
    grafico["instante"] = df["time"].dt.as_unit("ms").astype("int64")
    # Se usa el instante real como coordenada y la fecha del lugar como etiqueta.
    fechas = df["hora_local"].dt.strftime(FORMATO_FECHA)
    primeras_horas = ~fechas.duplicated()
    etiquetas = dict(
        zip(grafico.loc[primeras_horas, "instante"], fechas[primeras_horas])
    )
    grafico = grafico.melt(
        id_vars=["instante", "hora_texto"], var_name="Serie", value_name="Nubosidad"
    )
    st.vega_lite_chart(
        grafico,
        {
            "mark": {"type": "line", "point": {"size": 20, "opacity": 0.5}},
            "encoding": {
                "x": {
                    "field": "instante",
                    "type": "quantitative",
                    "title": "Fecha local",
                    "scale": {"zero": False, "nice": False},
                    "axis": {
                        "values": list(etiquetas),
                        "labelExpr": f"({json.dumps(etiquetas)})[datum.value]",
                        "labelOverlap": "greedy",
                        "grid": False,
                    },
                },
                "y": {
                    "field": "Nubosidad",
                    "type": "quantitative",
                    "title": "Nubosidad (%)",
                },
                "color": {"field": "Serie", "type": "nominal"},
                "tooltip": [
                    {
                        "field": "hora_texto",
                        "type": "nominal",
                        "title": "Fecha y hora local",
                    },
                    {"field": "Serie", "type": "nominal"},
                    {
                        "field": "Nubosidad",
                        "type": "quantitative",
                        "title": "Nubosidad (%)",
                        "format": ".1f",
                    },
                ],
            },
        },
        width="stretch",
    )


def mostrar_detalles_recomendacion(resultado: dict) -> None:
    astral = resultado["recomendacion"]
    metodo = resultado.get("metodo_evaluado")
    prevision_original = resultado.get("nubosidad_open_meteo")

    st.markdown("#### Nubosidad prevista")
    if prevision_original is not None and metodo != "Open-Meteo":
        st.markdown(
            f"**Previsión original de Open-Meteo** · {prevision_original:.1f} %"
        )
    st.markdown(f"**{metodo or 'Predicción final'}** · {astral['nubosidad']:.1f} %")

    st.markdown("#### Astral · Oscuridad y Luna")
    st.caption("Calcula la altura del Sol y estima la fase y la posición de la Luna.")
    altura_sol = astral.get("altura_sol")
    if altura_sol is not None:
        st.markdown(f"**Altura del Sol** · {altura_sol:.2f}°")
    st.markdown(f"**Estado del cielo** · {astral['estado'].capitalize()}")

    st.markdown("#### VIIRS · Radiancia nocturna")
    st.caption(DESCRIPCION_VIIRS)
    viirs = astral.get("datos_viirs")
    if viirs is not None:
        st.markdown(f"**Radiancia** · {viirs['radiancia']:.2f} {viirs['unidad']}")
        st.caption(f"Fuente · {viirs['fuente']} · {viirs['anio']}")
    else:
        st.markdown("Sin datos de VIIRS para esta consulta.")

    st.markdown("#### Light Pollution Map · Brillo del cielo")
    st.caption(DESCRIPCION_LPM)
    datos_luz = astral.get("datos_lightpollution")
    if datos_luz is not None:
        clase = str(datos_luz["bortle_aproximado"]).replace("-", "–")
        st.markdown(f"**SQM estimado** · {datos_luz['sqm_estimado']:.2f} mag/arcsec²")
        st.markdown(f"**Bortle estimado** · {clase} · {datos_luz['clase_bortle']}")
    else:
        st.markdown("Sin datos de SQM ni Bortle para esta consulta.")

    creditos = []
    if datos_luz is not None:
        creditos.append("Light Pollution Map: Jurij Stare, www.lightpollutionmap.info")
    if datos_luz is not None or viirs is not None:
        creditos.append("NASA's Black Marble nighttime lights product")
    if creditos:
        st.caption("Atribución: " + "; ".join(creditos) + ".")

    if resultado["modo_ia"] == "mock":
        detalle = astral["texto"]
        explicacion = resultado["explicacion"].removesuffix(f"\n\n{detalle}")
        st.markdown("#### Explicación local")
        st.markdown(explicacion)


def mostrar_recomendacion(resultado: dict, localidad: str) -> None:
    astral = resultado["recomendacion"]
    nubosidad = astral["nubosidad"]
    estado = astral["estado"]
    datos_luz = astral.get("datos_lightpollution")
    clase_bortle = clase_bortle_inferior(datos_luz)
    valoracion = valorar_observacion(estado, nubosidad, clase_bortle)

    simulada = resultado["modo_ia"] == "mock"
    modo = "Modo simulado" if simulada else "NVIDIA"
    contexto = " · ".join(
        str(valor)
        for valor in (
            localidad,
            resultado.get("hora_evaluada"),
            resultado.get("metodo_evaluado"),
            modo,
        )
        if valor
    )
    luz = "Sin evaluar"
    detalle_bortle = ""
    if datos_luz is not None:
        luz = (
            "Muy alta" if clase_bortle >= BORTLE_MUY_ALTO else datos_luz["clase_bortle"]
        )
        clase = str(datos_luz["bortle_aproximado"]).replace("-", "–")
        detalle_bortle = f"<small>Bortle estimado {escape(clase)}</small>"

    luna = resultado.get("luna")
    fase_lunar = "Sin datos"
    detalle_lunar = ""
    if luna:
        fase_lunar = luna["fase"]
        posicion = (
            "Sobre el horizonte" if luna["sobre_horizonte"] else "Bajo el horizonte"
        )
        detalle_lunar = f"<small>{posicion}</small>"

    st.html(
        """
        <style>
        .tarjeta-recomendacion {
            background: #131c32;
            color: #f5f3ff;
            color-scheme: dark;
            border: 1px solid #495375;
            border-inline-start: 4px solid var(--acento);
            border-radius: .9rem;
            padding: clamp(1rem, 2.4vw, 1.6rem);
        }
        .tarjeta-recomendacion[data-nivel="desfavorable"] { --acento: #ffb4b9; }
        .tarjeta-recomendacion[data-nivel="intermedia"] { --acento: #ffd285; }
        .tarjeta-recomendacion[data-nivel="favorable"] { --acento: #a4e5bd; }
        [data-testid="stMain"] .tarjeta-recomendacion[data-nivel] h3 {
            color: var(--acento);
            padding: 0;
            margin: 0;
            font-size: clamp(1.3rem, 2.5vw, 1.7rem);
        }
        .tarjeta-recomendacion .recomendacion-contexto {
            color: #c5cae4;
            font-size: .875rem;
            margin: .35rem 0 .9rem;
        }
        .tarjeta-recomendacion .recomendacion-resumen { margin: 0 0 1rem; }
        .tarjeta-recomendacion dl {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr));
            gap: .7rem;
            margin: 0;
        }
        .tarjeta-recomendacion dl div {
            background: #1d2843;
            border-radius: .6rem;
            padding: .75rem;
        }
        .tarjeta-recomendacion dt { color: #c5cae4; font-size: .85rem; }
        .tarjeta-recomendacion dd { margin: .25rem 0 0; font-weight: 650; }
        .tarjeta-recomendacion dd small {
            display: block;
            color: #c5cae4;
            font-weight: 400;
            margin-top: .2rem;
        }
        </style>
        """
        f"""
        <section class="tarjeta-recomendacion" data-nivel="{valoracion.nivel}" aria-label="Recomendación astronómica">
            <h3>{escape(valoracion.titulo)}</h3>
            <p class="recomendacion-contexto">{escape(contexto)}</p>
            <p class="recomendacion-resumen">{escape(valoracion.resumen)}</p>
            <dl>
                <div><dt>Nubosidad</dt><dd>{nubosidad:.1f} %</dd></div>
                <div><dt>Contaminación lumínica</dt><dd>{escape(luz)}{detalle_bortle}</dd></div>
                <div><dt>Oscuridad</dt><dd>{escape(estado.capitalize())}</dd></div>
                <div><dt>Luna</dt><dd>{escape(fase_lunar)}{detalle_lunar}</dd></div>
            </dl>
        </section>
        """
    )

    explicacion = resultado["explicacion"]
    if not simulada:
        st.markdown("#### Explicación de NVIDIA")
        st.markdown(explicacion)

    with st.expander("Ver detalles del cálculo"):
        mostrar_detalles_recomendacion(resultado)


def indice_hora_recomendacion(horas: pd.DataFrame, manana: date) -> int:
    """Prioriza la primera hora nocturna con Random Forest desde mañana."""
    fechas = horas["hora_local"].dt.date
    candidatas = horas.index[(fechas >= manana) & (horas["metodo"] == "random_forest")]
    if len(candidatas):
        return int(candidatas[0])
    candidatas = horas.index[fechas == manana]
    return int(candidatas[0]) if len(candidatas) else 0


def mostrar_predicciones() -> None:
    st.title("☁️ Predicciones")
    st.caption("Predicción de nubosidad para planificar la observación astronómica")
    st.subheader("Consultar una localidad")

    desde_calendario = st.session_state.pop("prediccion_desde_calendario", None)
    if desde_calendario is not None:
        consulta_calendario, localidad_calendario = desde_calendario
        st.session_state["predicciones_busqueda"] = (
            consulta_calendario,
            [localidad_calendario],
        )
        st.session_state.pop("predicciones_localidad", None)
        st.session_state.pop("predicciones_pais", None)
        st.session_state.pop("predicciones_resultado_localidad", None)

    buscar, consulta, seleccion = buscar_localidad("predicciones", "Madrid", "ES")
    if buscar or desde_calendario is not None:
        for clave in (
            "prediccion",
            "recomendacion",
            "error_prediccion",
            "error_prediccion_codigo",
            "error_recomendacion",
        ):
            st.session_state.pop(clave, None)

    if consulta is not None and seleccion is not None:
        st.caption(
            f"Coordenadas seleccionadas: {seleccion['latitud']}, {seleccion['longitud']}"
        )
        obtener = st.button("Obtener predicción", type="primary")
        if obtener or desde_calendario is not None:
            with st.spinner("Generando predicciones..."):
                try:
                    datos = consultar_api(
                        "/prediccion",
                        {
                            "ubicacion": consulta["nombre"],
                            "pais": consulta["pais"],
                            "resultado": seleccion["resultado"],
                        },
                    )
                    if (
                        abs(datos["latitud"] - seleccion["latitud"]) > 0.00001
                        or abs(datos["longitud"] - seleccion["longitud"]) > 0.00001
                    ):
                        raise RuntimeError(
                            "Las coordenadas han cambiado. Vuelve a buscar la localidad."
                        )

                    st.session_state["prediccion"] = datos
                    st.session_state.pop("hora_recomendacion", None)
                    st.session_state.pop("error_prediccion", None)
                    st.session_state.pop("error_prediccion_codigo", None)
                    st.session_state.pop("recomendacion", None)
                    st.session_state.pop("error_recomendacion", None)
                except RuntimeError as error:
                    st.session_state.pop("prediccion", None)
                    st.session_state["error_prediccion"] = str(error)
                    st.session_state["error_prediccion_codigo"] = getattr(
                        error, "codigo", None
                    )

    if st.session_state.get("error_prediccion"):
        mensaje_error = st.session_state["error_prediccion"]
        if (
            st.session_state.get("error_prediccion_codigo")
            == "open_meteo_rate_limit"
        ):
            st.warning(mensaje_error)
        else:
            st.error(mensaje_error)

    if "prediccion" in st.session_state:
        datos = st.session_state["prediccion"]
        registros = datos.get("predicciones", [])
        if not registros:
            st.warning("La API no ha devuelto predicciones para esta localidad.")
        else:
            df = pd.DataFrame(registros)
            df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
            df = df.dropna(subset=["time"]).sort_values("time")
            zona_horaria = datos.get("zona_horaria", "UTC")
            try:
                ZoneInfo(zona_horaria)
                df["hora_local"] = df["time"].dt.tz_convert(zona_horaria)
            except (ZoneInfoNotFoundError, ValueError, TypeError):
                zona_horaria = "UTC"
                df["hora_local"] = df["time"]

            df["nubosidad_modelo"] = pd.to_numeric(
                df["cloud_cover_predicted"], errors="coerce"
            )
            df["nubosidad_open_meteo"] = pd.to_numeric(
                df["cloud_cover_forecast"], errors="coerce"
            )
            # La regresión puede generar valores fuera del intervalo físico de nubosidad.
            df["nubosidad_modelo_visual"] = df["nubosidad_modelo"].clip(
                lower=0, upper=100
            )
            df["hora_texto"] = df["hora_local"].dt.strftime(FORMATO_FECHA_HORA)

            df["es_noche_astronomica"] = (
                df["es_noche_astronomica"].fillna(False).astype(bool)
            )

            noches = df[
                df["es_noche_astronomica"] & df["nubosidad_modelo_visual"].notna()
            ].copy()

            st.subheader(f"Resultados para {datos['ubicacion']} ({datos['pais']})")
            st.caption(
                f"Zona horaria: {zona_horaria} · Coordenadas: {datos.get('latitud')}, {datos.get('longitud')}"
            )

            if datos.get("pronostico_desactualizado"):
                actualizado_en = datos.get("pronostico_obtenido_en_utc")
                etiqueta_fecha = ""
                if actualizado_en:
                    try:
                        instante_cache = pd.Timestamp(actualizado_en)
                        if instante_cache.tzinfo is None:
                            instante_cache = instante_cache.tz_localize("UTC")
                        instante_cache = instante_cache.tz_convert(zona_horaria)
                        etiqueta_fecha = instante_cache.strftime(FORMATO_FECHA_HORA)
                    except (ValueError, TypeError):
                        etiqueta_fecha = actualizado_en
                mensaje_cache = (
                    "Open-Meteo está limitando las peticiones. "
                    "Se muestra el último pronóstico guardado"
                )
                if etiqueta_fecha:
                    mensaje_cache += f" ({etiqueta_fecha}, hora local)."
                else:
                    mensaje_cache += "."
                st.warning(mensaje_cache)

            st.caption(
                "Horario nocturno calculado con Astral "
                "según la fecha, latitud y longitud. "
                "Se considera noche astronómica cuando "
                "la altura del Sol es igual o inferior a -18°."
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Horas de pronóstico", len(df))
            m2.metric("Horas con oscuridad astronómica", len(noches))
            if not noches.empty:
                mejor = noches.loc[noches["nubosidad_modelo_visual"].idxmin()]
                m3.metric(
                    "Menor nubosidad nocturna",
                    f"{mejor['nubosidad_modelo_visual']:.1f} %",
                )
                st.info(
                    f"**Mejor hora por nubosidad durante la noche astronómica:** {mejor['hora_texto']} "
                    f"({mejor['nubosidad_modelo_visual']:.1f} %). "
                    "Es una selección por nubosidad, no una valoración completa de visibilidad astronómica."
                )
            else:
                m3.metric("Menor nubosidad nocturna", "Sin datos")

            with st.expander("Cómo interpretar la comparación de modelos"):
                st.write(
                    "La columna **Método** indica qué fuente se ha utilizado en cada hora: "
                    "Open-Meteo o el modelo Random Forest de Meteora."
                )
                st.caption(
                    "Evaluación en el escenario combinado reservado (Barcelona y Granada; "
                    "fechas de 2026). Errores expresados en puntos porcentuales de nubosidad."
                )
                col_open_meteo, col_random_forest = st.columns(2)
                with col_open_meteo:
                    st.markdown("**Open-Meteo**")
                    st.caption("MAE: 24,72 pp · RMSE: 37,36 pp")
                with col_random_forest:
                    st.markdown("**Random Forest**")
                    st.caption("MAE: 26,58 pp · RMSE: 32,38 pp")
                st.info(
                    "En esta evaluación, Random Forest obtiene menor RMSE, pero Open-Meteo "
                    "menor MAE. Son errores medios del conjunto de prueba; no indican el "
                    "error de una predicción concreta."
                )
            st.subheader("Recomendación astronómica e IA")
            if not noches.empty:
                horas_nocturnas = noches.reset_index(drop=True)
                manana = datetime.now(ZoneInfo(zona_horaria)).date() + timedelta(days=1)
                etiquetas_hora = horas_nocturnas["hora_texto"].tolist()
                idx = st.selectbox(
                    "Elige la hora nocturna a evaluar",
                    range(len(horas_nocturnas)),
                    index=indice_hora_recomendacion(horas_nocturnas, manana),
                    format_func=etiquetas_hora.__getitem__,
                    key="hora_recomendacion",
                )
                fila = horas_nocturnas.iloc[idx]
                metodo = NOMBRES_METODO.get(fila["metodo"], fila["metodo"])
                st.caption(f"Método para la hora elegida · {metodo}")
                co1, co2, co3 = st.columns(3)
                with co1:
                    modo_real = st.checkbox(
                        "Consultar NVIDIA (real)",
                        value=False,
                        help="Requiere NVIDIA_API_KEY en el backend. Por defecto utiliza mock.",
                    )
                with co2:
                    usar_viirs = st.checkbox(
                        "Consultar VIIRS local", value=True, help=DESCRIPCION_VIIRS
                    )
                with co3:
                    usar_lpm = st.checkbox(
                        "Consultar Light Pollution Map",
                        value=True,
                        help=f"{DESCRIPCION_LPM} Requiere LIGHTPOLLUTIONMAP_API_KEY en el backend.",
                    )
                if st.button("Generar recomendación", type="primary"):
                    payload = {
                        "ubicacion": datos["ubicacion"],
                        "time": fila["time"].isoformat(),
                        "zona_horaria": zona_horaria,
                        "latitud": datos["latitud"],
                        "longitud": datos["longitud"],
                        "cloud_cover_forecast": float(fila["nubosidad_open_meteo"]),
                        "cloud_cover_predicted": float(fila["nubosidad_modelo"]),
                        "metodo": str(fila["metodo"]),
                        "mock": not modo_real,
                        "usar_viirs": usar_viirs,
                        "usar_lightpollution": usar_lpm,
                    }
                    with st.spinner("Calculando oscuridad y generando explicación..."):
                        try:
                            resultado = consultar_api("/recomendacion", payload=payload)
                            resultado["hora_evaluada"] = fila["hora_texto"]
                            resultado["metodo_evaluado"] = metodo
                            resultado["nubosidad_open_meteo"] = payload[
                                "cloud_cover_forecast"
                            ]
                            st.session_state["recomendacion"] = resultado
                            st.session_state.pop("error_recomendacion", None)
                        except RuntimeError as exc:
                            st.session_state.pop("recomendacion", None)
                            st.session_state["error_recomendacion"] = str(exc)
                if st.session_state.get("error_recomendacion"):
                    st.error(st.session_state["error_recomendacion"])
                if "recomendacion" in st.session_state:
                    mostrar_recomendacion(
                        st.session_state["recomendacion"], datos["ubicacion"]
                    )
            else:
                st.info(
                    "No hay horas con oscuridad astronómicas disponibles para seleccionar."
                )

            st.subheader("Evolución horaria de nubosidad")
            mostrar_grafico_nubosidad(df)

            st.subheader("Predicciones por hora")
            solo_noche = st.checkbox(
                "Mostrar solo horas con oscuridad astronómica",
                value=True,
            )
            tabla = noches if solo_noche else df

            visible = tabla[
                [
                    "hora_texto",
                    "nubosidad_open_meteo",
                    "nubosidad_modelo_visual",
                    "estado_solar",
                    "altura_sol",
                    "metodo",
                ]
            ].copy()

            visible.columns = [
                "Fecha y hora local",
                "Open-Meteo (%)",
                "Predicción final (%)",
                "Estado solar",
                "Altura del Sol (°)",
                "Método",
            ]

            st.dataframe(visible, hide_index=True, width="stretch")
            st.download_button(
                "Descargar resultados visibles (CSV)",
                data=visible.to_csv(index=False).encode("utf-8-sig"),
                file_name="meteora_predicciones.csv",
                mime="text/csv",
            )
    else:
        st.info(
            "Busca una localidad, elige el resultado y pulsa **Obtener predicción**."
        )

    with st.expander("Información técnica"):
        st.caption(f"Backend configurado: `{API_BASE_URL}`")
        if st.button("Comprobar conexión"):
            try:
                salud = consultar_api("/health")
                if salud.get("status") == "ok" and salud.get("modelo_disponible"):
                    st.success("API activa · modelo disponible")
                else:
                    st.warning(f"Respuesta del servicio: {salud}")
            except RuntimeError as exc:
                st.error(str(exc))
        if st.button("Ver información del modelo"):
            try:
                info = consultar_api("/modelo")
                st.write("**Algoritmo:**", info.get("algoritmo", "No disponible"))
                st.write("**Variable objetivo:**", info.get("target", "No disponible"))
                st.write(
                    "**Filas de entrenamiento:**",
                    info.get("n_filas_entrenamiento", "No disponible"),
                )
                st.write("**Variables:**", ", ".join(info.get("features", [])))
            except RuntimeError as exc:
                st.error(str(exc))


MESES = [
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
# Códigos de las lluvias principales que destacaremos.
# Las fechas seguirán procediendo del calendario externo.
LLUVIAS_PRINCIPALES = {
    "QUA",  # Cuadrántidas
    "LYR",  # Líridas
    "ETA",  # Eta Acuáridas
    "SDA",  # Delta Acuáridas del Sur
    "PER",  # Perseidas
    "ORI",  # Oriónidas
    "LEO",  # Leónidas
    "GEM",  # Gemínidas
    "URS",  # Úrsidas
}


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_lluvias(anio):
    respuesta = requests.get(
        f"{API_BASE_URL}/lluvias-meteoros", params={"anio": anio}, timeout=30
    )
    respuesta.raise_for_status()
    return respuesta.json()


@st.cache_data(ttl=3600, show_spinner=False)
def cargar_maximos_space_calendar(anio):
    respuesta = requests.get(
        f"{API_BASE_URL}/maximos-meteoros",
        params={"anio": anio},
        timeout=30,
    )
    respuesta.raise_for_status()
    return respuesta.json()


def eventos_por_dia(lluvias, anio, mes):
    """Relacionar cada fecha del mes con sus lluvias activas."""
    primero = date(anio, mes, 1)
    ultimo = date(anio, mes, calendar.monthrange(anio, mes)[1])
    eventos = defaultdict(list)
    for lluvia in lluvias:
        for periodo in lluvia.get("periodos") or []:
            try:
                inicio = date.fromisoformat(periodo["inicio"])
                fin = date.fromisoformat(periodo["fin"])
            except (KeyError, TypeError, ValueError):
                continue
            if inicio > fin:
                continue
            dia = max(inicio, primero)
            tope = min(fin, ultimo)
            while dia <= tope:
                if lluvia not in eventos[dia]:
                    eventos[dia].append(lluvia)
                dia += timedelta(days=1)
    return eventos


def formatear_fecha(valor: date | str | None) -> str:
    try:
        fecha = valor if isinstance(valor, date) else date.fromisoformat(valor)
        return fecha.strftime(FORMATO_FECHA)
    except (ValueError, TypeError):
        return "—"


def formatear_fecha_hora(valor: str) -> str:
    try:
        return datetime.fromisoformat(valor).strftime(FORMATO_FECHA_HORA)
    except (ValueError, TypeError):
        return "—"


def obtener_visibilidad(codigo: str, fecha: date, localidad: dict) -> dict | None:
    zona = localidad.get("zona_horaria")
    try:
        ZoneInfo(zona)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        st.error("La localidad seleccionada no tiene una zona horaria válida.")
        return

    with st.spinner("Calculando horas de visibilidad..."):
        try:
            return consultar_api(
                "/visibilidad-meteoros",
                {
                    "codigo": codigo,
                    "fecha": fecha.isoformat(),
                    "latitud": localidad["latitud"],
                    "longitud": localidad["longitud"],
                    "zona_horaria": zona,
                    "incluir_nubosidad": True,
                },
                timeout=45,
            )
        except RuntimeError as error:
            st.error(str(error))
            return None


def mostrar_visibilidad(
    resultado: dict,
    codigo: str,
    fecha: date,
    localidad: dict,
    consulta: dict,
    pagina_prediccion: StreamlitPage | None,
) -> None:
    franjas = resultado.get("franjas_favorables", [])
    st.caption(f"Hora local de {localidad['nombre']} ({localidad['zona_horaria']})")
    if franjas:
        for indice, franja in enumerate(franjas):
            inicio = formatear_fecha_hora(franja["inicio"])
            fin = formatear_fecha_hora(franja["fin"])
            duracion = franja["duracion_minutos"]
            nubes = franja.get("nubosidad", {})
            luna = franja.get("luna")
            clave_franja = f"franja_meteoros_{codigo}_{fecha.isoformat()}_{indice}"
            with st.container(border=True, key=clave_franja):
                st.markdown(f"**De {inicio} a {fin}** · {duracion} minutos")
                if nubes.get("estado") == "disponible":
                    st.markdown(
                        f"**Nubosidad prevista** (Open-Meteo) · Mínima **{nubes['minima']:.0f} %** "
                        f"· Máxima **{nubes['maxima']:.0f} %**"
                    )
                    if nubes["horas_con_datos"] < nubes["horas_totales"]:
                        st.caption(
                            f"Cobertura parcial · {nubes['horas_con_datos']} de {nubes['horas_totales']} horas con datos"
                        )
                    if pagina_prediccion is not None and st.button(
                        "Ver predicciones por hora",
                        key=f"predicciones_{clave_franja}",
                    ):
                        st.session_state["prediccion_desde_calendario"] = (
                            consulta,
                            localidad,
                        )
                        st.switch_page(pagina_prediccion)
                elif nubes.get("estado") == "fuera_de_pronostico":
                    st.caption("Nubosidad · Fuera del período del pronóstico")
                else:
                    st.caption("Nubosidad · Pronóstico no disponible")

                if luna:
                    minutos = luna["minutos_sobre_horizonte"]
                    if minutos == 0:
                        estado_luna = "bajo el horizonte"
                    elif minutos == duracion:
                        estado_luna = "sobre el horizonte toda la franja"
                    else:
                        estado_luna = (
                            f"sobre el horizonte durante unos {minutos} minutos"
                        )
                    st.markdown(f"**Luna** · {luna['fase']} · {estado_luna}")
    else:
        st.warning(
            "No se encontraron horas que cumplan los criterios de oscuridad y altura del radiante."
        )
    st.caption(
        "Las franjas se calculan con la altura del Sol y del radiante. La nubosidad y la Luna ayudan a interpretarlas."
    )


def es_dia_maximo(maximos, dia, lluvias_dia):
    """Comprobar si Space Calendar publica un máximo ese día."""
    codigos = {lluvia.get("codigo", "").upper() for lluvia in lluvias_dia}

    for maximo in maximos:
        if maximo.get("codigo", "").upper() not in codigos:
            continue

        try:
            inicio = date.fromisoformat(maximo["inicio"])
            fin = date.fromisoformat(maximo["fin"])
        except (KeyError, TypeError, ValueError):
            continue

        if inicio <= dia <= fin:
            return True

    return False


def mostrar_calendario(pagina_prediccion: StreamlitPage | None = None) -> None:
    st.title("Calendario de lluvias de estrellas")
    st.write(
        "Los días azules indican actividad de una o varias lluvias de meteoros. Pulsa un día para consultar sus detalles."
    )
    st.caption(
        "Fechas de actividad obtenidas del calendario externo a través de FastAPI. Un día azul no significa que sea el máximo de la lluvia ni garantiza que se vean meteoros."
    )

    hoy = date.today()
    col_mes, col_anio = st.columns([2, 1])
    with col_mes:
        mes = st.selectbox(
            "Mes",
            range(1, 13),
            index=hoy.month - 1,
            format_func=lambda m: MESES[m - 1],
            key="cal_mes",
        )
    with col_anio:
        anio = int(
            st.number_input(
                "Año",
                min_value=2020,
                max_value=2100,
                value=hoy.year,
                step=1,
                key="cal_anio",
            )
        )

    try:
        datos = obtener_lluvias(anio)
        lluvias = datos.get("lluvias", [])
    except (requests.RequestException, ValueError):
        st.error(
            "No se pudo consultar el calendario. Comprueba que FastAPI esté arrancado y que la fuente externa esté disponible."
        )
        st.stop()

    lluvias_principales = [
        lluvia
        for lluvia in lluvias
        if lluvia.get("codigo", "").upper() in LLUVIAS_PRINCIPALES
    ]

    eventos = eventos_por_dia(lluvias_principales, anio, mes)
    try:
        datos_maximos = cargar_maximos_space_calendar(anio)
        maximos = datos_maximos.get("maximos", [])

        if datos_maximos.get("actualizacion_pendiente"):
            st.caption("Máximos mostrados desde la última copia disponible.")

    except (requests.RequestException, ValueError):
        maximos = []
        st.warning(
            "No se pudieron cargar los máximos de Space Calendar. "
            "Se mostrarán solamente los períodos de actividad."
        )

    st.html("""
    <style>
    .st-key-calendario_meteoros [class*="st-key-actividad_"] {
        --dia-fondo: #bfdbfe;
        --dia-texto: #172554;
    }
    .st-key-calendario_meteoros [class*="st-key-maximo_"] {
        --dia-fondo: #1d4ed8;
        --dia-texto: #ffffff;
    }
    .st-key-calendario_meteoros [class*="st-key-vacio_"] {
        --dia-fondo: #f5f3ff;
        --dia-texto: #4a4964;
    }
    .stApp .st-key-calendario_meteoros [data-testid="stButton"] > button {
        min-height: 5rem;
        background: var(--dia-fondo);
        color: var(--dia-texto);
        border: 1px solid transparent;
        opacity: 1;
    }
    .st-key-calendario_meteoros [data-testid="stButton"] > button p {
        color: inherit;
        white-space: pre-line;
        overflow-wrap: anywhere;
    }
    .st-key-calendario_meteoros [data-testid="stButton"] > button:enabled:hover {
        border-color: currentColor;
        box-shadow: inset 0 0 0 1px currentColor;
    }
    .st-key-calendario_meteoros [data-testid="stButton"] > button:enabled:focus-visible {
        outline: 2px solid #a78bfa;
        outline-offset: 2px;
    }
    [data-testid="stMain"] [class*="st-key-franja_meteoros_"] {
        background-color: #332516;
        background-color: light-dark(#fff3d4, #332516);
        border-color: #8d632f;
        border-color: light-dark(#aa6b26, #8d632f);
        border-inline-start: .25rem solid #f7bb63;
        border-inline-start-color: light-dark(#aa6b26, #f7bb63);
    }
    [data-testid="stMain"] [class*="st-key-franja_meteoros_"] [data-testid="stMarkdownContainer"] strong {
        color: #ffd285;
        color: light-dark(#6f4000, #ffd285);
    }
    .leyenda-meteoros {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    .leyenda-meteoros li > span {
        display: inline-block;
        width: 1.4em;
    }
    </style>
    """)

    st.html(
        """
        <ul class="leyenda-meteoros">
            <li><span aria-hidden="true">💙</span> <strong>Azul oscuro</strong> · Máximo anual verificado</li>
            <li><span aria-hidden="true">🩵</span> <strong>Azul claro</strong> · Período de actividad de una lluvia principal</li>
            <li><span aria-hidden="true">🤍</span> <strong>Blanco</strong> · Sin lluvias principales registradas</li>
        </ul>
        """
    )
    with st.container(key="calendario_meteoros"):
        cabeceras = st.columns(7, gap="small")
        for columna, nombre in zip(cabeceras, DIAS):
            columna.markdown(f"**{nombre}**")

        semanas = calendar.Calendar(firstweekday=0).monthdatescalendar(anio, mes)
        for semana in semanas:
            columnas = st.columns(7, gap="small")
            for columna, dia in zip(columnas, semana):
                if dia.month != mes:
                    columna.write(" ")
                    continue
                presentes = eventos.get(dia, [])

                if presentes:
                    codigos_maximo = {
                        m["codigo"].upper()
                        for m in maximos
                        if m.get("codigo")
                        and m.get("inicio", "") <= dia.isoformat() <= m.get("fin", "")
                    }

                    presentes = sorted(
                        presentes,
                        key=lambda e: (
                            e.get("codigo", "").upper() not in codigos_maximo,
                            e.get("nombre", ""),
                        ),
                    )

                    nombres = [
                        e.get("nombre") or e.get("codigo") or "Lluvia"
                        for e in presentes
                    ]

                    nombre_corto = nombres[0][:15]
                    extra = f" +{len(nombres) - 1}" if len(nombres) > 1 else ""
                    etiqueta = f"{dia.day}\n{nombre_corto}{extra}"

                    maximo = es_dia_maximo(maximos, dia, presentes)
                    tipo_boton = "primary" if maximo else "secondary"
                    prefijo = "maximo" if maximo else "actividad"

                    if columna.button(
                        etiqueta,
                        type=tipo_boton,
                        key=f"{prefijo}_{dia.isoformat()}",
                        width="stretch",
                    ):
                        st.session_state["dia_meteoros"] = dia.isoformat()
                else:
                    columna.button(
                        str(dia.day),
                        disabled=True,
                        key=f"vacio_{dia.isoformat()}",
                        width="stretch",
                    )

    seleccionado = st.session_state.get("dia_meteoros")
    fecha_seleccionada = None
    if seleccionado:
        try:
            fecha_seleccionada = date.fromisoformat(seleccionado)
        except ValueError:
            pass

    st.divider()
    if (
        fecha_seleccionada is None
        or fecha_seleccionada.year != anio
        or fecha_seleccionada.month != mes
    ):
        st.info("Selecciona un día azul para ver las lluvias activas y sus detalles.")
    else:
        lluvias_dia = eventos.get(fecha_seleccionada, [])
        st.subheader(formatear_fecha(fecha_seleccionada))
        if not lluvias_dia:
            st.info("No hay lluvias registradas para ese día.")
        else:
            st.write(
                "Busca una localidad para calcular la visibilidad de las lluvias de ese día."
            )
            nueva_busqueda, consulta, localidad = buscar_localidad(
                "calendario", pais_inicial="ES"
            )
            if nueva_busqueda:
                st.session_state.pop("visibilidad_calendario", None)
            for lluvia in lluvias_dia:
                nombre = (
                    lluvia.get("nombre") or lluvia.get("codigo") or "Lluvia de meteoros"
                )
                codigo = lluvia.get("codigo")
                with st.expander(nombre, expanded=True):
                    maximos_lluvia = [
                        m
                        for m in maximos
                        if m.get("codigo", "").upper() == (codigo or "").upper()
                    ]

                    for maximo in maximos_lluvia:
                        st.info(
                            "Máximo publicado por Space Calendar: "
                            f"{formatear_fecha(maximo.get('inicio'))}"
                        )

                    st.write(f"**Código astronómico:** {codigo or 'No disponible'}")
                    st.write("**Actividad registrada:**")
                    for periodo in lluvia.get("periodos") or []:
                        inicio = formatear_fecha(periodo.get("inicio"))
                        fin = formatear_fecha(periodo.get("fin"))
                        st.write(f"Del {inicio} al {fin}")
                    if lluvia.get("descripcion"):
                        st.write(lluvia["descripcion"])
                    st.caption(
                        "Son fechas de actividad, no máximos anuales exactos. La observación no está garantizada."
                    )

                    if codigo and localidad is not None and consulta is not None:
                        clave_calculo = (
                            codigo,
                            fecha_seleccionada,
                            localidad["latitud"],
                            localidad["longitud"],
                            localidad.get("zona_horaria"),
                        )
                        if st.button(
                            "Calcular horas de visibilidad",
                            key=f"visibilidad_{codigo}_{fecha_seleccionada.isoformat()}",
                            type="primary",
                            width="stretch",
                        ):
                            resultado = obtener_visibilidad(
                                codigo, fecha_seleccionada, localidad
                            )
                            st.session_state["visibilidad_calendario"] = (
                                clave_calculo,
                                resultado,
                            )

                        guardado = st.session_state.get("visibilidad_calendario")
                        if (
                            guardado is not None
                            and guardado[0] == clave_calculo
                            and guardado[1] is not None
                        ):
                            mostrar_visibilidad(
                                guardado[1],
                                codigo,
                                fecha_seleccionada,
                                localidad,
                                consulta,
                                pagina_prediccion,
                            )

    st.divider()
    st.caption(
        "Fuente del catálogo: MeteorShowerCal (CC BY 4.0). Datos actualizados mediante el backend Meteora."
    )
    st.markdown("[Consultar fuente astronómica](https://meteorshowercal.com/)")
