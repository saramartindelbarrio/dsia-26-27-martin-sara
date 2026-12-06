import pandas as pd
from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_nubosidad_franjas_cruza_medianoche_y_distingue_cobertura(monkeypatch):
    llamadas = []

    def descargar(**kwargs):
        llamadas.append(kwargs)
        return pd.DataFrame(
            {
                "time": ["2026-12-04T22:00Z", "2026-12-04T23:00Z", "2026-12-05T00:00Z"],
                "cloud_cover": [20, 45, None],
            }
        )

    monkeypatch.setattr(api, "descargar_forecast", descargar)
    franjas = [
        {"inicio": "2026-12-04T23:30+01:00", "fin": "2026-12-05T01:30+01:00"},
        {"inicio": "2026-12-20T23:30+01:00", "fin": "2026-12-21T01:30+01:00"},
    ]
    ahora = pd.Timestamp("2026-12-04T19:00Z")
    api.agregar_nubosidad_franjas(franjas, 40.4, -3.7, ahora=ahora)

    assert len(llamadas) == 1
    assert franjas[0]["nubosidad"] == {
        "estado": "disponible",
        "minima": 20,
        "maxima": 45,
        "horas_con_datos": 2,
        "horas_totales": 3,
    }
    assert franjas[1]["nubosidad"] == {"estado": "fuera_de_pronostico"}

    api.agregar_nubosidad_franjas(franjas[1:], 40.4, -3.7, ahora=ahora)
    assert len(llamadas) == 1


def test_health():
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["status"] == "ok"


def test_modelo():
    respuesta = client.get("/modelo")
    assert respuesta.status_code == 200
    assert "cloud_cover_forecast" in respuesta.json()["features"]


def test_prediccion_simulada(monkeypatch):
    def simular_prediccion(
        ubicacion,
        pais,
        resultado,
        guardar_csv=False,
    ):
        assert guardar_csv is False
        return pd.DataFrame(
            [
                {
                    "time": pd.Timestamp("2026-12-01T22:00:00Z"),
                    "lead_days": 3,
                    "cloud_cover_forecast": 40.0,
                    "cloud_cover_predicted": 32.5,
                    "metodo": "random_forest",
                    "zona_horaria": "Europe/Madrid",
                    "latitud": 40.4168,
                    "longitud": -3.7038,
                }
            ]
        )

    monkeypatch.setattr(api, "predecir_ubicacion", simular_prediccion)
    respuesta = client.get("/prediccion", params={"ubicacion": "Madrid", "pais": "ES"})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["total"] == 1
    assert datos["predicciones"][0]["cloud_cover_predicted"] == 32.5


def test_ubicacion_invalida():
    respuesta = client.get("/prediccion", params={"ubicacion": "a"})
    assert respuesta.status_code == 422


def test_error_geocodificacion(monkeypatch):
    def fallo(**kwargs):
        raise ValueError("No se encontró la ubicación")

    monkeypatch.setattr(api, "predecir_ubicacion", fallo)
    respuesta = client.get("/prediccion", params={"ubicacion": "LocalidadInventada"})
    assert respuesta.status_code == 400


def test_recomendacion_mock(monkeypatch):
    monkeypatch.setattr(api, "consultar_viirs", lambda *a: None)
    monkeypatch.setattr(
        api,
        "recomendar_observacion",
        lambda **kw: {
            "texto": "Noche astronómica",
            "conclusion": "Favorable",
            "estado": "noche astronómica",
        },
    )
    monkeypatch.setattr(api, "explicar_nubosidad", lambda **kw: "Explicación simulada")
    respuesta = client.post(
        "/recomendacion",
        json={
            "ubicacion": "Madrid",
            "time": "2026-12-01T22:00:00Z",
            "latitud": 40.4168,
            "longitud": -3.7038,
            "cloud_cover_forecast": 35,
            "cloud_cover_predicted": -5,
            "metodo": "random_forest",
            "mock": True,
            "usar_viirs": False,
        },
    )
    assert respuesta.status_code == 200
    assert respuesta.json()["modo_ia"] == "mock"
    assert respuesta.json()["explicacion"] == "Explicación simulada"


def test_recomendacion_incluye_luna_en_mock_y_nvidia(monkeypatch):
    monkeypatch.setattr(
        api, "recomendar_observacion", lambda **kw: {"texto": "Condiciones favorables"}
    )
    monkeypatch.setattr(api, "explicar_nubosidad", lambda **kw: "Explicación de prueba")

    def fase(fecha):
        assert fecha == pd.Timestamp("2026-12-04").date()
        return 14.0

    monkeypatch.setattr("meteora.horarios_meteoros.moon.phase", fase)
    for mock, altura in [(True, -3.0), (False, 20.0)]:

        def elevacion(observador, instante):
            assert observador.latitude == 40.4168
            assert observador.longitude == -3.7038
            assert instante.isoformat() == "2026-12-04T23:15:00+00:00"
            return altura

        monkeypatch.setattr("meteora.horarios_meteoros.moon.elevation", elevacion)
        resultado = api.recomendacion(
            api.SolicitudRecomendacion(
                ubicacion="Madrid",
                time="2026-12-05T00:15:00+01:00",
                zona_horaria="Europe/Madrid",
                latitud=40.4168,
                longitud=-3.7038,
                cloud_cover_forecast=30,
                cloud_cover_predicted=25,
                metodo="random_forest",
                usar_viirs=False,
                mock=mock,
            )
        )
        assert resultado["modo_ia"] == ("mock" if mock else "nvidia")
        assert resultado["luna"] == {
            "fase": "Luna llena",
            "sobre_horizonte": altura > 0,
        }


def test_recomendacion_rechaza_fecha_sin_zona():
    respuesta = client.post(
        "/recomendacion",
        json={
            "ubicacion": "Madrid",
            "time": "2026-12-01T22:00:00",
            "latitud": 40.4168,
            "longitud": -3.7038,
            "cloud_cover_forecast": 35,
            "cloud_cover_predicted": 25,
            "metodo": "random_forest",
            "usar_viirs": False,
        },
    )
    assert respuesta.status_code == 422


def test_recomendacion_respeta_zona_horaria(monkeypatch):
    from fastapi.testclient import TestClient

    import api

    fechas_recibidas = {}

    def recomendacion_falsa(**kwargs):
        fechas_recibidas["astral"] = kwargs["fecha_utc"]
        return {
            "texto": "Condiciones favorables",
            "conclusion": "Condiciones favorables",
        }

    def explicacion_falsa(**kwargs):
        fechas_recibidas["nvidia"] = kwargs["fecha"]
        return "Explicación simulada"

    monkeypatch.setattr(api, "recomendar_observacion", recomendacion_falsa)
    monkeypatch.setattr(api, "explicar_nubosidad", explicacion_falsa)

    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/recomendacion",
        json={
            "ubicacion": "Madrid",
            "time": "2026-11-29T20:00:00+00:00",
            "zona_horaria": "Europe/Madrid",
            "latitud": 40.4165,
            "longitud": -3.70256,
            "cloud_cover_forecast": 40.0,
            "cloud_cover_predicted": 35.0,
            "metodo": "random_forest",
            "mock": True,
            "usar_viirs": False,
            "usar_lightpollution": False,
        },
    )

    assert respuesta.status_code == 200
    assert fechas_recibidas["astral"].hour == 20
    assert "21:00" in fechas_recibidas["nvidia"]
    assert "29/11/2026" in fechas_recibidas["nvidia"]


def test_prediccion_calcula_noche_astronomica(monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient

    import api

    def prediccion_simulada(
        ubicacion,
        pais,
        resultado,
        guardar_csv=False,
    ):
        assert guardar_csv is False
        return pd.DataFrame(
            [
                {
                    "time": pd.Timestamp("2026-12-01T13:00:00Z"),
                    "lead_days": 1,
                    "cloud_cover_forecast": 20.0,
                    "cloud_cover_predicted": 25.0,
                    "metodo": "random_forest",
                    "zona_horaria": "Europe/Madrid",
                    "latitud": 40.4165,
                    "longitud": -3.70256,
                },
                {
                    "time": pd.Timestamp("2026-12-01T23:00:00Z"),
                    "lead_days": 1,
                    "cloud_cover_forecast": 10.0,
                    "cloud_cover_predicted": 15.0,
                    "metodo": "random_forest",
                    "zona_horaria": "Europe/Madrid",
                    "latitud": 40.4165,
                    "longitud": -3.70256,
                },
            ]
        )

    monkeypatch.setattr(api, "predecir_ubicacion", prediccion_simulada)

    cliente = TestClient(api.app)

    respuesta = cliente.get(
        "/prediccion",
        params={"ubicacion": "Madrid", "pais": "ES"},
    )

    assert respuesta.status_code == 200

    filas = respuesta.json()["predicciones"]

    assert filas[0]["estado_solar"] == "día"
    assert filas[0]["es_noche_astronomica"] is False

    assert filas[1]["estado_solar"] == "noche astronómica"
    assert filas[1]["es_noche_astronomica"] is True
    assert filas[1]["altura_sol"] <= -18


def test_recomendacion_limite_nvidia(monkeypatch):
    from meteora.cliente_ia import AIRateLimitError

    monkeypatch.setattr(
        api,
        "recomendar_observacion",
        lambda **kwargs: {
            "texto": "Condiciones favorables",
            "conclusion": "Favorable",
        },
    )

    def nvidia_sin_cuota(**kwargs):
        raise AIRateLimitError("Límite alcanzado")

    monkeypatch.setattr(
        api,
        "explicar_nubosidad",
        nvidia_sin_cuota,
    )

    respuesta = client.post(
        "/recomendacion",
        json={
            "ubicacion": "Madrid",
            "time": "2026-12-01T22:00:00Z",
            "zona_horaria": "Europe/Madrid",
            "latitud": 40.4165,
            "longitud": -3.70256,
            "cloud_cover_forecast": 35,
            "cloud_cover_predicted": 25,
            "metodo": "random_forest",
            "mock": False,
            "usar_viirs": False,
            "usar_lightpollution": False,
        },
    )

    assert respuesta.status_code == 429
    assert "límite de peticiones" in respuesta.json()["detail"]


def test_error_open_meteo_registra_log(monkeypatch, caplog):
    import logging

    import requests

    # Simular que Open-Meteo no responde.
    def simular_fallo(**kwargs):
        raise requests.Timeout("Tiempo de espera agotado")

    monkeypatch.setattr(
        api,
        "predecir_ubicacion",
        simular_fallo,
    )

    with caplog.at_level(
        logging.ERROR,
        logger="meteora.api",
    ):
        respuesta = client.get(
            "/prediccion",
            params={
                "ubicacion": "Madrid",
                "pais": "ES",
            },
        )

    # FastAPI debe devolver un error controlado.
    assert respuesta.status_code == 502

    # El usuario recibe un mensaje comprensible.
    assert respuesta.json()["detail"] == (
        "No se pudo consultar el servicio meteorológico"
    )

    # El fallo queda registrado en los logs.
    assert "Error consultando servicio meteorológico" in caplog.text

    # No se debe mostrar información interna al usuario.
    assert "Tiempo de espera agotado" not in respuesta.json()["detail"]


def test_error_nvidia_no_expone_clave(monkeypatch, caplog):
    import logging

    from meteora.cliente_ia import AIClientError

    clave_falsa = "CLAVE_SECRETA_DE_PRUEBA_123"

    monkeypatch.setattr(
        api,
        "recomendar_observacion",
        lambda **kwargs: {
            "texto": "Condiciones favorables",
            "conclusion": "Favorable",
        },
    )

    def simular_error_nvidia(**kwargs):
        raise AIClientError(f"Error interno con token {clave_falsa}")

    monkeypatch.setattr(
        api,
        "explicar_nubosidad",
        simular_error_nvidia,
    )

    with caplog.at_level(
        logging.ERROR,
        logger="meteora.api",
    ):
        respuesta = client.post(
            "/recomendacion",
            json={
                "ubicacion": "Madrid",
                "time": "2026-12-01T22:00:00Z",
                "zona_horaria": "Europe/Madrid",
                "latitud": 40.4165,
                "longitud": -3.70256,
                "cloud_cover_forecast": 35,
                "cloud_cover_predicted": 25,
                "metodo": "random_forest",
                "mock": False,
                "usar_viirs": False,
                "usar_lightpollution": False,
            },
        )

    assert respuesta.status_code == 502
    assert clave_falsa not in respuesta.text
    assert clave_falsa not in caplog.text
    assert "NVIDIA | Error del proveedor" in caplog.text


def test_api_listar_lluvias(monkeypatch):
    def calendario_simulado():
        return {
            "lluvias": [
                {
                    "codigo": "GEM",
                    "nombre": "Gemínidas",
                    "inicio_mmdd": "12-04",
                    "fin_mmdd": "12-20",
                }
            ],
            "total": 1,
            "actualizacion_pendiente": False,
            "aviso": None,
            "atribucion": "Fuente de prueba",
            "licencia": "CC BY 4.0",
            "nota": "Períodos recurrentes",
        }

    monkeypatch.setattr("api.obtener_calendario", calendario_simulado)

    respuesta = client.get(
        "/lluvias-meteoros",
        params={"anio": 2026},
    )

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["total"] == 1
    assert datos["lluvias"][0]["codigo"] == "GEM"
    assert datos["lluvias"][0]["periodos"]


def test_api_detalle_lluvia(monkeypatch):
    monkeypatch.setattr(
        "api.obtener_calendario",
        lambda: {
            "lluvias": [{"codigo": "GEM", "nombre": "Gemínidas"}],
            "atribucion": "Fuente de prueba",
            "nota": "Períodos recurrentes",
        },
    )

    respuesta = client.get("/lluvias-meteoros/GEM")

    assert respuesta.status_code == 200
    assert respuesta.json()["nombre"] == "Gemínidas"


def test_api_lluvia_inexistente(monkeypatch):
    monkeypatch.setattr(
        "api.obtener_calendario",
        lambda: {
            "lluvias": [],
            "atribucion": "Fuente de prueba",
            "nota": "Períodos recurrentes",
        },
    )

    respuesta = client.get("/lluvias-meteoros/NOEXISTE")

    assert respuesta.status_code == 404
