from datetime import timedelta

import os
import time

import pandas as pd
import pytest
import requests

from meteora import descargar_datos


def test_cache_conserva_la_hora_de_descarga(monkeypatch, tmp_path):
    monkeypatch.setattr(descargar_datos, "CARPETA_DATOS", tmp_path)
    llamadas = []

    def consultar(url, parametros, **kwargs):
        llamadas.append(url)
        return {
            "hourly": {
                "time": ["2026-12-06T00:00"],
                **{variable: [20] for variable in descargar_datos.VARIABLES},
            }
        }

    monkeypatch.setattr(descargar_datos, "consultar_api", consultar)
    descargado = descargar_datos.descargar_forecast("madrid", 40.4, -3.7)
    reutilizado = descargar_datos.descargar_forecast("madrid", 40.4, -3.7)

    assert len(llamadas) == 1
    assert descargado.attrs["obtenido_en_utc"] == reutilizado.attrs["obtenido_en_utc"]
    assert descargado.attrs["obtenido_en_utc"] <= pd.Timestamp.now(tz="UTC")


def test_reintento_error_429(monkeypatch):
    """HTTP 429 debe reintentarse tras el Retry-After indicado."""

    llamadas = []

    class RespuestaSimulada:
        status_code = 200
        text = ""

        def raise_for_status(self):
            if len(llamadas) == 1:
                error = requests.exceptions.HTTPError("429 Too Many Requests")
                error.response = requests.Response()
                error.response.status_code = 429
                error.response.headers["Retry-After"] = "7"
                raise error

        def json(self):
            return {"hourly": {"time": ["2026-01-01T00:00"], "cloud_cover": [25]}}

    def get_simulado(*args, **kwargs):
        llamadas.append(1)
        return RespuestaSimulada()

    monkeypatch.setattr(descargar_datos.requests, "get", get_simulado)

    # Registrar la espera solicitada sin dormir de verdad.
    esperas = []
    monkeypatch.setattr(descargar_datos.time, "sleep", esperas.append)

    resultado = descargar_datos.consultar_api(
        "https://api.example.com", {"hourly": "cloud_cover"}
    )

    assert len(llamadas) == 2
    assert esperas == [7.0]
    assert resultado["hourly"]["cloud_cover"] == [25]

def test_429_sin_retry_after_no_repite(monkeypatch):
    """Sin Retry-After no se hacen llamadas adicionales a Open-Meteo."""

    llamadas = []

    def get_simulado(*args, **kwargs):
        llamadas.append(1)
        respuesta = requests.Response()
        respuesta.status_code = 429
        respuesta.url = "https://api.example.com"
        return respuesta

    monkeypatch.setattr(descargar_datos.requests, "get", get_simulado)
    monkeypatch.setattr(descargar_datos.time, "sleep", lambda segundos: None)

    with pytest.raises(requests.exceptions.HTTPError):
        descargar_datos.consultar_api(
            "https://api.example.com", {"hourly": "cloud_cover"}
        )

    assert len(llamadas) == 1


def test_429_usa_cache_antigua_con_horas_futuras(monkeypatch, tmp_path):
    """Si el proveedor limita la consulta, se devuelve la caché aún útil."""

    monkeypatch.setattr(descargar_datos, "CARPETA_DATOS", tmp_path)
    hora_futura = pd.Timestamp.now(tz="UTC") + timedelta(hours=2)
    datos = pd.DataFrame(
        {
            "time": [hora_futura],
            **{variable: [20] for variable in descargar_datos.VARIABLES},
        }
    )
    ruta_cache = tmp_path / "madrid_forecast.csv"
    datos.to_csv(ruta_cache, index=False)
    mtime_antiguo = time.time() - 2 * 3600
    os.utime(ruta_cache, (mtime_antiguo, mtime_antiguo))

    def consulta_limitada(*args, **kwargs):
        respuesta = requests.Response()
        respuesta.status_code = 429
        respuesta.url = "https://api.open-meteo.com/v1/forecast"
        error = requests.exceptions.HTTPError("429 Too Many Requests")
        error.response = respuesta
        raise error

    monkeypatch.setattr(descargar_datos, "consultar_api", consulta_limitada)
    resultado = descargar_datos.descargar_forecast("madrid", 40.4, -3.7)

    assert resultado.attrs["cache_antigua"] is True
    assert resultado.attrs["obtenido_en_utc"] < pd.Timestamp.now(tz="UTC")
    assert resultado["time"].iloc[0] > pd.Timestamp.now(tz="UTC")

def test_no_reintento_error_400(monkeypatch):
    """HTTP 400 debe propagarse sin repetir la petición."""

    llamadas = []

    def get_simulado(*args, **kwargs):
        llamadas.append(1)

        respuesta = requests.Response()
        respuesta.status_code = 400
        respuesta.url = "https://api.example.com"

        return respuesta

    monkeypatch.setattr(descargar_datos.requests, "get", get_simulado)

    monkeypatch.setattr(descargar_datos.time, "sleep", lambda segundos: None)

    with pytest.raises(requests.exceptions.HTTPError):
        descargar_datos.consultar_api(
            "https://api.example.com", {"hourly": "cloud_cover"}
        )

    assert len(llamadas) == 1
