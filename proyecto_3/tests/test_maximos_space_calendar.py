import json

import pytest
import requests

from meteora import maximos_space_calendar as modulo

DATOS = {
    "name": "Meteor showers",
    "events": [
        {
            "title": "Geminid Meteor Shower — Peak Night",
            "start": "2026-12-13",
            "end": "2026-12-14",
        },
        {"title": "Perseid Meteor Shower — Peak Night", "start": "2027-08-12"},
        {
            "title": "Southern Delta Aquariid Meteor Shower — Peak Night",
            "start": {"date": "2027-07-30"},
        },
    ],
}


def test_normaliza_fechas_y_codigos():
    resultado = modulo.normalizar_eventos(DATOS)
    assert [(x["codigo"], x["inicio"]) for x in resultado] == [
        ("GEM", "2026-12-13"),
        ("SDA", "2027-07-30"),
        ("PER", "2027-08-12"),
    ]


def test_no_inventa_segunda_noche():
    assert modulo.normalizar_eventos(DATOS)[0]["fin"] == "2026-12-13"


def test_rechaza_json_sin_eventos():
    with pytest.raises(modulo.ErrorMaximosSpaceCalendar):
        modulo.normalizar_eventos({"events": []})


def test_rechaza_formato_desconocido():
    with pytest.raises(modulo.ErrorMaximosSpaceCalendar):
        modulo.normalizar_eventos(
            {"events": [{"title": "Unknown", "start": "2026-01-01"}]}
        )


class Respuesta:
    def raise_for_status(self):
        pass

    def json(self):
        return DATOS


def test_descarga_guarda_y_filtra(monkeypatch, tmp_path):
    llamadas = []

    def descargar(*args, **kwargs):
        llamadas.append(1)
        return Respuesta()

    monkeypatch.setattr(modulo.requests, "get", descargar)
    ruta = tmp_path / "maximos.json"
    primero = modulo.obtener_maximos(2026, ruta)
    segundo = modulo.obtener_maximos(2027, ruta)
    assert primero["total"] == 1
    assert segundo["total"] == 2
    assert len(llamadas) == 1
    assert json.loads(ruta.read_text(encoding="utf-8"))["maximos"]


def test_fallo_remoto_conserva_cache(monkeypatch, tmp_path):
    ruta = tmp_path / "maximos.json"
    ruta.write_text(
        json.dumps({"maximos": modulo.normalizar_eventos(DATOS)}), encoding="utf-8"
    )
    monkeypatch.setattr(modulo, "_cache_valida", lambda *a: False)

    def fallo(*args, **kwargs):
        raise requests.ConnectionError("Sin acceso")

    monkeypatch.setattr(modulo.requests, "get", fallo)
    respuesta = modulo.obtener_maximos(2026, ruta)
    assert respuesta["total"] == 1
    assert respuesta["actualizacion_pendiente"] is True


def test_fallo_sin_cache(monkeypatch, tmp_path):
    def fallo(*args, **kwargs):
        raise requests.ConnectionError("Sin acceso")

    monkeypatch.setattr(modulo.requests, "get", fallo)
    with pytest.raises(modulo.ErrorMaximosSpaceCalendar):
        modulo.obtener_maximos(2026, tmp_path / "no-existe.json")


def test_anio_sin_maximos_no_se_extrapola(monkeypatch, tmp_path):
    monkeypatch.setattr(modulo.requests, "get", lambda *a, **k: Respuesta())
    assert modulo.obtener_maximos(2030, tmp_path / "maximos.json")["maximos"] == []
