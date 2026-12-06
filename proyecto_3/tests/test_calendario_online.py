from datetime import UTC, datetime

import pytest

from meteora.calendario_online import (
    ErrorCalendario,
    descargar_calendario,
    leer_csv,
    obtener_calendario,
    periodos_en_anio,
    transformar_respuesta,
)

DATOS = {
    "showers": [
        {
            "code": "GEM",
            "name": "Geminids",
            "active": {"start": "12-04", "end": "12-20"},
            "radiant": {"dec": 33.0},
            "zhr": 150,
        },
        {
            "code": "QUA",
            "name": "Quadrantids",
            "active": {"start": "12-28", "end": "01-12"},
            "radiant": {"dec": 49.0},
        },
    ]
}


class RespuestaFalsa:
    def raise_for_status(self):
        pass

    def json(self):
        return DATOS


class SesionFalsa:
    def get(self, url, **kwargs):
        assert url.endswith("/showers")
        return RespuestaFalsa()


def test_transformacion_sin_inventar_fecha_maximo():
    filas = transformar_respuesta(DATOS, datetime(2026, 11, 28, tzinfo=UTC))
    assert len(filas) == 2
    gem = next(x for x in filas if x["codigo"] == "GEM")
    assert gem["maximo_fecha"] == ""
    assert gem["declinacion_radiante"] == "33.0"


def test_descargar_y_leer_csv(tmp_path):
    ruta = tmp_path / "meteor.csv"
    descargar_calendario(sesion=SesionFalsa(), destino=ruta)
    assert len(leer_csv(ruta)) == 2
    assert "GEM" in ruta.read_text(encoding="utf-8")


def test_cache_sin_segunda_descarga(tmp_path):
    ruta = tmp_path / "meteor.csv"
    descargar_calendario(sesion=SesionFalsa(), destino=ruta)

    class SinInternet:
        def get(self, *args, **kwargs):
            raise AssertionError("No debería hacer otra consulta")

    resultado = obtener_calendario(ruta=ruta, sesion=SinInternet())
    assert resultado["total"] == 2


def test_error_sin_catalogo():
    with pytest.raises(ErrorCalendario):
        transformar_respuesta({"showers": []})


def test_periodo_cruza_anio():
    lluvia = {"inicio_mmdd": "12-28", "fin_mmdd": "01-12"}
    assert {"inicio": "2026-12-28", "fin": "2027-01-12"} in periodos_en_anio(
        lluvia, 2027
    )
