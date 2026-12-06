from datetime import UTC, datetime

import pytest

from meteora.horarios_meteoros import (
    DatosRadianteNoDisponibles,
    altura_radiante,
    calcular_horarios,
    descargar_radiante,
    extraer_radiante,
)


def test_altura_proxima_al_cenit_en_meridiano():
    # En Greenwich, con RA = GMST, el radiante pasa por el meridiano.
    instante = datetime(2026, 12, 14, tzinfo=UTC)
    jd = instante.timestamp() / 86400 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    gmst = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t
        - t**3 / 38710000
    ) % 360
    assert altura_radiante(instante, 40, 0, gmst, 40) == pytest.approx(90, abs=1e-5)


def test_radiante_invisible_en_polo_opuesto():
    instante = datetime(2026, 12, 14, tzinfo=UTC)
    assert altura_radiante(instante, -90, 0, 100, 40) == pytest.approx(-40, abs=1e-5)


def test_horas_favorables_cuando_sol_bajo_y_radiante_alto():
    # Tests deterministas: elevación solar simulada, sin depender de red/Astral.
    resultado = calcular_horarios(
        "2026-12-13",
        40,
        -3,
        "Europe/Madrid",
        100,
        45,
        paso_minutos=60,
        umbral_radiante_grados=0,
        elevacion_sol_fn=lambda *args: -20,
    )
    assert resultado["horas_favorables"] > 0
    assert all(x["oscuridad_astronomica"] for x in resultado["muestras"])
    assert resultado["franjas_favorables"]
    assert resultado["horas_favorables"] <= resultado["horas_oscuridad_astronomica"]


def test_sin_oscuridad_no_hay_franjas():
    resultado = calcular_horarios(
        "2026-06-01",
        51.5,
        0,
        "Europe/London",
        100,
        25,
        elevacion_sol_fn=lambda *args: 5,
    )
    assert resultado["horas_favorables"] == 0
    assert resultado["franjas_favorables"] == []


def test_luna_informa_el_tiempo_sobre_horizonte_en_la_franja(monkeypatch):
    monkeypatch.setattr("meteora.horarios_meteoros.moon.phase", lambda fecha: 14.0)
    monkeypatch.setattr(
        "meteora.horarios_meteoros.moon.elevation",
        lambda observador, instante: 15 if instante.hour < 6 else -10,
    )
    resultado = calcular_horarios(
        "2026-12-13",
        40,
        -3,
        "Europe/Madrid",
        120,
        90,
        elevacion_sol_fn=lambda *args: -20,
    )
    (franja,) = resultado["franjas_favorables"]
    assert franja["duracion_minutos"] == 18 * 60
    assert franja["luna"] == {"fase": "Luna llena", "minutos_sobre_horizonte": 6 * 60}


def test_zona_horaria_invalida():
    with pytest.raises(ValueError, match="Zona horaria"):
        calcular_horarios("2026-12-13", 40, -3, "Londres", 100, 25)


def test_datos_radiante_ausentes():
    with pytest.raises(DatosRadianteNoDisponibles):
        extraer_radiante({"shower": {"name": "Gemínidas"}})


def test_extraer_radiante_en_dict_anidado():
    assert extraer_radiante({"shower": {"radiant": {"ra": 112, "dec": 33}}}) == {
        "ascension_recta_grados": 112.0,
        "declinacion_grados": 33.0,
    }


def test_descarga_usa_codigo_y_fuente():
    class Respuesta:
        def raise_for_status(self):
            pass

        def json(self):
            return {"radiant": {"ra": 112, "dec": 33}}

    class Sesion:
        def get(self, url, **kwargs):
            assert url.endswith("/GEM")
            assert kwargs["timeout"] == 15
            return Respuesta()

    dato = descargar_radiante("gem", sesion=Sesion())
    assert dato["codigo"] == "GEM"
    assert dato["ascension_recta_grados"] == 112


def test_no_acepta_ra_invalida():
    with pytest.raises(ValueError, match="Ascensión recta"):
        altura_radiante(datetime.now(UTC), 40, 0, 400, 20)


def test_horario_lima_offset_incluido():
    resultado = calcular_horarios(
        "2026-12-13",
        -12,
        -77,
        "America/Lima",
        100,
        25,
        paso_minutos=60,
        elevacion_sol_fn=lambda *args: -20,
    )
    assert resultado["muestras"][0]["desde"].endswith("-05:00")


def test_rechaza_fecha_invalida():
    with pytest.raises(ValueError, match="Fecha inválida"):
        calcular_horarios("mal", 40, -3, "Europe/Madrid", 100, 25)
