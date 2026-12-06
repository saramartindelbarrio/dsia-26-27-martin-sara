import pytest

from meteora import recomendador


@pytest.mark.parametrize(
    "estado,nubosidad,bortle,esperado",
    [
        ("día", 10, "2", "No es noche astronómica"),
        ("noche astronómica", 85, "2", "Poco favorable"),
        ("noche astronómica", 10, "8-9", "Poco favorable"),
        ("noche astronómica", 10, "2", "Condiciones favorables"),
        ("noche astronómica", 10, "4", "objetos brillantes"),
        ("noche astronómica", 10, "7", "Observación limitada"),
        ("noche astronómica", 50, "2", "Condiciones intermedias"),
        ("noche astronómica", 10, None, "no está evaluada"),
    ],
)
def test_recomendacion_combina_factores(
    monkeypatch, estado, nubosidad, bortle, esperado
):
    monkeypatch.setattr(
        recomendador,
        "calcular_oscuridad",
        lambda *args: (estado, -25.0 if estado != "día" else 15.0),
    )

    datos_lum = None

    if bortle is not None:
        datos_lum = {
            "sqm_estimado": 21.0,
            "bortle_aproximado": bortle,
            "clase_bortle": "Clasificación simulada",
        }

    resultado = recomendador.recomendar_observacion(
        nubosidad=nubosidad,
        latitud=40.4165,
        longitud=-3.70256,
        fecha_utc="2026-12-01T22:00:00Z",
        datos_viirs=None,
        datos_lightpollution=datos_lum,
    )

    assert esperado in resultado["conclusion"]
    assert resultado["conclusion"] in resultado["texto"]
