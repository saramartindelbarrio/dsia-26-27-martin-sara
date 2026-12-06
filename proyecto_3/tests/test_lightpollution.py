import pytest

from meteora import cliente_lightpollution as lp


def test_conversion_sqm():
    # Arrange: valor artificial conocido
    brillo = 0.0

    # Act
    resultado = lp.convertir_a_sqm(brillo)

    # Assert: aproximadamente 22 mag/arcsec²
    assert 21.9 < resultado < 22.1


def test_consulta_lightpollution_simulada(monkeypatch):
    # Arrange
    monkeypatch.setenv(
        "LIGHTPOLLUTIONMAP_API_KEY",
        "clave_ficticia",
    )

    class RespuestaFalsa:
        text = "1.5"

        def raise_for_status(self):
            pass

    def get_falso(url, params, timeout):
        assert url == lp.URL_API
        assert params["ql"] == "sb_2025"
        assert params["qt"] == "point"
        assert params["qd"] == "-3.7038,40.4168"
        assert params["key"] == "clave_ficticia"
        return RespuestaFalsa()

    monkeypatch.setattr(lp.requests, "get", get_falso)

    # Act
    resultado = lp.consultar_brillo(-3.7038, 40.4168)

    # Assert
    assert resultado["brillo_artificial_mcd_m2"] == 1.5
    assert resultado["sqm_estimado"] > 0
    assert resultado["capa"] == "sb_2025"


def test_cuota_agotada(monkeypatch):
    # Arrange
    monkeypatch.setenv(
        "LIGHTPOLLUTIONMAP_API_KEY",
        "clave_ficticia",
    )

    class RespuestaFalsa:
        text = "Daily quota exceeded."

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        lp.requests,
        "get",
        lambda *args, **kwargs: RespuestaFalsa(),
    )

    # Act + Assert
    with pytest.raises(
        lp.LightPollutionError, match="Se ha alcanzado el límite diario"
    ):
        lp.consultar_brillo(-3.7038, 40.4168)


@pytest.mark.parametrize(
    "sqm, esperado",
    [
        (22.0, "1"),
        (21.95, "2"),
        (21.75, "3"),
        (21.0, "4"),
        (20.0, "5"),
        (19.2, "6"),
        (18.6, "7"),
        (18.2, "8-9"),
    ],
)
def test_clasificacion_bortle(sqm, esperado):
    clase, descripcion = lp.clasificar_bortle(sqm)
    assert clase == esperado
    assert isinstance(descripcion, str)
    assert descripcion


def test_recomendador_incluye_sqm_y_bortle(monkeypatch):
    from meteora import recomendador

    # Arrange: simular que ya es noche astronómica
    monkeypatch.setattr(
        recomendador, "calcular_oscuridad", lambda *args: ("noche astronómica", -25.0)
    )

    datos_lightpollution = {
        "sqm_estimado": 18.20,
        "bortle_aproximado": "8-9",
        "clase_bortle": "Cielo urbano",
    }

    # Act
    resultado = recomendador.recomendar_observacion(
        nubosidad=25,
        latitud=40.4168,
        longitud=-3.7038,
        fecha_utc="2026-11-28T23:00:00Z",
        datos_viirs=None,
        datos_lightpollution=datos_lightpollution,
    )

    # Assert
    assert "18.20" in resultado["texto"]
    assert "8-9" in resultado["texto"]
    assert "Cielo urbano" in resultado["texto"]
    assert resultado["datos_lightpollution"] == datos_lightpollution
