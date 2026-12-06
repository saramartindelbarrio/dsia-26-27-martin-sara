from types import SimpleNamespace

import pandas as pd
import pytest

from meteora import cliente_ia as nv
from meteora.explicar_predicciones import (
    ejecutar,
    formatear_fecha_hora,
    seleccionar_prediccion,
)


def test_prompt_con_dos_nubosidades():
    prompt = nv.crear_prompt("Madrid", "2026-11-15", 65, 40, "random_forest")

    assert "65.0 %" in prompt
    assert "40.0 %" in prompt
    assert "Random Forest" in prompt


def test_mock_random_forest():
    texto = nv.explicar_nubosidad(
        "Madrid", "2026-11-15", 65, 40, "random_forest", mock=True
    )

    assert "65.0 %" in texto
    assert "40.0 %" in texto
    assert "Random Forest" in texto


def test_mock_open_meteo():
    texto = nv.explicar_nubosidad(
        "Madrid", "2026-11-15", 20, 20, "open_meteo", mock=True
    )

    assert "Open-Meteo" in texto
    assert "Random Forest" not in texto


def test_nubosidad_invalida():
    with pytest.raises(ValueError):
        nv.explicar_nubosidad(
            "Madrid", "2026-11-15", 120, 40, "random_forest", mock=True
        )


def test_cliente_nvidia_simulado(monkeypatch):
    # No utiliza Internet ni una API key real
    monkeypatch.setenv("NVIDIA_API_KEY", "clave_ficticia")
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")

    class CompletionsFalso:
        def create(self, **kwargs):
            assert kwargs["model"] == ("nvidia/nemotron-3.5-super-vl-120b-a12b")

            assert kwargs["stream"] is False

            assert "65.0 %" in kwargs["messages"][0]["content"]
            assert "40.0 %" in kwargs["messages"][0]["content"]

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Explicación simulada de NVIDIA."
                        )
                    )
                ]
            )

    class ClienteFalso:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == ("https://integrate.api.nvidia.com/v1")

            self.chat = SimpleNamespace(completions=CompletionsFalso())

    monkeypatch.setattr(nv, "OpenAI", ClienteFalso)

    resultado = nv.explicar_nubosidad(
        "Madrid", "2026-11-15", 65, 40, "random_forest", mock=False
    )

    assert resultado == "Explicación simulada de NVIDIA."


def test_integracion_csv_mock(tmp_path):
    # Crear CSV temporal sin modificar los datos del proyecto
    ruta = tmp_path / "predicciones.csv"

    datos = pd.DataFrame(
        [
            {
                "time": "2026-11-15T12:00:00Z",
                "lead_days": 3,
                "cloud_cover_forecast": 65.0,
                "cloud_cover_predicted": 40.0,
                "metodo": "random_forest",
                "zona_horaria": "Europe/Madrid",
            }
        ]
    )

    datos.to_csv(ruta, index=False)

    resultado = ejecutar(ruta_csv=ruta, ubicacion="Madrid", lead_days=3, mock=True)

    assert "65.0 %" in resultado
    assert "40.0 %" in resultado
    assert "13:00" in resultado
    assert "hora peninsular" in resultado


def test_fecha_hora_peninsula():

    datos = pd.DataFrame(
        [
            {
                "time": "2026-11-15T22:00:00Z",
                "lead_days": 3,
                "cloud_cover_forecast": 76.0,
                "cloud_cover_predicted": 70.06,
                "metodo": "random_forest",
                "zona_horaria": "Europe/Madrid",
            }
        ]
    )

    fila = seleccionar_prediccion(
        datos, fecha="2026-11-15", hora=23, zona_horaria="Europe/Madrid"
    )

    assert fila["cloud_cover_forecast"] == 76.0

    fecha_texto = formatear_fecha_hora(fila["time"], "Europe/Madrid")

    assert "15/11/2026" in fecha_texto
    assert "23:00" in fecha_texto
    assert "hora peninsular" in fecha_texto


def test_fecha_hora_canarias():

    datos = pd.DataFrame(
        [
            {
                "time": "2026-11-15T23:00:00Z",
                "lead_days": 3,
                "cloud_cover_forecast": 50.0,
                "cloud_cover_predicted": 45.0,
                "metodo": "random_forest",
                "zona_horaria": "Atlantic/Canary",
            }
        ]
    )

    fila = seleccionar_prediccion(
        datos, fecha="2026-11-15", hora=23, zona_horaria="Atlantic/Canary"
    )

    assert fila["cloud_cover_forecast"] == 50.0

    fecha_texto = formatear_fecha_hora(fila["time"], "Atlantic/Canary")

    assert "15/11/2026" in fecha_texto
    assert "23:00" in fecha_texto
    assert "hora de Canarias" in fecha_texto


def test_nvidia_sin_api_key(monkeypatch):
    # Eliminar la clave solo durante este test
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        nv.explicar_nubosidad(
            "Madrid", "15/11/2026", 65, 40, "random_forest", mock=False
        )


def test_nvidia_respuesta_vacia(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "clave_ficticia")

    class CompletionsFalso:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=""))]
            )

    class ClienteFalso:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=CompletionsFalso())

    monkeypatch.setattr(nv, "OpenAI", ClienteFalso)

    with pytest.raises(ValueError, match="respuesta vacía"):
        nv.explicar_nubosidad(
            "Madrid", "15/11/2026", 65, 40, "random_forest", mock=False
        )


def test_nvidia_metodo_desconocido():
    with pytest.raises(ValueError, match="Método desconocido"):
        nv.explicar_nubosidad(
            "Madrid", "15/11/2026", 65, 40, "metodo_inventado", mock=True
        )


def test_nvidia_error_api(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "clave_ficticia")

    class CompletionsFalso:
        def create(self, **kwargs):
            raise nv.OpenAIError("Error simulado de NVIDIA")

    class ClienteFalso:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=CompletionsFalso())

    monkeypatch.setattr(nv, "OpenAI", ClienteFalso)

    with pytest.raises(
        nv.AIClientError, match="No se pudo obtener una respuesta de NVIDIA"
    ):
        nv.explicar_nubosidad(
            "Madrid", "15/11/2026", 65, 40, "random_forest", mock=False
        )


from meteora.cliente_ia import crear_prompt


def test_prompt_incluye_evaluacion_astronomica():
    evaluacion = (
        "Oscuridad: noche astronómica. "
        "Nubosidad: 15 %. "
        "SQM estimado: 18.5. "
        "Bortle aproximado: 8-9. "
        "Radiancia VIIRS: 30 nW/cm²/sr. "
        "Recomendación: observación limitada "
        "por contaminación lumínica."
    )

    prompt = crear_prompt(
        ubicacion="Madrid",
        fecha="01/12/2026 a las 23:00 (CET)",
        nubosidad_forecast=20.0,
        nubosidad_predicted=15.0,
        metodo="random_forest",
        recomendacion=evaluacion,
    )

    assert "Madrid" in prompt
    assert "23:00" in prompt
    assert "Random Forest" in prompt
    assert "Bortle aproximado: 8-9" in prompt
    assert "SQM estimado: 18.5" in prompt
    assert "Radiancia VIIRS" in prompt
    assert "observación limitada" in prompt
    assert "No inventes" in prompt


def test_contrato_admite_un_proveedor_alternativo():
    class ClienteFalso:
        def explicar(self, solicitud):
            assert solicitud.ubicacion == "Madrid"
            assert solicitud.nubosidad_predicted == 40.0
            return "Explicación alternativa"

    assert (
        nv.explicar_nubosidad(
            "Madrid",
            "15/11/2026",
            65,
            40,
            "random_forest",
            cliente=ClienteFalso(),
        )
        == "Explicación alternativa"
    )


@pytest.mark.parametrize(("estado", "intentos_esperados"), [(429, 2), (401, 1)])
def test_nvidia_reintenta_fallos_temporales(monkeypatch, estado, intentos_esperados):
    import httpx

    monkeypatch.setenv("NVIDIA_API_KEY", "clave_ficticia")
    solicitudes = []

    def responder(request):
        solicitudes.append(request)
        if len(solicitudes) == 1:
            return httpx.Response(
                estado,
                headers={"retry-after": "0.001"},
                json={"error": {"message": "Simulado"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "simulada",
                "created": 0,
                "model": "nvidia-simulado",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Explicación tras reintento",
                        },
                    }
                ],
            },
        )

    sdk = nv.OpenAI
    with httpx.Client(transport=httpx.MockTransport(responder)) as http:
        monkeypatch.setattr(
            nv, "OpenAI", lambda **kwargs: sdk(http_client=http, **kwargs)
        )
        args = ("Madrid", "15/11/2026", 65, 40, "random_forest")
        if estado == 429:
            assert (
                nv.explicar_nubosidad(*args, mock=False) == "Explicación tras reintento"
            )
        else:
            with pytest.raises(nv.AIClientError):
                nv.explicar_nubosidad(*args, mock=False)
    assert len(solicitudes) == intentos_esperados
