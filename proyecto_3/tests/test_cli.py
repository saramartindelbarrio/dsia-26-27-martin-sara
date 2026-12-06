from meteora import __main__ as cli


def test_pipeline_ejecuta_las_etapas_en_orden(monkeypatch):
    llamadas = []
    monkeypatch.setattr(
        cli.descargar_datos,
        "descargar_ubicaciones",
        lambda **args: llamadas.append(args),
    )
    monkeypatch.setattr(cli.procesar_datos, "main", lambda: llamadas.append("procesar"))
    monkeypatch.setattr(
        cli.entrenar_modelo, "main", lambda: llamadas.append("entrenar")
    )
    monkeypatch.setattr(
        cli.evaluacion_final, "main", lambda: llamadas.append("evaluar")
    )

    assert cli.main(["pipeline", "--inicio", "2024-01-26", "--fin", "2026-10-31"]) == 0
    assert llamadas == [
        {
            "modo": "historicos",
            "inicio": "2024-01-26",
            "fin": "2026-10-31",
            "modelo": None,
        },
        "procesar",
        "entrenar",
        "evaluar",
    ]


def test_pipeline_local_se_detiene_si_falla_una_etapa(monkeypatch, caplog):
    llamadas = []

    def fallar():
        llamadas.append("procesar")
        raise FileNotFoundError("Faltan CSV históricos")

    monkeypatch.setattr(
        cli.descargar_datos,
        "descargar_ubicaciones",
        lambda **args: llamadas.append("descargar"),
    )
    monkeypatch.setattr(cli.procesar_datos, "main", fallar)
    monkeypatch.setattr(
        cli.entrenar_modelo, "main", lambda: llamadas.append("entrenar")
    )
    monkeypatch.setattr(
        cli.evaluacion_final, "main", lambda: llamadas.append("evaluar")
    )

    assert cli.main(["pipeline", "--sin-descarga"]) == 1
    assert llamadas == ["procesar"]
    assert "Faltan CSV históricos" in caplog.text
