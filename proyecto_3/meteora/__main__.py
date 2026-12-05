"""Punto de entrada para el pipeline, la inferencia y las explicaciones de Meteora."""

import argparse
import json
import logging
import sys
from datetime import date

from . import (
    descargar_datos,
    entrenar_modelo,
    evaluacion_final,
    evaluar_modelo,
    explicar_predicciones,
    predecir,
    procesar_datos,
)
from .maximos_space_calendar import obtener_maximos

logger = logging.getLogger(__name__)

INICIO_HISTORICO = date(2024, 1, 26)
FIN_HISTORICO = date(2026, 10, 31)


def agregar_fechas(parser):
    parser.add_argument(
        "--inicio", type=date.fromisoformat, help="Inicio del histórico (AAAA-MM-DD)"
    )
    parser.add_argument(
        "--fin", type=date.fromisoformat, help="Fin del histórico (AAAA-MM-DD)"
    )
    parser.add_argument(
        "--modelo", help="Modelo meteorológico de Open-Meteo, por ejemplo gfs_global"
    )


def descargar(args):
    inicio = args.inicio or INICIO_HISTORICO
    fin = args.fin or FIN_HISTORICO
    if inicio > fin:
        raise ValueError(
            "La fecha de inicio debe ser anterior o igual a la fecha de fin."
        )
    descargar_datos.descargar_ubicaciones(
        modo=args.modo,
        inicio=inicio.isoformat(),
        fin=fin.isoformat(),
        modelo=args.modelo,
    )


def ejecutar_pipeline(args):
    if args.sin_descarga:
        if args.inicio is not None or args.fin is not None or args.modelo is not None:
            raise ValueError(
                "--sin-descarga reutiliza los CSV locales. Omite las opciones de descarga."
            )
    else:
        logger.info("Descargando Previous Runs y ERA5")
        descargar(args)
    logger.info("Procesando los datos históricos")
    procesar_datos.main()
    logger.info("Entrenando Random Forest")
    entrenar_modelo.main()
    logger.info("Evaluando frente a Open-Meteo en los conjuntos reservados")
    evaluacion_final.main()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m meteora", description=__doc__)
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    comandos = parser.add_subparsers(dest="comando", required=True)

    pipeline = comandos.add_parser(
        "pipeline", help="Descargar, procesar, entrenar y evaluar"
    )
    agregar_fechas(pipeline)
    pipeline.add_argument(
        "--sin-descarga", action="store_true", help="Reutilizar los CSV de data/raw"
    )
    pipeline.set_defaults(accion=ejecutar_pipeline, modo="historicos")

    descarga = comandos.add_parser("descargar", help="Descargar datos de Open-Meteo")
    descarga.add_argument("modo", choices=("historicos", "forecast"))
    agregar_fechas(descarga)
    descarga.set_defaults(accion=descargar)

    for nombre, descripcion, ejecutar in (
        ("procesar", "Preparar el dataset de entrenamiento", procesar_datos.main),
        ("validar", "Comparar hiperparámetros", evaluar_modelo.main),
        ("entrenar", "Entrenar y guardar Random Forest", entrenar_modelo.main),
        (
            "evaluar",
            "Evaluar el modelo en los conjuntos reservados",
            evaluacion_final.main,
        ),
    ):
        paso = comandos.add_parser(nombre, help=descripcion)
        paso.set_defaults(accion=lambda _, ejecutar=ejecutar: ejecutar())

    prediccion = comandos.add_parser(
        "predecir", help="Predecir nubosidad para una localidad"
    )
    predecir.configurar_argumentos(prediccion)
    prediccion.set_defaults(accion=predecir.ejecutar_cli)

    explicacion = comandos.add_parser(
        "explicar", help="Explicar una predicción guardada"
    )
    explicar_predicciones.configurar_argumentos(explicacion)
    explicacion.set_defaults(
        accion=lambda args: explicar_predicciones.ejecutar_cli(args, explicacion)
    )

    maximos = comandos.add_parser(
        "maximos", help="Consultar noches de máximo de lluvias de meteoros"
    )
    maximos.add_argument("anio", nargs="?", type=int, default=date.today().year)
    maximos.set_defaults(
        accion=lambda args: json.dump(
            obtener_maximos(args.anio), sys.stdout, ensure_ascii=False, indent=2
        )
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    try:
        args.accion(args)
    except (OSError, RuntimeError, ValueError) as error:
        logger.error("%s", error, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
