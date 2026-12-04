"""Ubicaciones, variables y rutas del proyecto Meteora."""

from pathlib import Path


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent

UBICACIONES = [
    # NORTE ATLÁNTICO Y CANTÁBRICO
    {"nombre": "a_coruna", "latitud": 43.3708, "longitud": -8.3958},
    # INTERIOR PENINSULAR
    {"nombre": "madrid", "latitud": 40.4667, "longitud": -3.5556},
    {"nombre": "leon", "latitud": 42.5998, "longitud": -5.5717},
    # MEDITERRÁNEO
    {"nombre": "barcelona", "latitud": 41.3879, "longitud": 2.1699},
    {"nombre": "almeria", "latitud": 36.8401, "longitud": -2.4679},
    # SUR PENINSULAR
    {"nombre": "granada", "latitud": 37.1764, "longitud": -3.5979},
    {"nombre": "santa_cruz_tenerife", "latitud": 28.4636, "longitud": -16.2518}]
    
UBICACIONES_TEST = [
    "granada",
    "barcelona"
]

VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "precipitation",
    "relative_humidity_2m",
    "dew_point_2m",
    "cloud_cover",
]

VARIABLES_ERA5 = [
    "cloud_cover"
]
