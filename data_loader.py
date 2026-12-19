"""Carga, limpieza y estandarización de datos de consumo/gasto de recursos escolares.

Esquema interno (formato "ancho", una fila por escuela y periodo):
    escuela, grupo, periodo, electricidad, agua, residuos, estudiantes
Las columnas `grupo`, `periodo` y `estudiantes` son opcionales.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

# Dataset público: Queensland state schools - utilities expenditure (CC BY 3.0 AU)
# Incluye electricidad, agua, alcantarillado y residuos por escuela.
DATASET_PAGE = "https://data.gov.au/data/dataset/queensland-state-schools-utilities-expenditure"
DEFAULT_URL = (
    "https://www.data.qld.gov.au/dataset/c8f9235f-b847-4cca-b596-cc314927eaed/resource/"
    "5ff99cdc-5faa-4e95-8469-e69ca9eabbd6/download/state_schools_2011_2012_utilities_data.xls"
)

RECURSOS = ["electricidad", "agua", "residuos"]
ETIQUETAS = {"electricidad": "Electricidad", "agua": "Agua", "residuos": "Residuos/basura"}

_PALABRAS_CLAVE = {
    "electricidad": ["electric", "energy", "power", "kwh"],
    "agua": ["water", "sewer"],
    "residuos": ["waste", "garbage", "refuse", "rubbish", "trash"],
    "escuela": ["school name", "school", "name", "centre", "campus"],
    "grupo": ["region", "district", "area", "sector", "type", "category", "lga", "suburb"],
    "periodo": ["year", "month", "period", "date"],
    "estudiantes": ["enrol", "student", "pupil"],
}


# --------------------------------------------------------------------------- #
# Lectura
# --------------------------------------------------------------------------- #
def leer_url(url: str, timeout: int = 60) -> bytes:
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.content


def hojas_disponibles(contenido: bytes, nombre: str) -> list[str]:
    if nombre.lower().endswith((".xls", ".xlsx", ".xlsm")):
        return pd.ExcelFile(io.BytesIO(contenido)).sheet_names
    return ["(csv)"]


def leer_tabla(contenido: bytes, nombre: str, hoja: str | None = None, fila_encabezado: int = 0) -> pd.DataFrame:
    """Lee Excel o CSV a un DataFrame crudo."""
    if nombre.lower().endswith((".xls", ".xlsx", ".xlsm")):
        df = pd.read_excel(io.BytesIO(contenido), sheet_name=hoja or 0, header=fila_encabezado)
    else:
        df = pd.read_csv(io.BytesIO(contenido), header=fila_encabezado, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").dropna(axis=1, how="all")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Mapeo de columnas
# --------------------------------------------------------------------------- #
def sugerir_columnas(df: pd.DataFrame) -> dict[str, list[str]]:
    """Heurística por palabras clave para proponer el mapeo de columnas."""
    cols = list(df.columns)
    sugerido: dict[str, list[str]] = {k: [] for k in _PALABRAS_CLAVE}
    for clave, palabras in _PALABRAS_CLAVE.items():
        for c in cols:
            if any(p in c.lower() for p in palabras):
                sugerido[clave].append(c)
    # Para campos de una sola columna, quedarnos con la primera coincidencia
    for k in ("escuela", "grupo", "periodo", "estudiantes"):
        sugerido[k] = sugerido[k][:1]
    return sugerido


def a_numerico(serie: pd.Series) -> pd.Series:
    """Convierte textos como '$1,234.50' a número."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)
    limpio = serie.astype(str).str.replace(r"[^0-9.\-]", "", regex=True).replace("", np.nan)
    return pd.to_numeric(limpio, errors="coerce")


def estandarizar(
    df: pd.DataFrame,
    col_escuela: str | None,
    cols_recursos: dict[str, list[str]],
    col_grupo: str | None = None,
    col_periodo: str | None = None,
    col_estudiantes: str | None = None,
) -> pd.DataFrame:
    """Devuelve el DataFrame en el esquema interno. Suma varias columnas por recurso."""
    out = pd.DataFrame(index=df.index)
    out["escuela"] = df[col_escuela].astype(str) if col_escuela else [f"Escuela {i + 1}" for i in df.index]
    out["grupo"] = df[col_grupo].astype(str) if col_grupo else "General"
    out["periodo"] = df[col_periodo].astype(str) if col_periodo else "Único"
    for r in RECURSOS:
        cols = cols_recursos.get(r, [])
        if cols:
            out[r] = pd.concat([a_numerico(df[c]) for c in cols], axis=1).sum(axis=1, min_count=1)
        else:
            out[r] = np.nan
    out["estudiantes"] = a_numerico(df[col_estudiantes]) if col_estudiantes else np.nan
    return out


def limpiar(df: pd.DataFrame, quitar_negativos: bool = True, quitar_vacios: bool = True) -> pd.DataFrame:
    df = df.copy()
    if quitar_negativos:
        for r in RECURSOS:
            df.loc[df[r] < 0, r] = np.nan
    presentes = [r for r in RECURSOS if df[r].notna().any()]
    if quitar_vacios and presentes:
        df = df.dropna(subset=presentes)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Datos de demostración (sintéticos, SOLO para probar la app sin conexión)
# --------------------------------------------------------------------------- #
def generar_demo(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nivel = rng.choice(["Primaria", "Secundaria", "Preparatoria"], n, p=[0.5, 0.3, 0.2])
    zona = rng.choice(["Norte", "Sur", "Centro", "Costa"], n)
    base = {"Primaria": 250, "Secundaria": 600, "Preparatoria": 900}
    est = np.array([base[x] for x in nivel]) * rng.lognormal(0, 0.3, n)
    clima = np.where(zona == "Costa", 1.25, 1.0)
    elec = (3000 + 22 * est) * clima * rng.lognormal(0, 0.25, n)
    agua = (1200 + 9 * est) * rng.lognormal(0, 0.3, n)
    res = (400 + 3.5 * est) * rng.lognormal(0, 0.35, n)
    periodo = rng.choice(["2023", "2024", "2025"], n)
    return pd.DataFrame(
        {
            "escuela": [f"Escuela demo {i + 1:03d}" for i in range(n)],
            "grupo": zona + " · " + nivel,
            "periodo": periodo,
            "electricidad": elec.round(2),
            "agua": agua.round(2),
            "residuos": res.round(2),
            "estudiantes": est.round(0),
        }
    )
