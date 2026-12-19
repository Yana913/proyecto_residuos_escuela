"""Modelos de aprendizaje automático: agrupamiento, regresión y clasificación."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _escalador(nombre: str):
    return {"Estándar (z-score)": StandardScaler(), "Min-Max": MinMaxScaler()}[nombre]


# --------------------------------------------------------------------------- #
# Agrupamiento (K-Means)
# --------------------------------------------------------------------------- #
@dataclass
class ResultadoClustering:
    etiquetas: np.ndarray
    silueta: float
    inercia: float
    proyeccion: np.ndarray  # PCA 2D
    varianza_pca: tuple[float, float]
    centros_originales: pd.DataFrame


def agrupar(
    X: pd.DataFrame, k: int, escalado: str = "Estándar (z-score)", log: bool = True, semilla: int = 42
) -> ResultadoClustering:
    Xt = np.log1p(X.clip(lower=0)) if log else X.copy()
    Z = _escalador(escalado).fit_transform(Xt)
    km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(Z)
    sil = float(silhouette_score(Z, km.labels_)) if 1 < k < len(X) else float("nan")
    pca = PCA(n_components=2, random_state=semilla).fit(Z)
    proy = pca.transform(Z)
    centros = X.assign(_c=km.labels_).groupby("_c").median()
    centros.index.name = "grupo"
    return ResultadoClustering(
        km.labels_, sil, float(km.inertia_), proy, tuple(pca.explained_variance_ratio_[:2]), centros
    )


def curva_codo(X: pd.DataFrame, k_max: int, escalado: str, log: bool, semilla: int = 42) -> pd.DataFrame:
    Xt = np.log1p(X.clip(lower=0)) if log else X.copy()
    Z = _escalador(escalado).fit_transform(Xt)
    filas = []
    for k in range(2, min(k_max, len(X) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(Z)
        filas.append({"k": k, "inercia": km.inertia_, "silueta": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- #
# Regresión
# --------------------------------------------------------------------------- #
MODELOS_REG = {
    "Regresión lineal": lambda p: LinearRegression(),
    "Ridge": lambda p: Ridge(alpha=p.get("alpha", 1.0)),
    "Random Forest": lambda p: RandomForestRegressor(
        n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth") or None, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": lambda p: GradientBoostingRegressor(
        n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth") or 3, random_state=42
    ),
}


@dataclass
class ResultadoRegresion:
    modelo: Pipeline
    r2: float
    mae: float
    rmse: float
    y_test: np.ndarray
    y_pred: np.ndarray
    importancias: pd.DataFrame
    n_train: int
    n_test: int


def entrenar_regresion(
    X: pd.DataFrame, y: pd.Series, nombre: str, params: dict, test_size: float = 0.25, semilla: int = 42
) -> ResultadoRegresion:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=semilla)
    pipe = Pipeline([("esc", StandardScaler()), ("m", MODELOS_REG[nombre](params))]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    m = pipe.named_steps["m"]
    if hasattr(m, "feature_importances_"):
        imp = m.feature_importances_
    else:
        imp = np.abs(m.coef_)
        imp = imp / imp.sum() if imp.sum() else imp
    tabla = pd.DataFrame({"variable": X.columns, "importancia": imp}).sort_values("importancia", ascending=False)
    return ResultadoRegresion(
        pipe,
        float(r2_score(y_te, pred)),
        float(mean_absolute_error(y_te, pred)),
        float(np.sqrt(mean_squared_error(y_te, pred))),
        y_te.to_numpy(),
        pred,
        tabla,
        len(X_tr),
        len(X_te),
    )


# --------------------------------------------------------------------------- #
# Clasificación ("alto consumo" vs "normal")
# --------------------------------------------------------------------------- #
MODELOS_CLF = {
    "Regresión logística": lambda p: LogisticRegression(max_iter=1000, C=p.get("C", 1.0)),
    "Árbol de decisión": lambda p: DecisionTreeClassifier(max_depth=p.get("max_depth") or 4, random_state=42),
    "Random Forest": lambda p: RandomForestClassifier(
        n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth") or None, random_state=42, n_jobs=-1
    ),
}


@dataclass
class ResultadoClasificacion:
    modelo: Pipeline
    exactitud: float
    f1: float
    matriz: np.ndarray
    importancias: pd.DataFrame
    umbral: float
    n_train: int
    n_test: int


def entrenar_clasificacion(
    X: pd.DataFrame,
    y_continua: pd.Series,
    percentil: float,
    nombre: str,
    params: dict,
    test_size: float = 0.25,
    semilla: int = 42,
) -> ResultadoClasificacion:
    umbral = float(np.percentile(y_continua, percentil))
    y = (y_continua >= umbral).astype(int)
    estratificar = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=semilla, stratify=estratificar)
    pipe = Pipeline([("esc", StandardScaler()), ("m", MODELOS_CLF[nombre](params))]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    m = pipe.named_steps["m"]
    imp = m.feature_importances_ if hasattr(m, "feature_importances_") else np.abs(m.coef_).ravel()
    imp = imp / imp.sum() if imp.sum() else imp
    tabla = pd.DataFrame({"variable": X.columns, "importancia": imp}).sort_values("importancia", ascending=False)
    return ResultadoClasificacion(
        pipe,
        float(accuracy_score(y_te, pred)),
        float(f1_score(y_te, pred, zero_division=0)),
        confusion_matrix(y_te, pred, labels=[0, 1]),
        tabla,
        umbral,
        len(X_tr),
        len(X_te),
    )
