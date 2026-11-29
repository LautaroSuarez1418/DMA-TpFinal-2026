"""Ejercicio 4: evaluación de modelos con validación cruzada."""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.model_selection import cross_validate, KFold, StratifiedKFold


def _es_error(scoring):
    """Indica si una métrica de scikit-learn es un error con signo negativo.

    Recibe:
        scoring: nombre de una métrica de scikit-learn, o un scorer propio.

    Devuelve:
        True si es un nombre que empieza con "neg_"; False en cualquier otro caso.
    """
    return isinstance(scoring, str) and scoring.startswith("neg_")


def evaluate_model(model, X, y, k=5, random_state=42, metrics=None, cv=None, decimales=3):
    """
    Evalúa un modelo con k-fold CV (estratificado si es un clasificador).

    Recibe:
        model: estimador de scikit-learn o Pipeline (cada etapa se ajusta solo con el train de cada fold).
        X, y: variables y etiqueta (en binaria, etiqueta 0/1).
        k: cantidad de folds (por defecto 5). Se ignora si se pasa cv.
        random_state: semilla para que la partición sea reproducible.
        metrics: diccionario {nombre: métrica de scikit-learn}; si es None se eligen según el problema.
        cv: esquema de partición alternativo (por ejemplo TimeSeriesSplit).
        decimales: decimales con los que se redondea la tabla.

    Devuelve:
        DataFrame con una fila por métrica y las columnas "media" y "desvio" entre los folds.
    """
    clasificador = is_classifier(model)
    n_clases = len(np.unique(y)) if clasificador else None

    if clasificador and n_clases == 2 and set(np.unique(y)) != {0, 1}:
        raise ValueError("En clasificación binaria la etiqueta debe ser 0/1.")

    if cv is None:
        if clasificador:
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        else:
            cv = KFold(n_splits=k, shuffle=True, random_state=random_state)

    if metrics is None:
        if clasificador and n_clases == 2:
            metrics = {"accuracy": "accuracy", "f1": "f1", "auc": "roc_auc"}
        elif clasificador:
            metrics = {"accuracy": "accuracy", "f1": "f1_macro"}
            if hasattr(model, "predict_proba"):
                metrics["auc"] = "roc_auc_ovr"
            else:
                warnings.warn("El modelo no tiene predict_proba: se omite el AUC multiclase.")
        else:
            metrics = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

    res = cross_validate(model, X, y, cv=cv, scoring=metrics, error_score="raise")

    filas = {}
    for m, scorer in metrics.items():
        valores = res[f"test_{m}"]
        if _es_error(scorer):
            valores = -valores
        filas[m] = {"media": valores.mean(), "desvio": valores.std()}
    return pd.DataFrame(filas).T.round(decimales)
