"""Ejercicio 6: clustering (Santiago)."""
# Herramientas: pandas y numpy para tablas y cuentas, matplotlib para los gráficos,
# y de sklearn el estandarizador, K-means y la silueta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def prepare_log_scale(X):
    """
    Aplica logaritmo (log1p) a cada variable y después la estandariza.

    Recibe:
        X : DataFrame numérico (n_clientes, n_variables), con valores >= 0.

    Devuelve:
        DataFrame con las variables transformadas, con las mismas columnas
        e índice que X.
    """
    # Logaritmo para achicar a los clientes gigantes (en fiambrería el más grande compra
    # unas 50 veces lo que el del medio). Uso log1p (suma 1) para que no se rompa con un 0
    X_log = np.log1p(X)

    # Estandarizo para que todos los rubros hablen el mismo idioma: si no, frescos
    # (12.000 de promedio) le gana a fiambrería (1.500) solo por la unidad
    X_esc = StandardScaler().fit_transform(X_log)

    # Devuelvo la tabla con los mismos nombres de columnas y filas, así sigo sabiendo
    # qué cliente es cada uno
    return pd.DataFrame(X_esc, columns=X.columns, index=X.index)


def elbow_silhouette(X_model, k_range=range(2, 11), random_state=42):
    """
    Corre KMeans para varios valores de k y calcula la inercia y el
    coeficiente de silueta de cada uno.

    Recibe:
        X_model : DataFrame o array (n_clientes, n_variables) ya preparado
            para el modelo (por ejemplo, la salida de prepare_log_scale).
        k_range : valores de k a probar (todos >= 2).
        random_state : int, semilla para que los resultados sean reproducibles.

    Devuelve:
        dict con:
            "tabla"   -> DataFrame con columnas k, inercia y silueta
            "figura"  -> figura de matplotlib con el gráfico del codo y el de
                         silueta, con el k de mayor silueta marcado
    """
    # Pruebo K-means con cada k y anoto la inercia (cuánto "caminan" los clientes hasta
    # su centro, para el codo) y la silueta (si cada uno está más cerca de su grupo que del vecino)
    filas = []
    for k in k_range:
        modelo = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        etiquetas = modelo.fit_predict(X_model)
        filas.append({
            "k": k,
            "inercia": modelo.inertia_,
            "silueta": silhouette_score(X_model, etiquetas),
        })
    tabla = pd.DataFrame(filas)

    # Busco el k con la silueta más alta para marcarlo. Es una ayuda: la decisión final
    # también mira el sentido de negocio
    fila_mejor = tabla.loc[tabla["silueta"].idxmax()]
    k_mejor = int(fila_mejor["k"])

    # Los dos gráficos lado a lado: el codo a la izquierda y la silueta a la derecha
    fig, (ax_codo, ax_sil) = plt.subplots(1, 2, figsize=(12, 4))

    ax_codo.plot(tabla["k"], tabla["inercia"], marker="o")
    ax_codo.axvline(k_mejor, color="red", linestyle="--", label=f"k = {k_mejor}")
    ax_codo.set_title("Método del codo")
    ax_codo.set_xlabel("k (cantidad de grupos)")
    ax_codo.set_ylabel("Inercia")
    ax_codo.legend()

    ax_sil.plot(tabla["k"], tabla["silueta"], marker="o")
    ax_sil.scatter(k_mejor, fila_mejor["silueta"], color="red", s=100, zorder=3,
                   label=f"Mayor silueta: k = {k_mejor}")
    ax_sil.axvline(k_mejor, color="red", linestyle="--")
    ax_sil.set_title("Coeficiente de silueta")
    ax_sil.set_xlabel("k (cantidad de grupos)")
    ax_sil.set_ylabel("Silueta promedio")
    ax_sil.legend()

    fig.tight_layout()

    # Devuelvo la tabla y el gráfico sin mostrarlos; los muestra el notebook
    return {"tabla": tabla, "figura": fig}


def profile_clusters(X, labels, X_model=None):
    """
    Describe cada grupo con el promedio de las variables originales y lo
    compara con el promedio general.

    Recibe:
        X : DataFrame con la tabla original sin escalar (n_clientes, n_variables).
        labels : array (n_clientes,) con el grupo asignado a cada cliente.
        X_model : DataFrame o array opcional con los datos usados para
            agrupar; si es None, la silueta se calcula sobre X.

    Devuelve:
        dict con:
            "perfil"     -> DataFrame con una fila por grupo y una fila "Total":
                            columna n_clientes y el promedio de cada variable
            "desvio_pct" -> DataFrame con una fila por grupo: diferencia % del
                            promedio del grupo respecto del promedio general,
                            redondeada sin decimales
            "silueta"    -> coeficiente de silueta global
    """
    # Paso las etiquetas a array por si vienen como lista o como columna
    labels = np.asarray(labels)

    # Promedio de cada rubro dentro de cada grupo: el "cliente típico" de cada grupo
    grupos = X.groupby(labels)
    perfil_grupos = grupos.mean()
    perfil_grupos.index.name = "grupo"

    # Promedio general (el cliente típico del total) y cuántos clientes tiene cada grupo,
    # para ver cuánto pesa cada uno
    promedio_general = X.mean()
    fila_total = pd.DataFrame([promedio_general], index=["Total"])

    perfil = pd.concat([perfil_grupos, fila_total])
    perfil.insert(0, "n_clientes", list(grupos.size()) + [len(X)])

    # Cuánto se aparta cada grupo del promedio general, en %. De acá salen los nombres:
    # los desvíos más fuertes son los que definen al grupo
    desvio_pct = ((perfil_grupos - promedio_general) / promedio_general * 100).round(0)

    # La silueta va con los datos preparados (log + estandarizado), que son los que usó
    # K-means. Con los crudos mide otra cosa (en la prueba dio 0,30 contra 0,08)
    datos_silueta = X if X_model is None else X_model
    silueta = silhouette_score(datos_silueta, labels)

    # Devuelvo las tres cosas que pide la consigna: perfil, desvío y silueta
    return {"perfil": perfil, "desvio_pct": desvio_pct, "silueta": silueta}
