"""
toolkit.py
Funciones reutilizables del pipeline del Examen de Data Mining Avanzado 2026.
Cada mini-práctica agrega acá sus funciones y el Ejercicio 10 importa este archivo.

Contenido:
    Ejercicio 2 (LSTM): make_sequences(), build_lstm(), lstm_param_count(),
                        forecast_errors(), plot_forecast()
    Ejercicio 3 (SVM):  plot_decision_boundary(), compare_svm(), boundary_legend(),
                        compare_svr_epsilon()
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

# Colores y marcadores de las clases 0 y 1. Azul y naranja se distinguen también
# con daltonismo, y la forma distinta sirve si el PDF se imprime en blanco y negro.
COLORES_CLASE = ["#257de0", "#f47230"]
MARCADORES_CLASE = ["o", "s"]
TINTA = "#191919"        # líneas y títulos
TINTA_SUAVE = "#666666"  # números de los ejes


def _formato_eje(ax):
    """
    Pone los bordes y números del eje en gris, para que resalten los datos.

    Recibe:
        ax: eje de matplotlib.
    Devuelve:
        nada (modifica el eje).
    """
    ax.tick_params(colors=TINTA_SUAVE, labelsize=7)
    for borde in ax.spines.values():
        borde.set_color("#c2c2c2")


# =============================================================================
# Ejercicio 2 - Arquitecturas profundas (LSTM para series de tiempo)
# =============================================================================

def make_sequences(series, window):
    """
    Arma las ventanas deslizantes para entrenar una red recurrente con una serie de tiempo.

    Recibe:
        series: array 1D con la serie ordenada en el tiempo.
        window: cantidad de valores pasados que se usan para predecir el siguiente (ej. 12 meses).
    Devuelve:
        X: array (n - window, window, 1). Cada fila es una ventana de `window` valores
           consecutivos; el 1 del final es la cantidad de variables por paso (serie univariada).
        y: array (n - window,) con el valor que sigue a cada ventana.
    """
    # Es la misma idea del notebook de la Teoría 12 (allá con ventanas de 60 días): se va
    # corriendo la ventana de a un paso, "como lonjas" según la explicación de clase.
    # En flights usamos window=12 para que la red vea un ciclo estacional completo.
    series = np.asarray(series, dtype=float)
    X = np.array([series[i:i + window] for i in range(len(series) - window)])
    y = series[window:]
    # Keras espera 3 dimensiones (ejemplos, pasos de tiempo, variables): agregamos la última
    return X[..., np.newaxis], y


def build_lstm(window, units=50, n_features=1, learning_rate=0.001):
    """
    Arma y compila una red con una capa LSTM y una neurona de salida (regresión).

    Recibe:
        window: largo de cada secuencia de entrada (pasos de tiempo).
        units: cantidad de unidades (neuronas) de la capa LSTM.
        n_features: variables por paso de tiempo (1 en una serie univariada).
        learning_rate: tasa de aprendizaje del optimizador Adam.
    Devuelve:
        modelo de Keras compilado, con pérdida MSE (error cuadrático medio).
    """
    import keras  # lo importamos acá adentro: así el resto del toolkit anda en una PC sin TensorFlow

    # 50 unidades como en la Teoría 12. Probamos también 16 y 32: los resultados variaban
    # más por la semilla que por la cantidad de unidades, así que nos quedamos con 50.
    modelo = keras.Sequential([
        keras.Input(shape=(window, n_features)),
        keras.layers.LSTM(units),  # devuelve solo el último estado oculto h_t (units valores)
        keras.layers.Dense(1),     # combina esos valores en un número: la predicción
    ])
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return modelo


def lstm_param_count(units, input_dim, dense_units=1):
    """
    Calcula a mano la cantidad de parámetros de una capa LSTM (como la cuenta Keras)
    seguida de una capa Dense.

    Cada una de las 4 compuertas (olvido, entrada, candidato y salida) tiene:
        W: pesos que multiplican la entrada x_t          -> units * input_dim
        U: pesos que multiplican el estado anterior h_t-1 -> units * units
        b: un sesgo por unidad                            -> units

    Recibe:
        units: unidades de la LSTM.
        input_dim: variables por paso de tiempo.
        dense_units: neuronas de la capa de salida.
    Devuelve:
        dict con el detalle por compuerta y los totales de cada capa.
    """
    # La usamos para comprobar la cuenta hecha a mano contra model.summary().
    # Ojo: PyTorch pone dos sesgos por compuerta, ahí daría 4 * units * (units + input_dim + 2).
    por_compuerta = units * input_dim + units * units + units
    lstm = 4 * por_compuerta
    dense = units * dense_units + dense_units
    return {
        "W por compuerta (units x input_dim)": units * input_dim,
        "U por compuerta (units x units)": units * units,
        "b por compuerta (units)": units,
        "total por compuerta": por_compuerta,
        "capa LSTM (4 compuertas)": lstm,
        "capa Dense (units x salidas + sesgos)": dense,
        "total del modelo": lstm + dense,
    }


def forecast_errors(real, predicted):
    """
    Calcula tres medidas de error de un pronóstico.

    Recibe:
        real, predicted: arrays del mismo largo.
    Devuelve:
        dict con RMSE (raíz del error cuadrático medio, en las unidades de la serie),
        MAE (error absoluto medio) y MAPE (error porcentual absoluto medio, en %).
    """
    # Agregamos el MAPE porque es el más fácil de explicar a alguien que no es del área
    # ("se equivoca en promedio un 5 %"); RMSE y MAE quedan en las unidades de la serie.
    real = np.asarray(real, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - real
    return {"RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAE": float(np.mean(np.abs(error))),
            "MAPE %": float(np.mean(np.abs(error) / np.abs(real)) * 100)}


def plot_forecast(dates, real, predicted, baseline=None, ax=None, title=None,
                  label_pred="LSTM", label_base="referencia"):
    """
    Grafica los valores reales de una serie contra los predichos.

    Recibe:
        dates: fechas del eje x. real, predicted: arrays del mismo largo que dates.
        baseline: opcional, una predicción de referencia para comparar (ej. ingenua).
        ax: eje de matplotlib (si es None se crea una figura nueva).
        title: título del gráfico.
        label_pred, label_base: nombres que aparecen en la leyenda.
    Devuelve:
        ax con el gráfico.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(dates, real, color=TINTA, lw=2, marker="o", ms=4, label="real")
    ax.plot(dates, predicted, color=COLORES_CLASE[0], lw=2, marker="s", ms=4, label=label_pred)
    if baseline is not None:
        ax.plot(dates, baseline, color=COLORES_CLASE[1], lw=1.5, ls="--", marker="^", ms=4,
                label=label_base)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    _formato_eje(ax)
    if title:
        ax.set_title(title, fontsize=10, color=TINTA)
    ax.legend(frameon=False, fontsize=8)
    return ax


# =============================================================================
# Ejercicio 3 - Support Vector Machines
# =============================================================================

def plot_decision_boundary(model, X, y, ax=None, title=None, resolution=300):
    """
    Grafica la frontera de decisión de un clasificador binario ya entrenado con 2 variables.
    Si el modelo es una SVM (sola o al final de un Pipeline) también dibuja los márgenes
    y marca los vectores soporte.

    Recibe:
        model: clasificador entrenado (por ejemplo un Pipeline de escalado + SVC).
        X: array (n, 2) con los datos de ENTRENAMIENTO del modelo. Tienen que ser esos,
           porque los vectores soporte se ubican por su posición dentro de X.
        y: array (n,) con las clases 0 y 1.
        ax: eje de matplotlib donde dibujar. Si es None se crea una figura nueva.
        title: título del gráfico (opcional).
        resolution: puntos por lado de la grilla con la que se pintan las regiones.
    Devuelve:
        ax: el eje con el gráfico.
    """
    figura_nueva = ax is None
    if figura_nueva:
        _, ax = plt.subplots(figsize=(5, 4))

    # 1) Grilla de puntos que cubre los datos, con 0.5 de margen en cada eje
    x1 = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, resolution)
    x2 = np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, resolution)
    xx1, xx2 = np.meshgrid(x1, x2)
    grilla = np.c_[xx1.ravel(), xx2.ravel()]

    # 2) Cada zona se pinta con el color de la clase que predice el modelo
    pred = model.predict(grilla).reshape(xx1.shape)
    ax.contourf(xx1, xx2, pred, levels=[-0.5, 0.5, 1.5], colors=COLORES_CLASE, alpha=0.15)

    # 3) Si es SVM: frontera f(x) = 0 (línea llena) y márgenes f(x) = -1 y +1 (punteadas)
    svm = model[-1] if isinstance(model, Pipeline) else model
    es_svm = hasattr(svm, "support_")
    if es_svm:
        f = model.decision_function(grilla).reshape(xx1.shape)
        for nivel, estilo, ancho in [(-1, "--", 1.0), (0, "-", 1.6), (1, "--", 1.0)]:
            # Esto lo agregamos al ver el caso C=0.1, gamma=10: ahí f(x) queda entre -0.95 y 0.95
            # en todo el gráfico, nunca llega a ±1, y pedirle esa curva a matplotlib da una advertencia.
            # Si la línea de margen no existe, directamente no la dibujamos.
            if f.min() < nivel < f.max():
                ax.contour(xx1, xx2, f, levels=[nivel], colors=TINTA,
                           linestyles=estilo, linewidths=ancho)

    # 4) Puntos de entrenamiento de cada clase
    for clase in (0, 1):
        ax.scatter(X[y == clase, 0], X[y == clase, 1], c=COLORES_CLASE[clase],
                   marker=MARCADORES_CLASE[clase], s=24, edgecolors="white", linewidths=0.5)

    # 5) Vectores soporte: un círculo vacío alrededor de cada uno.
    #    Usamos svm.support_ (las posiciones dentro de X) y no svm.support_vectors_,
    #    porque estos últimos quedan en la escala estandarizada del Pipeline y se
    #    dibujarían corridos respecto de los puntos originales.
    if es_svm:
        vs = X[svm.support_]
        ax.scatter(vs[:, 0], vs[:, 1], s=80, facecolors="none", edgecolors=TINTA, linewidths=0.8)

    # 6) Formato
    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    _formato_eje(ax)
    if title:
        ax.set_title(title, fontsize=8.5, color=TINTA)
    if figura_nueva:
        ax.legend(handles=boundary_legend(es_svm), loc="upper left",
                  bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    return ax


def compare_svm(X_train, y_train, X_test, y_test, kernel, C_values, gamma_values=None, **svc_params):
    """
    Entrena una SVM (Pipeline: StandardScaler + SVC) para cada combinación de C y gamma,
    grafica la frontera de cada una y resume los resultados en una tabla.

    Recibe:
        X_train, y_train: datos de entrenamiento (2 variables, clases 0 y 1).
        X_test, y_test: datos de prueba; solo se usan para medir accuracy.
        kernel: "linear", "poly" o "rbf".
        C_values: lista de valores de C (una columna de gráficos por valor).
        gamma_values: lista de valores de gamma (una fila de gráficos por valor).
                      Con kernel lineal va None, porque ese kernel no usa gamma.
        **svc_params: parámetros extra para SVC, por ejemplo degree=3 y coef0=1 en "poly".
    Devuelve:
        fig: figura de matplotlib con la grilla de fronteras.
        tabla: DataFrame con una fila por modelo: kernel, C, gamma, n_vs (cantidad de
               vectores soporte), acc_train y acc_test.
    """
    gammas = [None] if gamma_values is None else gamma_values
    alto = 2.6 * len(gammas) + 0.8  # 0.8 pulgadas extra para el título general y la leyenda
    fig, axes = plt.subplots(len(gammas), len(C_values), figsize=(2.9 * len(C_values), alto),
                             sharex=True, sharey=True, squeeze=False)
    filas = []
    for i, gamma in enumerate(gammas):
        for j, C in enumerate(C_values):
            # Con gamma=None queda el valor por defecto de sklearn (el kernel lineal lo ignora)
            svc = SVC(kernel=kernel, C=C, gamma="scale" if gamma is None else gamma, **svc_params)
            # Escalado + SVC en un Pipeline, igual que el ejemplo de la Nota 2 del examen.
            # Sin escalar, la variable con más rango pesaría más en las distancias del kernel.
            modelo = Pipeline([("escalado", StandardScaler()), ("clasificador", svc)])
            modelo.fit(X_train, y_train)

            n_vs = len(modelo.named_steps["clasificador"].support_)
            acc_train = modelo.score(X_train, y_train)  # score() de un clasificador = accuracy
            acc_test = modelo.score(X_test, y_test)
            filas.append({"kernel": kernel, "C": C,
                          "gamma": np.nan if gamma is None else gamma,  # NaN = no aplica
                          "n_vs": n_vs, "acc_train": round(acc_train, 3),
                          "acc_test": round(acc_test, 3)})

            titulo = f"C = {C}" + ("" if gamma is None else f",  γ = {gamma}")
            titulo += f"\nVS: {n_vs}   train: {acc_train:.2f}   test: {acc_test:.2f}"
            plot_decision_boundary(modelo, X_train, y_train, ax=axes[i, j], title=titulo)

    sentido = "C crece hacia la derecha" + ("" if gamma_values is None else ", γ crece hacia abajo")
    fig.suptitle(f"SVM con kernel {kernel} ({sentido})", fontsize=10, color=TINTA)
    fig.legend(handles=boundary_legend(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.45 / alto, 1, 1))  # deja lugar abajo para la leyenda
    return fig, pd.DataFrame(filas)


def boundary_legend(es_svm=True):
    """
    Arma los elementos de la leyenda de los gráficos de frontera
    (sirve para agregar la leyenda a figuras armadas a mano en el notebook).

    Recibe:
        es_svm: si es True agrega vectores soporte, frontera y márgenes.
    Devuelve:
        lista de objetos Line2D para pasarle a legend().
    """
    elementos = [Line2D([], [], ls="", marker=MARCADORES_CLASE[c], color=COLORES_CLASE[c],
                        label=f"clase {c}") for c in (0, 1)]
    if es_svm:
        elementos += [
            Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=TINTA,
                   label="vector soporte (VS)"),
            Line2D([], [], color=TINTA, lw=1.6, label="frontera  f(x) = 0"),
            Line2D([], [], color=TINTA, lw=1.0, ls="--", label="márgenes  f(x) = ±1"),
        ]
    return elementos


def compare_svr_epsilon(X, y, epsilons, **svr_params):
    """
    Entrena una SVR por cada valor de epsilon y grafica el "tubo" de cada una,
    para ver el rol de epsilon con datos de una sola variable.

    Recibe:
        X: array (n, 1) con la variable de entrada.
        y: array (n,) con el valor a predecir.
        epsilons: lista de valores de epsilon (medio ancho del tubo).
        **svr_params: otros parámetros de SVR (kernel, C, gamma...).
    Devuelve:
        fig: figura con un gráfico por epsilon.
        tabla: DataFrame con epsilon, n_vs (vectores soporte) y rmse (error sobre los mismos datos).
    """
    orden = np.argsort(X[:, 0])  # ordenar por x para poder dibujar la curva como línea
    X, y = X[orden], y[orden]
    fig, axes = plt.subplots(1, len(epsilons), figsize=(3.2 * len(epsilons), 3.4),
                             sharey=True, squeeze=False)
    filas = []
    for ax, eps in zip(axes[0], epsilons):
        # Acá no escalamos: hay una sola variable, así que no hay una que domine a otra,
        # y dejar y en sus unidades permite leer epsilon directamente en el gráfico.
        svr = SVR(epsilon=eps, **svr_params).fit(X, y)
        pred = svr.predict(X)
        n_vs = len(svr.support_)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        filas.append({"epsilon": eps, "n_vs": n_vs, "rmse": round(rmse, 3)})

        # tubo: la predicción ± epsilon. Los errores dentro del tubo no se penalizan.
        ax.fill_between(X[:, 0], pred - eps, pred + eps, color=COLORES_CLASE[0], alpha=0.18, lw=0)
        ax.plot(X[:, 0], pred, color=COLORES_CLASE[0], lw=1.8)
        ax.scatter(X[:, 0], y, s=16, color=TINTA_SUAVE, zorder=3)
        # vectores soporte: los puntos sobre el borde del tubo o fuera de él
        ax.scatter(X[svr.support_, 0], y[svr.support_], s=70, facecolors="none",
                   edgecolors=TINTA, linewidths=0.8, zorder=4)
        ax.set_title(f"ε = {eps}\nVS: {n_vs} de {len(y)}   RMSE: {rmse:.2f}", fontsize=8.5, color=TINTA)
        _formato_eje(ax)

    leyenda = [Line2D([], [], ls="", marker="o", ms=5, color=TINTA_SUAVE, label="datos"),
               Line2D([], [], color=COLORES_CLASE[0], lw=1.8, label="predicción SVR"),
               Patch(facecolor=COLORES_CLASE[0], alpha=0.18, label="tubo  ±ε"),
               Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=TINTA, label="vector soporte (VS)")]
    fig.suptitle("SVR: efecto de ε (ancho del tubo)", fontsize=10, color=TINTA)
    fig.legend(handles=leyenda, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig, pd.DataFrame(filas)
