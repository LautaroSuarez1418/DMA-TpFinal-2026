"""
Ejercicio 9 - Análisis de supervivencia

Funciones reutilizables para estimar curvas de Kaplan-Meier por grupo,
comparar grupos con el test log-rank y ajustar e interpretar un modelo de Cox.
Se importan desde el toolkit:  from src.toolkit import km_por_grupo, ajustar_cox, ...
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, pairwise_logrank_test
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split

URL_TELCO = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/" #dataset
             "master/data/Telco-Customer-Churn.csv")


def cargar_telco(url=URL_TELCO):
    """Carga y limpia el dataset Telco Customer Churn de IBM.

    Recibe:
        url: ruta o URL del CSV (por defecto, es la url de la copia pública de IBM en GitHub)

    Devuelve:
        DataFrame con las columnas originales más:
          - duracion: antigüedad en meses (tenure)
          - evento: 1 si el cliente se dio de baja (Churn = Yes), 0 si sigue activo (censurado)
        Se descartan los 11 clientes con antigüedad 0 (recién dados de alta, sin un mes de observación) y se pasa TotalCharges a número.
    """
    df = pd.read_csv(url)
    # TotalCharges viene como texto y tiene 11 vacios: justo los clientes con tenure = 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df[df["tenure"] > 0].copy()
    df["duracion"] = df["tenure"] # crea la columna duracion
    df["evento"] = (df["Churn"] == "Yes").astype(int) # crea la columna evento
    return df.reset_index(drop=True)


def km_por_grupo(df, duracion, evento, grupo, orden=None, tiempos=(12, 24, 48, 72), ax=None, titulo=None):
    """Estima y grafica una curva de Kaplan-Meier por cada valor de una variable categórica

    Recibe:
        df: dataframe con los datos
        duracion: nombre de la columna con el tiempo observado (Y)
        evento: nombre de la columna con el indicador de evento (1 = evento, 0 = censurado)
        grupo: nombre de la columna que define los grupos (por ejemplo, 'Contract')
        orden: lista opcional con el orden en que se grafican los grupos
        tiempos: tiempos en los que se informa la supervivencia estimada S(t)
        ax: eje de matplotlib donde graficar (si es None, se crea uno)
        titulo: título del gráfico

    Devuelve:
        tabla: dataframe con, por grupo, cantidad de clientes, eventos, % censurados, mediana de supervivencia y S(t) en cada tiempo pedido
        fitters: diccionario {grupo: KaplanMeierFitter ajustado}
                Aclaracion: Un fitter es el objeto de lifelines que ya calculó la curva de ese grupo. Es útil porque la tabla solo
                 muestra algunos tiempos: con el fitter se puede consultar S(t) en cualquier "t" sin volver a calcularla.
        ax: eje con el gráfico (curvas con intervalo de confianza del 95% y marcas de censura)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))
    grupos = orden if orden is not None else sorted(df[grupo].unique())
    filas, fitters = [], {}
    for g in grupos:
        d = df[df[grupo] == g]
        kmf = KaplanMeierFitter(label=f"{g} (n = {len(d)})")
        kmf.fit(d[duracion], d[evento])
        # show_censors marca con una cruz a los clientes censurados (los que siguen activos)
        kmf.plot_survival_function(ax=ax, ci_show=True, show_censors=True,
                                   censor_styles={"ms": 3, "marker": "|"})
        fitters[g] = kmf
        fila = {"grupo": g, "clientes": len(d), "bajas": int(d[evento].sum()),
                "% censurados": round(100 * (1 - d[evento].mean()), 1),
                "mediana (meses)": kmf.median_survival_time_}
        for t in tiempos:
            fila[f"S({t})"] = round(float(kmf.predict(t)), 3)
        filas.append(fila)
    ax.set_xlabel("Antigüedad (meses)")
    ax.set_ylabel("Proporción de clientes que siguen activos, S(t)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    if titulo:
        ax.set_title(titulo, loc="left", fontweight="bold")
    tabla = pd.DataFrame(filas).set_index("grupo")
    return tabla, fitters, ax


def logrank_por_grupo(df, duracion, evento, grupo):
    """Compara las curvas de supervivencia de los grupos con el test log-rank

    Recibe:
        df, duracion, evento, grupo: igual que antes

    Devuelve:
        global_: resultado del test con todos los grupos a la vez (H0: todos los grupos tienen la misma supervivencia)
        pares: DataFrame con el test para cada par de grupos
    """
    global_ = multivariate_logrank_test(df[duracion], df[grupo], df[evento])
    pares = pairwise_logrank_test(df[duracion], df[grupo], df[evento]).summary
    return global_, pares


def ajustar_cox(df, duracion, evento, covariables, penalizer=0.0):
    """Ajusta un modelo de Cox de riesgos proporcionales con lifelines

    Recibe:
        df: dataframe con los datos
        duracion, evento: nombres de las columnas de tiempo e indicador de evento
        covariables: lista de columnas numéricas (las categóricas ya pasadas a dummies, dejando afuera la categoría de referencia)
        penalizer: regularizacion L2 opcional (0 = sin penalización)
                Agrega una multa por coeficientes grandes y achica los β hacia 0. Con 0 es el Cox común; un valor
                chico (por ejemplo 0.01) ayuda cuando hay variables muy correlacionadas o grupos casi sin eventos y el modelo no converge

    Devuelve:
        cph: CoxPHFitter ajustado.
                    Los empates (varios clientes que se van en el mismo mes) se resuelven con el método de Efron, que es el que usa lifelines
                    por defecto y el más preciso cuando hay muchos tiempos repetidos, como en este dataset.
                    En Telco muchos clientes se van en el mismo mes (empates) y no se sabe quién se fue primero. Cox necesita ese orden, así que
                    lo aproxima:
                            - Breslow: hace como si nadie se hubiera ido todavía en cada baja del mismo mes. Con muchos empates, subestima
                                       los efectos (HR más cerca de 1)
                            - Efron : en cada baja va descontando, de a poco, a los que ya se fueron ese mes.
                                      Es más preciso, por eso lo usamos
    """
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df[covariables + [duracion, evento]], duration_col=duracion, event_col=evento)
    return cph


def tabla_hr(cph, lecturas=None, decimales=2):
    """Toma el modelo de Cox ya ajustado y arma una tabla en castellano, lista para leer, con una frase que interpreta cada HR

    Recibe:
        cph: CoxPHFitter ajustado
        lecturas: diccionario opcional {covariable: frase que describe la comparacion},
                  por ejemplo {'contrato_mensual': 'los clientes con contrato mensual frente a los de contrato anual'}
        decimales: decimales del redondeo

    Devuelve:
        dataframe con coeficiente, HR = e^coef, intervalo de confianza del 95%, p-valor y una frase de interpretación generada a partir del HR
    """
    s = cph.summary
    t = pd.DataFrame({
        "coef (β)": s["coef"].round(3),
        "HR = e^β": s["exp(coef)"].round(decimales),
        "IC 95 % inf": s["exp(coef) lower 95%"].round(decimales),
        "IC 95 % sup": s["exp(coef) upper 95%"].round(decimales),
        "p-valor": s["p"].apply(lambda p: "< 0,001" if p < 0.001 else f"{p:.3f}"),
    })
    frases = []
    for var, fila in s.iterrows():
        hr, p = fila["exp(coef)"], fila["p"]
        quien = (lecturas or {}).get(var, var)
        if p >= 0.05:
            frases.append(f"{quien}: no significativo (p ≥ 0,05)")
        elif hr >= 1:
            frases.append(f"{quien}: riesgo mensual de baja {hr:.1f} veces mayor")
        else:
            frases.append(f"{quien}: riesgo mensual de baja {100*(1-hr):.0f} % menor")
    t["Lectura"] = frases
    return t


def cindex_train_test(df, duracion, evento, covariables, test_size=0.25, random_state=42,
                      penalizer=0.0):
    """Mide el C-index del modelo de Cox en entrenamiento y en un test que el modelo no vio

    Recibe:
        df, duracion, evento, covariables, penalizer: idem que en ajustar_cox
        test_size: proporción de clientes que se reserva para test
        random_state: semilla de la particion (estratificada por evento)

    Devuelve:
        Diccionario con el C-index de entrenamiento y de test (0,5 = azar; 1 = ordena perfecto quien se va primero)
    """
    tr, te = train_test_split(df, test_size=test_size, random_state=random_state,
                              stratify=df[evento])
    cph = ajustar_cox(tr, duracion, evento, covariables, penalizer)
    # el C-index compara tiempos con riesgos: a más riesgo, menos tiempo, por eso el signo menos
    c_te = concordance_index(te[duracion], -cph.predict_partial_hazard(te[covariables]), te[evento])
    return {"C-index train": round(float(cph.concordance_index_), 3), "C-index test": round(float(c_te), 3)}


def hr_por_periodo(df, duracion, evento, covariables, cortes=(0, 12, 36, 72), mostrar=None):
    """Estima los hazard ratios por separado en cada tramo de tiempo, para ver si son constantes
            Sirve para revisar el supuesto de riesgos proporcionales: el HR entre dos grupos tiene que ser el mismo en todo momento.
            Si cambia mucho entre tramos, el HR único del modelo es solo un promedio y no describe bien cada etapa.
                Ejemplo en Telco: el HR del contrato mensual frente al anual es "31" en el primer año, "8" entre el año 1 y el 3, y "3" después.
                El modelo completo resume todo en 7.
            Si el supuesto no se cumple, se puede informar el HR por tramos (es lo que hace esta función), estratificar por esa variable
            (strata=["columnas a estratificar"] en lifelines, aunque se pierde su HR), agregar una interacción con el tiempo, o usar un modelo
            que no lo suponga (AFT o RSF)


    Recibe:
        df, duracion, evento, covariables: idem que en ajustar_cox
        cortes: limites de los tramos en meses (por ej 0-12, 12-36 y 36-72)
        mostrar: lista opcional de covariables a informar (por defecto son todas)

    Devuelve:
        DataFrame con una fila por tramo: eventos del tramo y HR de cada covariable
            En cada tramo solo entran los clientes que siguen activos al inicio del tramo (truncamiento por izquierda) y se censura al final del tramo
    """
    import warnings
    filas = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        d = df[df[duracion] > a].copy()
        d["_entrada"] = a
        d[evento] = np.where(d[duracion] > b, 0, d[evento])   # quien sigue después de b, se censura en b
        d[duracion] = np.minimum(d[duracion], b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph = CoxPHFitter().fit(d[covariables + [duracion, evento, "_entrada"]],
                                    duration_col=duracion, event_col=evento, entry_col="_entrada")
        fila = {"tramo (meses)": f"{a}-{b}", "bajas en el tramo": int(d[evento].sum())}
        for v in (mostrar or covariables):
            fila[f"HR {v}"] = round(float(cph.hazard_ratios_[v]), 2)
        filas.append(fila)
    return pd.DataFrame(filas).set_index("tramo (meses)")
