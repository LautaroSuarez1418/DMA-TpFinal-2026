"""Ejercicio 8: selección de variables con un algoritmo genético (DEAP)."""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools

from src.ej4_validacion import evaluate_model   # función del Ejercicio 4


class Aptitud:
    """
    Función de aptitud para selección de variables, con caché y contador.

    Recibe (al crearla):
        model: modelo o Pipeline de scikit-learn.
        X, y: datos de entrenamiento.
        k: cantidad de folds para evaluate_model().

    Al llamarla con un individuo (lista de 0 y 1) devuelve una tupla (accuracy,),
    que es el formato que espera DEAP. El atributo n_evaluaciones cuenta cuántos
    subconjuntos distintos se evaluaron.
    """
    def __init__(self, model, X, y, k=5):
        self.model, self.X, self.y, self.k = model, X, y, k
        self.cache = {}
        self.n_evaluaciones = 0

    def __call__(self, individuo):
        clave = tuple(int(b) for b in individuo)
        if clave not in self.cache:
            columnas = [i for i, b in enumerate(clave) if b == 1]
            if len(columnas) == 0:
                self.cache[clave] = 0.0          # sin variables no hay modelo
            else:
                tabla = evaluate_model(self.model, self.X[:, columnas], self.y, k=self.k)
                self.cache[clave] = float(tabla.loc["accuracy", "media"])
            self.n_evaluaciones += 1
        return (self.cache[clave],)


# Tipos de DEAP: aptitud a maximizar e individuo = lista de bits
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


def ga_feature_selection(model, X, y, n_pop=30, n_gen=20, pc=0.7, pm_gen=None,
                         tam_torneo=3, k=5, semilla=42, verbose=True):
    """
    Selección de variables con un algoritmo genético binario (DEAP).

    Recibe:
        model: modelo o Pipeline de scikit-learn.
        X, y: datos sobre los que se busca (solo train).
        n_pop, n_gen: tamaño de la población y cantidad de generaciones.
        pc: probabilidad de cruce (uniforme).
        pm_gen: probabilidad de invertir cada bit (por defecto 1 / cantidad de variables).
        tam_torneo: tamaño del torneo de selección.
        k: folds de evaluate_model() para la aptitud.
        semilla: semilla para que la corrida sea reproducible.

    Devuelve:
        dict con la máscara del mejor individuo, su accuracy de CV, la cantidad de
        evaluaciones hechas y un DataFrame con la evolución por generación.
    """
    random.seed(semilla)
    np.random.seed(semilla)
    n_var = X.shape[1]
    pm_gen = pm_gen if pm_gen is not None else 1.0 / n_var
    aptitud = Aptitud(model, X, y, k=k)

    tb = base.Toolbox()
    tb.register("bit", random.randint, 0, 1)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.bit, n=n_var)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", aptitud)
    tb.register("mate", tools.cxUniform, indpb=0.5)
    tb.register("mutate", tools.mutFlipBit, indpb=pm_gen)
    tb.register("select", tools.selTournament, tournsize=tam_torneo)

    # 1. Población inicial y evaluación
    pob = tb.population(n=n_pop)
    for ind in pob:
        ind.fitness.values = tb.evaluate(ind)
    mejor = tools.selBest(pob, 1)[0]
    historia = []

    def registrar(g):
        fits = [ind.fitness.values[0] for ind in pob]
        historia.append({"generacion": g, "evaluaciones": aptitud.n_evaluaciones,
                         "mejor": max(fits), "media": float(np.mean(fits)),
                         "n_variables_mejor": int(sum(tools.selBest(pob, 1)[0]))})

    registrar(0)

    # 2. Ciclo evolutivo
    for g in range(1, n_gen + 1):
        # Selección de padres (torneo) y copia, para no modificar a los padres
        hijos = [tb.clone(ind) for ind in tb.select(pob, len(pob))]

        # Cruce uniforme de a pares
        for h1, h2 in zip(hijos[::2], hijos[1::2]):
            if random.random() < pc:
                tb.mate(h1, h2)
                del h1.fitness.values, h2.fitness.values

        # Mutación: cada bit se invierte con probabilidad pm_gen
        for h in hijos:
            antes = list(h)
            tb.mutate(h)
            if list(h) != antes and h.fitness.valid:
                del h.fitness.values

        # Evaluación de los hijos que cambiaron
        for h in hijos:
            if not h.fitness.valid:
                h.fitness.values = tb.evaluate(h)

        # Elitismo: si el mejor anterior es mejor que el mejor hijo, reemplaza al peor hijo
        mejor_hijo = tools.selBest(hijos, 1)[0]
        if mejor.fitness.values[0] > mejor_hijo.fitness.values[0]:
            peor = tools.selWorst(hijos, 1)[0]
            hijos[hijos.index(peor)] = tb.clone(mejor)

        pob = hijos
        mejor = tb.clone(tools.selBest(pob, 1)[0])
        registrar(g)
        if verbose and g % 5 == 0:
            print(f"Generación {g:2d}: mejor accuracy = {mejor.fitness.values[0]:.4f} "
                  f"con {sum(mejor)} variables ({aptitud.n_evaluaciones} evaluaciones)")

    return {"mascara": np.array(mejor, dtype=int),
            "accuracy_cv": mejor.fitness.values[0],
            "n_evaluaciones": aptitud.n_evaluaciones,
            "historia": pd.DataFrame(historia)}


def random_feature_selection(model, X, y, n_evaluaciones, p=0.5, k=5, semilla=42):
    """
    Selección de variables por búsqueda aleatoria con un presupuesto fijo.

    Recibe:
        model: modelo o Pipeline de scikit-learn.
        X, y: datos sobre los que se busca (solo train).
        n_evaluaciones: cantidad de subconjuntos distintos a evaluar.
        p: probabilidad de incluir cada variable en un subconjunto.
        k: folds de evaluate_model() para la aptitud.
        semilla: semilla para que la búsqueda sea reproducible.

    Devuelve:
        dict con la máscara del mejor subconjunto, su accuracy de CV, la cantidad de
        evaluaciones y la evolución del mejor valor encontrado.
    """
    rng = np.random.default_rng(semilla)
    aptitud = Aptitud(model, X, y, k=k)
    mejor_mask, mejor_acc, curva = None, -1.0, []
    while aptitud.n_evaluaciones < n_evaluaciones:
        mask = (rng.random(X.shape[1]) < p).astype(int)
        acc = aptitud(mask)[0]
        if acc > mejor_acc:
            mejor_mask, mejor_acc = mask, acc
        curva.append({"evaluaciones": aptitud.n_evaluaciones, "mejor": mejor_acc})
    return {"mascara": mejor_mask, "accuracy_cv": mejor_acc,
            "n_evaluaciones": aptitud.n_evaluaciones,
            "historia": pd.DataFrame(curva).drop_duplicates("evaluaciones", keep="last")}