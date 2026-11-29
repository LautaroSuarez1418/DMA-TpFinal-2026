# Examen Data Mining Avanzado 2026 · Pipeline de Machine Learning

Maestría en Ciencia de Datos con IA · Universidad Austral

Este repositorio reúne las **mini-prácticas** del examen. Cada ejercicio aporta dos cosas:

- un **notebook** en `notebooks/`, que muestra el trabajo, los resultados y su interpretación;
- sus **funciones reutilizables** en `src/`, que se pueden importar desde cualquier notebook.

Todas las funciones se importan desde un único lugar, `src/toolkit.py`, y se integran en el **Ejercicio 10**, que arma el pipeline completo.

---

## Contenido

1. [Estado de los ejercicios](#1-estado-de-los-ejercicios)
2. [Estructura del repositorio](#2-estructura-del-repositorio)
3. [Cómo usar el repo desde Google Colab](#3-cómo-usar-el-repo-desde-google-colab)
4. [Funciones disponibles y ejemplos](#4-funciones-disponibles-y-ejemplos)
5. [Cómo agregar un ejercicio (para integrantes)](#5-cómo-agregar-un-ejercicio-para-integrantes)
6. [Cómo editar un notebook que ya está en el repo](#6-cómo-editar-un-notebook-que-ya-está-en-el-repo)
7. [Reglas del grupo](#7-reglas-del-grupo)
8. [Entrega final](#8-entrega-final)
9. [Problemas frecuentes](#9-problemas-frecuentes)

---

## 1. Estado de los ejercicios

| Ej. | Tema | Responsable | Notebook | Funciones (`src/`) | Estado |
|---|---|---|---|---|---|
| 1 | Fundamentos de redes neuronales | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 2 | *(tema)* | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 3 | *(tema)* | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 4 | Statistical Learning Theory y validación | Lautaro Suarez | [Ejercicio_4_Validacion_y_leakage.ipynb](notebooks/Ejercicio_4_Validacion_y_leakage.ipynb) | `ej4_validacion.py`: `evaluate_model()` | ✅ |
| 5 | Reducción de dimensionalidad | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 6 | *(tema)* | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 7 | *(tema)* | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 8 | Algoritmos genéticos | Lautaro Suarez | [Ej8_minipractica_AG_seleccion_variables.ipynb](notebooks/Ej8_minipractica_AG_seleccion_variables.ipynb) | `ej8_geneticos.py`: `ga_feature_selection()`, `random_feature_selection()` | ✅ |
| 9 | *(tema)* | *(nombre)* | *(pendiente)* | *(pendiente)* | ⏳ |
| 10 | Pipeline integrador | *(nombre)* | *(pendiente)* | — | ⏳ |

Abrir directamente en Colab:

- Ejercicio 4: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LautaroSuarez1418/DMA-TpFinal-2026/blob/main/notebooks/Ejercicio_4_Validacion_y_leakage.ipynb)
- Ejercicio 8: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LautaroSuarez1418/DMA-TpFinal-2026/blob/main/notebooks/Ej8_minipractica_AG_seleccion_variables.ipynb)

> Cada responsable actualiza su fila cuando sube su ejercicio.

---

## 2. Estructura del repositorio

```
DMA-TpFinal-2026/
├── README.md               ← este archivo
├── requirements.txt        ← librerías necesarias (cada uno agrega las suyas)
├── src/
│   ├── __init__.py         ← hace que "src" sea un paquete de Python
│   ├── toolkit.py          ← SOLO importa las funciones de cada ejercicio
│   ├── ej4_validacion.py   ← funciones del Ejercicio 4
│   ├── ej8_geneticos.py    ← funciones del Ejercicio 8
│   └── ejN_tema.py         ← un archivo por ejercicio
└── notebooks/
    ├── Ejercicio_4_Validacion_y_leakage.ipynb
    ├── Ej8_minipractica_AG_seleccion_variables.ipynb
    └── ...                 ← un notebook por ejercicio
```

**Idea clave:** `toolkit.py` no tiene código propio, solo reúne las funciones de los ejercicios:

```python
from src.ej4_validacion import evaluate_model
from src.ej8_geneticos import ga_feature_selection, random_feature_selection
```

Así cada integrante trabaja solo en su archivo y nadie pisa el trabajo de otro.

---

## 3. Cómo usar el repo desde Google Colab

Pegar esta celda **al principio de cualquier notebook** que necesite las funciones del grupo:

```python
# Clonar el repo del grupo e importar las funciones
%cd /content
import os
from getpass import getpass

USUARIO = "LautaroSuarez1418"
REPO = "DMA-TpFinal-2026"

if not os.path.exists(REPO):
    token = getpass("Token de GitHub (si el repo es público, Enter): ").strip()
    if token:
        url = f"https://{USUARIO}:{token}@github.com/{USUARIO}/{REPO}.git"
    else:
        url = f"https://github.com/{USUARIO}/{REPO}.git"
    !git clone -q {url}
%cd {REPO}
!pip install -q -r requirements.txt

from src.toolkit import evaluate_model    # y las demás funciones que se necesiten
```

**Sobre el token** (solo si el repo es privado):

1. En GitHub: foto de perfil → **Settings → Developer settings → Personal access tokens**.
2. Crear un token:
   - **clásico**: tildar el permiso `repo`;
   - **fine-grained**: en *Repository access* elegir este repo y en *Permissions → Contents* poner **Read** (o *Read and write*).
3. Pegarlo cuando la celda lo pida. Con `getpass` **no queda escrito en el notebook**.

> ⚠️ Nunca escribir el token directamente en una celda: quedaría guardado en el notebook y se subiría al repo.

**Si el repo se actualizó** mientras tenían el notebook abierto:

```python
%cd /content/DMA-TpFinal-2026
!git pull
```

y después **Entorno de ejecución → Reiniciar sesión** para que Python lea las versiones nuevas de los archivos.

---

## 4. Funciones disponibles y ejemplos

### `evaluate_model(model, X, y, k=5, random_state=42, metrics=None, cv=None, decimales=3)`  ·  Ejercicio 4

Evalúa cualquier modelo de scikit-learn (o un `Pipeline`) con validación cruzada y devuelve una tabla con la **media y el desvío** de cada métrica entre los folds.

- **Clasificación:** k-fold estratificado; accuracy, F1 y AUC (en multiclase, promediados).
- **Regresión:** k-fold común; RMSE, MAE y R² (los errores se devuelven en positivo).
- `cv` permite otro esquema, por ejemplo `TimeSeriesSplit` para datos temporales.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.toolkit import evaluate_model

X, y = load_breast_cancer(return_X_y=True)
modelo = Pipeline([("escalado", StandardScaler()),
                   ("clasificador", LogisticRegression(max_iter=1000))])

evaluate_model(modelo, X, y)
#           media  desvio
# accuracy  0.974   0.017
# f1        0.979   0.013
# auc       0.995   0.005
```

> **Importante:** todo preprocesamiento que "aprenda" de los datos (escalado, imputación, selección de variables) tiene que ir **dentro del `Pipeline`**, para evitar *data leakage*. Ver el notebook del Ejercicio 4.

### `ga_feature_selection(model, X, y, n_pop=30, n_gen=20, ...)`  ·  Ejercicio 8

Elige un subconjunto de variables con un **algoritmo genético binario** (DEAP). Cada individuo es un vector de 0 y 1 (1 = la variable se usa) y su aptitud es la accuracy de `evaluate_model()`.

```python
from src.toolkit import ga_feature_selection

res = ga_feature_selection(modelo, X_train, y_train, n_pop=30, n_gen=20)
res["mascara"]          # vector de 0/1 con las variables elegidas
res["accuracy_cv"]      # accuracy de CV del mejor subconjunto
res["n_evaluaciones"]   # cuántos subconjuntos evaluó
res["historia"]         # DataFrame con la evolución por generación

X_train_sel = X_train[:, res["mascara"] == 1]
```

### `random_feature_selection(model, X, y, n_evaluaciones, ...)`  ·  Ejercicio 8

Búsqueda aleatoria de subconjuntos con un presupuesto fijo de evaluaciones. Sirve como **línea de base** para comparar con el AG.

```python
from src.toolkit import random_feature_selection

res_rand = random_feature_selection(modelo, X_train, y_train,
                                    n_evaluaciones=res["n_evaluaciones"])
```

> La accuracy de CV del mejor subconjunto es **optimista**, porque se eligió entre cientos de pruebas. Para una estimación honesta, evaluar en un conjunto de test que la búsqueda no haya usado.

*(Cada integrante agrega acá la documentación de sus funciones, con el mismo formato.)*

---

## 5. Cómo agregar un ejercicio (para integrantes)

1. **Aceptar la invitación** al repo (llega por mail).
2. **Escribir las funciones** en un archivo `src/ejN_tema.py` (por ejemplo `src/ej7_regresion.py`):
   - cada función recibe el modelo y los datos como **parámetros** (nada fijo adentro);
   - cada función empieza con un **comentario que explica qué recibe y qué devuelve** (Nota 1 del examen);
   - si usa `evaluate_model()`, importarla con `from src.ej4_validacion import evaluate_model`
     (no desde `toolkit`, para evitar una importación circular).
3. **Subir el archivo** a `src/`: en GitHub, entrar a la carpeta → **Add file → Upload files** → **Commit changes**.
4. **Agregar una línea en `src/toolkit.py`**: abrir el archivo → lápiz → por ejemplo
   `from src.ej7_regresion import mi_funcion` → **Commit changes**.
5. **Agregar las librerías nuevas** a `requirements.txt` (una por línea), si las hay.
6. **Subir el notebook** a `notebooks/`: desde Colab, **Archivo → Guardar una copia en GitHub** → repo `DMA-TpFinal-2026`, rama `main`, ruta `notebooks/EjN_....ipynb`.
7. **Actualizar la tabla** de la sección 1 de este README.
8. **Probar** en un Colab nuevo que la celda de la sección 3 termine sin errores.

---

## 6. Cómo editar un notebook que ya está en el repo

1. En Colab: **Archivo → Abrir notebook → pestaña GitHub** → buscar `LautaroSuarez1418/DMA-TpFinal-2026` (tildar *Incluir repositorios privados* si hace falta) → elegir el notebook.
   O usar el botón **Open in Colab** de la sección 1.
2. Editar y ejecutar.
3. Guardar con **Archivo → Guardar una copia en GitHub**, **misma ruta**, con un mensaje corto de qué se cambió.

> Ctrl+S guarda en Google Drive, **no** en GitHub. Hasta usar "Guardar una copia en GitHub", el resto del grupo no ve los cambios.

Los archivos `.py` de `src/` se editan desde la web de GitHub: abrir el archivo → lápiz → **Commit changes**.

---

## 7. Reglas del grupo

- **Cada uno edita solo sus archivos** (`src/ejN_….py` y su notebook). Los únicos compartidos son `toolkit.py`, `requirements.txt` y este README: antes de editarlos, **refrescar la página** para no pisar cambios de otro.
- **Nombres de funciones**: los que pide cada consigna (`evaluate_model`, `explain_model`, etc.).
- **Las funciones devuelven resultados** (tablas, figuras, diccionarios); no hacen `print` ni gráficos sueltos. El notebook decide qué mostrar.
- **Sin leakage**: todo lo que aprende de los datos va dentro de un `Pipeline`.
- **Semillas fijas** (`random_state=42`) para que los resultados se puedan reproducir.
- **Comentarios propios** en el código y fuentes citadas en cada notebook (lo pide la consigna).
- **Nunca subir tokens ni contraseñas** al repo.

---

## 8. Entrega final

**Antes de entregar, verificar:**

- [ ] Todas las filas de la sección 1 en ✅, con su responsable.
- [ ] `src/toolkit.py` importa las funciones de todos los ejercicios.
- [ ] `requirements.txt` tiene todas las librerías usadas.
- [ ] En un Colab nuevo, la celda de la sección 3 corre sin errores.
- [ ] Cada notebook corre de principio a fin (**Entorno de ejecución → Ejecutar todas**) y quedó guardado **con sus salidas**, para que se vean los resultados sin ejecutar nada.
- [ ] El notebook del Ejercicio 10 importa todo desde `src.toolkit` (sin copiar funciones).

**Formato de entrega** (según la consigna): el PDF con las respuestas, más

- el **link a este repositorio** (si es privado, agregar al profesor como colaborador o hacerlo público), o
- un **.zip** del código: en GitHub, **Code → Download ZIP**.

**Para usar el pipeline completo** (por ejemplo, en el Ejercicio 10 o en un proyecto propio):

1. Correr la celda de la sección 3.
2. Importar lo necesario: `from src.toolkit import evaluate_model, ga_feature_selection, ...`
3. Usar las funciones con cualquier dataset y modelo: ninguna depende de un dataset fijo.

---

## 9. Problemas frecuentes

| Error | Causa | Solución |
|---|---|---|
| `fatal: could not read Username for 'https://github.com'` | El clon no tiene acceso: usuario o nombre del repo mal escritos, o token sin permisos | Copiar usuario y repo **exactos** de la URL (distinguen mayúsculas). Revisar los permisos del token (sección 3) o hacer el repo público |
| `No such file or directory: 'requirements.txt'` o `No module named 'src'` | El clon falló o no se está parado dentro de la carpeta del repo | Revisar el error del `git clone`; verificar que `%cd DMA-TpFinal-2026` funcione |
| `No module named 'deap'` (u otra librería) | Falta en `requirements.txt` | Agregarla al archivo y volver a correr `!pip install -q -r requirements.txt` |
| La ruta queda `/content/DMA-TpFinal-2026/DMA-TpFinal-2026` | Se clonó de nuevo estando dentro del repo | Empezar la celda con `%cd /content` (ya incluido en la sección 3) |
| `ImportError` circular al importar `toolkit` | Un archivo de `src/` importa desde `toolkit` | Importar directo del archivo del ejercicio: `from src.ej4_validacion import evaluate_model` |
| Los cambios del repo no aparecen en Colab | Colab tiene una copia vieja | `!git pull` dentro de la carpeta y reiniciar la sesión |
| En PyGAD, error de argumentos en la función de aptitud | Cambió la firma entre versiones | En versiones recientes es `fitness_func(ga_instance, solucion, idx)` |

---

## Fuentes generales

- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Fortin, F.-A. et al. (2012). DEAP: Evolutionary algorithms made easy. *Journal of Machine Learning Research*, 13, 2171–2175.
- Documentación de scikit-learn: *Pipelines and composite estimators* y *Cross-validation* (scikit-learn.org).


