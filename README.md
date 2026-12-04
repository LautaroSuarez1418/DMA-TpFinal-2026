# Pipeline de Machine Learning - Examen Data Mining Avanzado 2026

(Propósito del proyecto: completar por el grupo.)

## Estructura

```
proyecto/
  data/             datos originales (sin modificar) y datos procesados
  src/toolkit.py    funciones de las mini-prácticas (las importa el Ejercicio 10)
  notebooks/        un notebook por mini-práctica
  reports/          figuras y tablas generadas por los notebooks
  README.md
  requirements.txt
```

## Cómo ejecutar

1. Instalar las librerías: `pip install -r requirements.txt`
2. Abrir el notebook del ejercicio en `notebooks/` y ejecutar todas las celdas.
   Cada notebook guarda sus figuras en `reports/figuras/` y sus tablas en `reports/tablas/`.
3. El notebook del Ejercicio 2 usa Keras y se ejecuta en Google Colab (las instrucciones
   están en su primera celda: subir el notebook y `src/toolkit.py`).

`data/flights.csv` es una copia sin modificar de `seaborn.load_dataset("flights")`, por si no hay conexión.

## Estado de los módulos

| Ejercicio | Notebook | Funciones en `src/toolkit.py` |
|---|---|---|
| 2 - LSTM | `notebooks/ej2_lstm_flights.ipynb` (Colab) | `make_sequences`, `build_lstm`, `lstm_param_count`, `forecast_errors`, `plot_forecast` |
| 3 - SVM | `notebooks/ej3_svm_moons.ipynb` | `plot_decision_boundary`, `compare_svm`, `boundary_legend`, `compare_svr_epsilon` |
