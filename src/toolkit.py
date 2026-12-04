"""
Toolkit del pipeline: reúne las funciones reutilizables de todos los ejercicios.
Cada responsable agrega acá la línea de import de su ejercicio.
Uso: from src.toolkit import evaluate_model, ga_feature_selection
"""

# Ejercicio 1

# Ejercicio 2

# Ejercicio 3

# Ejercicio 4: validación de modelos
from src.ej4_validacion import evaluate_model

# Ejercicio 5: reducción de dimensionalidad
from src.ej5_reduccion import explore_2d

# Ejercicio 6

# Ejercicio 7

# Ejercicio 8: algoritmos genéticos
from src.ej8_geneticos import ga_feature_selection, random_feature_selection

# Ejercicio 9: análisis de supervivencia
from src.ej9_supervivencia import (cargar_telco, km_por_grupo, logrank_por_grupo,
                                   ajustar_cox, tabla_hr, cindex_train_test, hr_por_periodo)

