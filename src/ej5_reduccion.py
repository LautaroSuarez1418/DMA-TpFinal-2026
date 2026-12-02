"""Ejercicio 5: reducción de dimensionalidad (Santiago)."""
# Se importan las librerías a utilizar: numpy para cuentas,
# matplotlib para graficar y scikit-learn para los métodos.
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE


def explore_2d(X, labels=None, random_state=42):
    """
    Proyecta los datos a 2 dimensiones con PCA, KernelPCA (rbf) y t-SNE,
    y los grafica uno al lado del otro.

    Recibe:
        X : array (n_muestras, n_variables) con los datos numéricos.
        labels : array (n_muestras,) opcional, etiquetas para colorear los puntos.
        random_state : int, semilla para que los resultados sean reproducibles.

    Devuelve:
        dict con:
            "pca"          -> proyección 2D de PCA (n_muestras, 2)
            "kpca"         -> proyección 2D de KernelPCA (n_muestras, 2)
            "tsne"         -> proyección 2D de t-SNE (n_muestras, 2)
            "pca_varianza" -> % de varianza explicada por las 2 componentes de PCA
            "figura"       -> figura de matplotlib con los 3 gráficos
    """
    # Aquí se estandarizan las variables (media 0 y desvío 1), así las variables
    # con unidades más grandes no distorsionan los métodos (PCA, Kernel PCA y t-SNE).
    X_std = StandardScaler().fit_transform(X)

    # PCA y % de varianza explicada por las 2 componentes
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_std)
    pca_varianza = pca.explained_variance_ratio_.sum() * 100

    # KernelPCA con kernel rbf
    kpca = KernelPCA(n_components=2, kernel="rbf", random_state=random_state)
    X_kpca = kpca.fit_transform(X_std)

    # t-SNE
    tsne = TSNE(n_components=2, random_state=random_state)
    X_tsne = tsne.fit_transform(X_std)

    # Si hay etiquetas de texto, pasarlas a números para poder colorear
    colores = None
    if labels is not None:
        labels = np.asarray(labels)
        if np.issubdtype(labels.dtype, np.number):
            colores = labels
        else:
            _, colores = np.unique(labels, return_inverse=True)

    # Datos y títulos de cada gráfico
    proyecciones = [X_pca, X_kpca, X_tsne]
    titulos = [
        f"PCA ({pca_varianza:.1f}% varianza explicada)",
        "KernelPCA (rbf)",
        "t-SNE",
    ]

    # Los 3 gráficos en una sola fila
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, Z, titulo in zip(axes, proyecciones, titulos):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=colores, cmap="tab10", s=15, alpha=0.8)
        ax.set_title(titulo)
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        # Barra de colores solo si hay etiquetas
        if colores is not None:
            fig.colorbar(sc, ax=ax)

    plt.tight_layout()

    # Devolver las proyecciones, la varianza de PCA y la figura
    return {
        "pca": X_pca,
        "kpca": X_kpca,
        "tsne": X_tsne,
        "pca_varianza": pca_varianza,
        "figura": fig,
    }
