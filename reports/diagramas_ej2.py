"""
Diagramas del Ejercicio 2 (van al PDF): capas de la CNN de la Teoría 10 y celda LSTM.
Se generan con matplotlib para poder retocarlos. Ejecutar desde cualquier carpeta:
    python proyecto/reports/diagramas_ej2.py
Guarda los PNG en proyecto/reports/figuras/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

CARPETA = Path(__file__).resolve().parent / "figuras"
CARPETA.mkdir(parents=True, exist_ok=True)
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#8a8a8a"
TINTA, TINTA_SUAVE = "#191919", "#666666"


# -----------------------------------------------------------------------------
# 1) CNN de la Teoría 10: cada bloque es la salida de una capa
#    alto del bloque ~ tamaño de la imagen (alto x ancho), ancho ~ cantidad de canales
# -----------------------------------------------------------------------------
def bloque(ax, x, alto, ancho, color, prof=0.22):
    """Dibuja un prisma (cara frontal + techo + costado) y devuelve el x donde termina."""
    y0, y1 = -alto / 2, alto / 2
    ax.add_patch(Rectangle((x, y0), ancho, alto, facecolor=color, edgecolor=TINTA, lw=0.8, alpha=0.35))
    ax.add_patch(Polygon([(x, y1), (x + prof, y1 + prof), (x + ancho + prof, y1 + prof), (x + ancho, y1)],
                         facecolor=color, edgecolor=TINTA, lw=0.8, alpha=0.55))
    ax.add_patch(Polygon([(x + ancho, y0), (x + ancho + prof, y0 + prof), (x + ancho + prof, y1 + prof), (x + ancho, y1)],
                         facecolor=color, edgecolor=TINTA, lw=0.8, alpha=0.75))
    return x + ancho + prof


capas = [
    # (texto arriba, forma, parámetros, lado espacial, canales, tipo)
    ("Entrada\nimagen RGB", "150×150×3", "—", 150, 3, "entrada"),
    ("Conv 3×3\n32 filtros, ReLU", "150×150×32", "896", 150, 32, "conv"),
    ("MaxPool\n2×2", "75×75×32", "0", 75, 32, "pool"),
    ("Conv 3×3\n64 filtros, ReLU", "75×75×64", "18.496", 75, 64, "conv"),
    ("MaxPool\n2×2", "37×37×64", "0", 37, 64, "pool"),
    ("Conv 3×3\n128 filtros, ReLU", "37×37×128", "73.856", 37, 128, "conv"),
    ("MaxPool\n2×2", "18×18×128", "0", 18, 128, "pool"),
]
colores = {"entrada": GRIS, "conv": AZUL, "pool": NARANJA}

fig, ax = plt.subplots(figsize=(12, 4.4))
x, y_base = 0.0, -2.05
for texto, forma, params, lado, canales, tipo in capas:
    alto = 0.45 + 2.6 * lado / 150
    ancho = 0.18 + 0.11 * np.log2(canales)
    x_fin = bloque(ax, x, alto, ancho, colores[tipo])
    centro = x + ancho / 2
    ax.text(centro, alto / 2 + 0.42, texto, ha="center", va="bottom", fontsize=8, color=TINTA)
    ax.text(centro, y_base, forma, ha="center", va="top", fontsize=8, color=TINTA, fontweight="bold")
    ax.text(centro, y_base - 0.32, f"{params} parám." if params != "—" else "", ha="center", va="top",
            fontsize=7.5, color=TINTA_SUAVE)
    ax.add_patch(FancyArrowPatch((x_fin + 0.1, 0), (x_fin + 0.95, 0), arrowstyle="-|>", mutation_scale=10,
                                 color=TINTA_SUAVE, lw=1))
    x = x_fin + 1.1
fin_conv = x - 1.1  # donde termina la parte convolucional

# Flatten, Dense(128) y Dense(1): barras finas (vectores)
for texto, forma, params, alto in [("Flatten", "41.472", "0", 3.0), ("Dense 128\nReLU", "128", "5.308.544", 1.5),
                                    ("Dense 1\nsigmoide", "1", "129", 0.3)]:
    ax.add_patch(Rectangle((x, -alto / 2), 0.16, alto, facecolor=GRIS, edgecolor=TINTA, lw=0.8, alpha=0.5))
    ax.text(x + 0.08, alto / 2 + 0.42, texto, ha="center", va="bottom", fontsize=8, color=TINTA)
    ax.text(x + 0.08, y_base, forma, ha="center", va="top", fontsize=8, color=TINTA, fontweight="bold")
    ax.text(x + 0.08, y_base - 0.32, f"{params} parám.", ha="center", va="top", fontsize=7.5, color=TINTA_SUAVE)
    ax.add_patch(FancyArrowPatch((x + 0.25, 0), (x + 1.45, 0), arrowstyle="-|>", mutation_scale=10,
                                 color=TINTA_SUAVE, lw=1))
    x += 1.85
ax.text(x - 0.3, 0, "P(perro)", ha="left", va="center", fontsize=9, color=TINTA)

# Llaves: extracción de características vs clasificación
ax.annotate("", xy=(0, 2.85), xytext=(fin_conv, 2.85), arrowprops=dict(arrowstyle="-", color=AZUL, lw=1.2))
ax.text(fin_conv / 2, 2.95, "extracción de características (convolución + pooling)", ha="center", va="bottom",
        fontsize=8.5, color=AZUL)
ax.annotate("", xy=(fin_conv + 0.6, 2.85), xytext=(x - 0.2, 2.85),
            arrowprops=dict(arrowstyle="-", color=TINTA_SUAVE, lw=1.2))
ax.text((fin_conv + 0.6 + x - 0.2) / 2, 2.95, "clasificación (capas densas)", ha="center", va="bottom",
        fontsize=8.5, color=TINTA_SUAVE)

ax.text(0, -3.0, "Total: 5.401.921 parámetros; el 98,3 % está en la capa Dense(128). "
                 "Las convoluciones comparten pesos: sus parámetros no dependen del tamaño de la imagen.",
        fontsize=8, color=TINTA_SUAVE, ha="left")
ax.set_xlim(-0.3, x + 0.6)
ax.set_ylim(-3.2, 3.5)
ax.axis("off")
ax.set_title("CNN del notebook Teoría 10 (gatos vs perros): salida y parámetros de cada capa",
             fontsize=10.5, color=TINTA, loc="left")
fig.savefig(CARPETA / "ej2_diagrama_cnn.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# -----------------------------------------------------------------------------
# 2) Celda LSTM (un paso de tiempo). Línea de arriba: memoria c; abajo: h_{t-1} y x_t.
# -----------------------------------------------------------------------------
def flecha(ax, puntos, color=TINTA, lw=1.3):
    """Dibuja una polilínea con punta de flecha en el último tramo."""
    for (xa, ya), (xb, yb) in zip(puntos[:-2], puntos[1:-1]):
        ax.plot([xa, xb], [ya, yb], color=color, lw=lw, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(puntos[-2], puntos[-1], arrowstyle="-|>", mutation_scale=11, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def operador(ax, x, y, signo):
    """Círculo con × o + (operación elemento a elemento)."""
    ax.add_patch(Circle((x, y), 0.22, facecolor="white", edgecolor=TINTA, lw=1.2, zorder=5))
    ax.text(x, y - 0.01, signo, ha="center", va="center", fontsize=12, color=TINTA, zorder=6)


def compuerta(ax, x, y, texto, color):
    """Caja de una compuerta (capa con sus propios pesos W, U, b)."""
    ax.add_patch(FancyBboxPatch((x - 0.38, y - 0.25), 0.76, 0.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor=TINTA, lw=1, alpha=0.9, zorder=4))
    ax.text(x, y, texto, ha="center", va="center", fontsize=10, color="white", zorder=5, fontweight="bold")


fig, ax = plt.subplots(figsize=(10, 5.6))
ax.add_patch(FancyBboxPatch((1.0, 0.25), 8.0, 4.6, boxstyle="round,pad=0.02,rounding_size=0.3",
                            facecolor="#f3f3f3", edgecolor="#c2c2c2", lw=1))
Y_C, Y_G, Y_BUS = 4.3, 1.9, 0.75
X_F, X_I, X_C, X_O, X_TANH = 2.7, 3.9, 5.1, 6.6, 7.7

# memoria de largo plazo (estado de la celda)
flecha(ax, [(0.2, Y_C), (X_F - 0.22, Y_C)])
ax.plot([X_F + 0.22, X_C - 0.22], [Y_C, Y_C], color=TINTA, lw=1.3)
flecha(ax, [(X_C + 0.22, Y_C), (9.8, Y_C)])
operador(ax, X_F, Y_C, "×")
operador(ax, X_C, Y_C, "+")
ax.text(0.2, Y_C + 0.18, r"$c_{t-1}$", fontsize=13, color=TINTA)
ax.text(9.45, Y_C + 0.18, r"$c_t$", fontsize=13, color=TINTA)

# entradas: h_{t-1} y x_t se juntan y alimentan las 4 compuertas
ax.plot([0.2, X_O], [Y_BUS, Y_BUS], color=TINTA, lw=1.3)
ax.text(0.2, Y_BUS + 0.15, r"$h_{t-1}$", fontsize=13, color=TINTA)
flecha(ax, [(1.7, -0.45), (1.7, Y_BUS - 0.02)])
ax.text(1.82, -0.42, r"$x_t$", fontsize=13, color=TINTA)
for xg in (X_F, X_I, X_C, X_O):
    flecha(ax, [(xg, Y_BUS), (xg, Y_G - 0.26)])

compuerta(ax, X_F, Y_G, "σ", AZUL)
compuerta(ax, X_I, Y_G, "σ", AZUL)
compuerta(ax, X_C, Y_G, "tanh", NARANJA)
compuerta(ax, X_O, Y_G, "σ", AZUL)
for xg, nombre in [(X_F, "olvido\n" + r"$f_t$"), (X_I, "entrada\n" + r"$i_t$"),
                   (X_C, "candidato\n" + r"$\tilde{c}_t$"), (X_O, "salida\n" + r"$o_t$")]:
    ax.text(xg + 0.45, Y_G - 0.7, nombre, fontsize=8.5, color=TINTA_SUAVE, ha="left", va="center")

# f_t multiplica la memoria vieja
flecha(ax, [(X_F, Y_G + 0.25), (X_F, Y_C - 0.22)])
# i_t × c~_t se suma a la memoria
Y_M = 3.2
operador(ax, X_C, Y_M, "×")
flecha(ax, [(X_I, Y_G + 0.25), (X_I, Y_M), (X_C - 0.22, Y_M)])
flecha(ax, [(X_C, Y_G + 0.25), (X_C, Y_M - 0.22)])
flecha(ax, [(X_C, Y_M + 0.22), (X_C, Y_C - 0.22)])

# salida: h_t = o_t × tanh(c_t)
ax.plot([X_TANH, X_TANH], [Y_C, Y_M + 0.25], color=TINTA, lw=1.3)
ax.add_patch(FancyBboxPatch((X_TANH - 0.36, Y_M - 0.2), 0.72, 0.4, boxstyle="round,pad=0.02,rounding_size=0.18",
                            facecolor="white", edgecolor=NARANJA, lw=1.4, zorder=4))
ax.text(X_TANH, Y_M, "tanh", ha="center", va="center", fontsize=9, color=NARANJA, zorder=5)
operador(ax, X_TANH, Y_G, "×")
flecha(ax, [(X_TANH, Y_M - 0.2), (X_TANH, Y_G + 0.22)])
flecha(ax, [(X_O + 0.38, Y_G), (X_TANH - 0.22, Y_G)])
flecha(ax, [(X_TANH, Y_G - 0.22), (X_TANH, Y_BUS), (9.8, Y_BUS)])
ax.text(9.2, Y_BUS + 0.15, r"$h_t$", fontsize=13, color=TINTA)

ax.text(1.15, 4.6, "memoria de largo plazo: se actualiza sumando", fontsize=8, color=TINTA_SUAVE)
ax.text(2.4, -0.2, r"cada compuerta tiene sus pesos $W$ (entrada), $U$ (estado anterior) y $b$ (sesgo)",
        fontsize=8, color=TINTA_SUAVE, va="top")
ax.set_xlim(0, 10.1)
ax.set_ylim(-0.75, 5.2)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Celda LSTM en un paso de tiempo t", fontsize=11, color=TINTA, loc="left")
fig.savefig(CARPETA / "ej2_celda_lstm.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("diagramas guardados en", CARPETA)
