"""Figuras del objetivo del ajuste: las medidas de SET a 0.5 V y 1000 µs (transparentes) y su media.

Uso:  python Ajuste_set/figura_objetivo.py
Salida: Ajuste_set/figuras/objetivo_completo.png  (los 50 pulsos)
        Ajuste_set/figuras/objetivo_zoom.png      (primeros 3 pulsos)
"""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/antonio_lopez_torres/Documents/GitHub/RRAM_plots")
from common.rram_plot_style import (  # noqa: E402
    FIGSIZE,
    LW_EXP,
    config_ax,
    guardar_figura,
    legend_IV,
    setup_paper_plt,
)

from comun import DIR_AJUSTE, DIR_MEDIDAS, RAMP_US, V_RESET, V_SET, cargar_objetivo  # noqa: E402

DIR_FIG = DIR_AJUSTE / "figuras"

#: Colores de la figura del objetivo.
COLOR_MEDIDAS = "#3288bd"   # todas las medidas individuales (de _PALETA_N)
COLOR_MEDIA = "red"         # media de las medidas

def cargar_medidas() -> np.ndarray:
    """Corriente de set de cada medida usada en el objetivo: (n_medidas, puntos)."""
    idx = pd.read_csv(DIR_MEDIDAS / "indice_medidas.csv")
    sel = idx[
        np.isclose(idx.v_set, V_SET)
        & np.isclose(idx.v_reset, V_RESET)
        & np.isclose(idx.ramp_us, RAMP_US)
    ]
    curvas = []
    for ruta in sel.ruta:
        with open(DIR_MEDIDAS / ruta, "rb") as fh:
            curvas.append([x["current"] for x in pickle.load(fh)["set"]["data"]])
    return np.array(curvas, dtype=float)


def dibujar(obj, medidas, t_max_ms, ruta: Path):
    t_ms = obj["t"] * 1e3
    m = t_ms <= t_max_ms

    fig, ax = plt.subplots(figsize=FIGSIZE)
    config_ax(ax)
    for k, I_k in enumerate(medidas):
        ax.plot(t_ms[m], I_k[m] * 1e3, color=COLOR_MEDIDAS, lw=0.6, alpha=0.15,
                label=f"Medidas ({len(medidas)})" if k == 0 else None)
    ax.plot(t_ms[m], obj["I_media"][m] * 1e3, color=COLOR_MEDIA, lw=LW_EXP,
            label="Media")
    ax.set_xlabel(r"$t$ (\si{\milli\second})")
    ax.set_ylabel(r"$I$ (\si{\milli\ampere})")
    ax.set_xlim(0, t_max_ms)
    ax.set_title(r"SET medido: $V = \SI{0.5}{\volt}$, periodo \SI{1000}{\micro\second}")
    leg = legend_IV(ax, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    leg.get_lines()[0].set_alpha(0.8)
    leg.get_lines()[0].set_linewidth(2)
    guardar_figura(fig, str(ruta), "png")
    plt.close(fig)


def main():
    setup_paper_plt(plt)
    DIR_FIG.mkdir(exist_ok=True)
    obj = cargar_objetivo()
    medidas = cargar_medidas()
    if len(medidas) != int(obj["n_ciclos"]) or not np.allclose(medidas.mean(axis=0), obj["I_media"]):
        raise ValueError("Las medidas cargadas no coinciden con el objetivo guardado")
    dibujar(obj, medidas, 50.0, DIR_FIG / "objetivo_completo")
    dibujar(obj, medidas, 3.0, DIR_FIG / "objetivo_zoom")
    print(f"Figuras en {DIR_FIG}")


if __name__ == "__main__":
    main()
