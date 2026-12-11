"""
Temperatura en la configuración final de las secciones 2 y 3, con la semilla representativa de cada lote.
    - mapas_temperatura: temperatura de toda la malla al final de la parte ON de los pulsos PULSOS_MAPA
    - T_centro: temperatura de la celda central (marcada en los mapas) durante los 50 pulsos
Se leen los estados guardados: cada 100 pasos y en los extremos de cada tramo ON y OFF.

Uso:  python Ajuste_set/figura_temperatura.py [lote ...]     (por defecto, los de 100 semillas)
"""
import re
import sys

import numpy as np

from comun import DIR_LOTES, N_PULSOS, cargar_objetivo, paso_fin_on
from evolucion_filamento import (
    Normalize, dibujar_temperatura, guardar_figura, json, mapa_temperatura_malla, semilla_representativa, texto_tiempo,
)
from evolucion_filamento import setup_paper_plt as estilo_mapas
from figuras_sensibilidad import DIR_FIG_REF, cargar_lote, config_ax, plt, setup_paper_plt

PULSOS_MAPA = (5, 50)
CELDA_NM = 0.25


def leer_estado(carpeta, n: int, paso: int) -> dict:
    with np.load(carpeta / f"Estado_pp_set_sim_{n}_paso_{paso}.npz") as d:
        estado = d["actual_state"]
        return {"estado": estado, "filamento": d["cf_clean_matrix"], "T": mapa_temperatura_malla(d["temperatura"], estado.shape)}


def main():
    obj = cargar_objetivo()
    for lote in sys.argv[1:] or ["ref_final_100", "ref_fino_final_100"]:
        n = semilla_representativa(cargar_lote(DIR_LOTES / lote, obj)["juegos"][0]) + 1
        sim = DIR_LOTES / lote / f"juego_00/Results/simulation_{n}"
        meta = json.loads((sim / f"sim_metadata_{n}.json").read_text())
        fila, g = int(meta["centros_calculados"][0]), int(np.ravel(meta["ctes_dict"]["grosor_filamento"])[0])
        dt = float(meta["params_dict"]["paso_temporal"])

        mapas = [leer_estado(sim / "set", n, paso_fin_on(p)) for p in PULSOS_MAPA]
        col = mapas[0]["estado"].shape[1] // 2
        norma = Normalize(min(m["T"].min() for m in mapas), max(m["T"].max() for m in mapas))
        estilo_mapas(plt, scaling=1.5)
        fig, axes = plt.subplots(1, 2, figsize=(10, 12), sharey=True, layout="constrained")
        for ax, p, m in zip(axes, PULSOS_MAPA, mapas):
            im = dibujar_temperatura(ax, m["T"], m["estado"], m["filamento"], norma, banda=(fila - g, fila + g))
            ax.plot((col + 0.5) * CELDA_NM, (fila + 0.5) * CELDA_NM, "o", ms=10, mfc="white", mec="black", mew=2, zorder=10)
            ax.set_title(f"Pulse {p}, {texto_tiempo(paso_fin_on(p) * dt)}")
            ax.label_outer()
            print(f"{lote} (semilla {n - 1}) pulso {p}: centro {m['T'][fila, col]:.2f} K, máx {m['T'].max():.2f}, mín {m['T'].min():.2f}, "
                  f"ocupación de la banda {100 * m['estado'][fila - g:fila + g + 1].mean():.0f} %")
        fig.colorbar(im, ax=axes, fraction=0.05, pad=0.02).set_label("Temperature (K)")
        (DIR_FIG_REF / lote).mkdir(parents=True, exist_ok=True)
        guardar_figura(fig, str(DIR_FIG_REF / lote / "mapas_temperatura"), "png", dpi=200)
        plt.close(fig)

        pasos = sorted(int(re.search(r"paso_(\d+)", f.name).group(1)) for f in (sim / "set").glob("Estado_pp_set_*.npz"))
        T = np.array([leer_estado(sim / "set", n, p)["T"][fila, col] for p in pasos])
        t = np.array(pasos) * dt * 1e3
        setup_paper_plt(plt)
        fig, ax = plt.subplots(figsize=(22, 8.5))
        config_ax(ax)
        ax.plot(t, T, color="red", lw=2)
        ax.set_xlim(-0.3, N_PULSOS)
        ax.set_xlabel(r"$t$ (\si{\milli\second})")
        ax.set_ylabel(r"$T$ en el centro (\si{\kelvin})")
        guardar_figura(fig, str(DIR_FIG_REF / lote / "T_centro"), "png")
        plt.close(fig)
        fin = [T[pasos.index(paso_fin_on(p))] for p in (1, 2, 5, 10, 20, 50)]
        off = [T[pasos.index(min(p * 1000 - 1, pasos[-1]))] for p in (2, 5, 10, 20, 50)]
        print(f"  centro ({(col + .5) * CELDA_NM:.2f}, {(fila + .5) * CELDA_NM:.2f}) nm; máx {T.max():.2f} K en t = {t[T.argmax()]:.3f} ms; "
              f"fin de ON 1,2,5,10,20,50: {np.round(fin, 2)}; fin de OFF 2,5,10,20,50: {np.round(off, 2)}; {len(pasos)} estados")


if __name__ == "__main__":
    main()
