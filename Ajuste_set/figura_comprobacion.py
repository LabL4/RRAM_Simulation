"""
Comprobación del ajuste con las 12 semillas nuevas (lote ref_comprobacion):
    - Ion_pulso: I_on por pulso, con las 6 semillas del ajuste y la medida
    - It_final: I-t de los 50 pulsos completos (ON y OFF), media de las 12 semillas frente a la curva objetivo
Con el lote ref_final_100 repite It_final con sus 100 semillas e Ion_pulso con los tres grupos.
"""
import numpy as np

from comun import DIR_LOTES, cargar_objetivo, cargar_simulacion, i_on_por_pulso, promediar_en_malla
from figuras_sensibilidad import DIR_FIG_REF, FIGSIZE, PALETA, cargar_lote, cerrar, config_ax, nueva_figura, plt, setup_paper_plt


def figura_it_final(obj: dict, lote: str, n_semillas: int):
    t, paso = obj["t"], float(np.median(np.diff(obj["t"])))
    sims = [cargar_simulacion(DIR_LOTES / lote / "juego_00/Results", k) for k in range(1, n_semillas + 1)]
    I = np.mean([promediar_en_malla(s["t"], s["I"], t, paso) for s in sims], axis=0)
    # Los 50 pulsos y la ampliación de los 6 primeros
    for nombre, hasta, tam, (lw_med, lw_sim), ncol in (("It_final", 50.0, (22, 8.5), (2.6, 1.4), 2),
                                                       ("It_final_zoom", 5.5, FIGSIZE, (3.5, 2.5), 1)):
        m = t * 1e3 <= hasta
        fig, ax = plt.subplots(figsize=tam)
        config_ax(ax)
        ax.plot(t[m] * 1e3, obj["I_media"][m] * 1e3, color="k", lw=lw_med, label="Curva objetivo (media de las 98 medidas)")
        ax.plot(t[m] * 1e3, I[m] * 1e3, color="red", lw=lw_sim, label=f"Simulación (media de {n_semillas} semillas)")
        ax.set_xlim(-0.006 * hasta, hasta)
        ax.set_xlabel(r"$t$ (\si{\milli\second})")
        ax.set_ylabel(r"$I$ (\si{\milli\ampere})")
        cerrar(fig, ax, DIR_FIG_REF / lote / nombre, ncol=ncol)


def figura_ion_grupos(obj: dict, grupos: list):
    """I_on por pulso de varios grupos [(juego, color, texto)]; solo el último lleva su banda de ± desviación."""
    k = np.arange(1, 51)
    med, sd = (i_on_por_pulso(obj["t"], obj["V"], obj[c]) * 1e3 for c in ("I_media", "I_sd"))
    fig, ax = nueva_figura()
    ax.fill_between(k, med - sd, med + sd, color="0.8", lw=0, label=r"Medida ($\pm$ desviación de los 98 ciclos)")
    ax.plot(k, med, "-o", color="k", ms=6, lw=3, label="Medida (media)")
    for j, color, texto in grupos:
        y = np.array([s["ion"] for s in j["semillas"]]) * 1e3
        if j is grupos[-1][0]:
            ax.fill_between(k, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), color=color, alpha=0.3, lw=0)
        ax.plot(k, y.mean(0), color=color, lw=3, label=texto)
    ax.set_xlabel("pulso $k$")
    ax.set_ylabel(r"$I_\mathrm{on}$ (\si{\milli\ampere})")
    cerrar(fig, ax, DIR_FIG_REF / "ref_final_100" / "Ion_pulso", ncol=2)


def main():
    setup_paper_plt(plt)
    obj = cargar_objetivo()
    mapa = cargar_lote(DIR_LOTES / "ref_mapa_Ea_gamma_frio", obj)["juegos"]
    ajuste = next(j for j in mapa if np.isclose(float(j["juego"]["generation_energy"]), 1.0)
                  and np.isclose(float(j["juego"]["gamma"]), 6.0))
    nuevas = cargar_lote(DIR_LOTES / "ref_comprobacion", obj)["juegos"][0]
    k = np.arange(1, 51)
    med, sd = (i_on_por_pulso(obj["t"], obj["V"], obj[c]) * 1e3 for c in ("I_media", "I_sd"))
    fig, ax = nueva_figura()
    ax.fill_between(k, med - sd, med + sd, color="0.8", lw=0, label=r"Medida ($\pm$ desviación de los 98 ciclos)")
    ax.plot(k, med, "-o", color="k", ms=6, lw=3, label="Medida (media)")
    for j, color, texto in ((ajuste, PALETA[2], "Semillas del ajuste"), (nuevas, "red", "Semillas nuevas")):
        y = np.array([s["ion"] for s in j["semillas"]]) * 1e3
        ax.fill_between(k, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), color=color, alpha=0.2, lw=0)
        ax.plot(k, y.mean(0), color=color, lw=3, label=f"{texto} ({len(y)})")
        print(f"{texto}: error {j['err_curva']:.2f} %, I_on(50) {y[:, -1].mean():.3f} ± {y[:, -1].std(ddof=1):.3f} "
              f"[{y[:, -1].min():.3f}, {y[:, -1].max():.3f}] mA, I_on(1) {y[:, 0].mean():.2f}")
        print("  dentro de ±1 desviación de la medida:", int((abs(y.mean(0) - med) <= sd).sum()), "de 50 pulsos")
    print("Medida: I_on(50)", round(med[-1], 3), "±", round(sd[-1], 3))
    ax.set_xlabel("pulso $k$")
    ax.set_ylabel(r"$I_\mathrm{on}$ (\si{\milli\ampere})")
    ax.set_title(r"$E_a = 1.00$ \si{\electronvolt}, $\gamma = 6$, $\sigma_0 = 1.9\times 10^{7}$ \si{\siemens\per\meter}")
    cerrar(fig, ax, DIR_FIG_REF / "ref_comprobacion" / "Ion_pulso", ncol=2)
    figura_it_final(obj, "ref_comprobacion", 12)
    if (DIR_LOTES / "ref_final_100").exists():
        figura_it_final(obj, "ref_final_100", 100)
        cien = cargar_lote(DIR_LOTES / "ref_final_100", obj)["juegos"][0]
        figura_ion_grupos(obj, [(ajuste, PALETA[2], "6 semillas del ajuste"), (nuevas, PALETA[4], "12 semillas nuevas"),
                                (cien, "red", "100 semillas nuevas")])


if __name__ == "__main__":
    main()
