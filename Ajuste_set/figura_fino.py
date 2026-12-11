"""
Sección 3: filamento ancho (ref_final_100) frente a fino (ref_fino_final_100), con 100 semillas cada uno.
    - Ion_ancho_fino: I_on por pulso, media ± desviación de cada filamento y la medida
    - It_final, It_final_zoom: I-t del filamento fino frente a la curva objetivo (figura_comprobacion.figura_it_final)
Imprime además las cifras de la comparación.
"""
import numpy as np

from comun import DIR_LOTES, cargar_objetivo, i_on_por_pulso
from figura_comprobacion import figura_it_final
from figuras_sensibilidad import DIR_FIG_REF, PALETA, cargar_lote, cerrar, nueva_figura, plt, setup_paper_plt

LOTE_FINO = "ref_fino_final_100"


def main():
    setup_paper_plt(plt)
    obj = cargar_objetivo()
    k = np.arange(1, 51)
    med = i_on_por_pulso(obj["t"], obj["V"], obj["I_media"]) * 1e3
    fig, ax = nueva_figura()
    ax.plot(k, med, "-o", color="k", ms=6, lw=3, label="Medida (media)", zorder=5)
    for lote, color, texto in (("ref_final_100", PALETA[1], r"Filamento ancho ($\pm30$ / $\pm24$)"),
                               (LOTE_FINO, "red", r"Filamento fino ($\pm15$ / $\pm12$)")):
        j = cargar_lote(DIR_LOTES / lote, obj)["juegos"][0]
        y = np.array([s["ion"] for s in j["semillas"]]) * 1e3
        mu, sd = y.mean(0), y.std(0, ddof=1)
        ax.fill_between(k, mu - sd, mu + sd, color=color, alpha=0.2, lw=0)
        ax.plot(k, mu, color=color, lw=3, label=texto)
        error = 100 * np.sqrt(np.mean((mu[1:] - med[1:]) ** 2)) / med[1:].mean()
        dentro = int((abs(y[:, -1] / med[-1] - 1) <= 0.02).sum())
        percola = np.unique([s["pulso_perc"] for s in j["semillas"]], return_counts=True)
        print(f"{lote}: {len(y)} semillas, {j['n_validas']} válidas, percolan en {dict(zip(*percola))}, error {error:.2f} %, "
              f"I_on(50) {mu[-1]:.3f} ± {sd[-1]:.3f} [{y[:, -1].min():.3f}, {y[:, -1].max():.3f}], {dentro} dentro del ±2 %")
        print("  pulsos 1, 2, 5, 10, 20, 30, 50:", np.round(mu[[0, 1, 4, 9, 19, 29, 49]], 2),
              "| sd:", np.round(sd[[0, 1, 4, 9, 19, 29, 49]], 3), f"| sube 20-50: {mu[-1] - mu[19]:.2f}")
    print("medida:", np.round(med[[0, 1, 4, 9, 19, 29, 49]], 2))
    ax.set_xlabel("pulso $k$")
    ax.set_ylabel(r"$I_\mathrm{on}$ (\si{\milli\ampere})")
    cerrar(fig, ax, DIR_FIG_REF / LOTE_FINO / "Ion_ancho_fino", ncol=2)
    figura_it_final(obj, LOTE_FINO, 100)


if __name__ == "__main__":
    main()
