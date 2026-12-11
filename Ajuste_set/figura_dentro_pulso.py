"""
Qué hace la corriente dentro de cada pulso: medida, modelo térmico por defecto y los dos cambios del diagnóstico
(resistencia sin efecto de T y electrodo fijo a 300 K). Requiere el lote ref_diagnostico de refinamiento.py.
"""
import numpy as np

from comun import DIR_LOTES, cargar_objetivo, cargar_simulacion, promediar_en_malla, pulso_de
from figuras_sensibilidad import DIR_FIG_REF, PALETA, cerrar, nueva_figura, plt, setup_paper_plt

PULSOS = (5, 9)        # primer y último pulso dibujados
CASOS = ((0, "Modelo por defecto", "red"),
         (1, r"Resistencia sin efecto de $T$ ($\alpha_T=0$)", PALETA[4]),
         (2, r"Electrodo fijo a \SI{300}{\kelvin}", PALETA[2]))


def cambio_dentro_del_pulso(t, V, I) -> np.ndarray:
    """Cambio [%] de la corriente entre el principio y el final de la parte ON de cada pulso (2 % de los puntos, sin los bordes)."""
    r = []
    for p in range(1, 51):
        i = I[(pulso_de(t) == p - 1) & (V > 0.25)]
        n = max(len(i) // 50, 1)
        r.append(100 * (i[-2 * n:-n].mean() / i[n:2 * n].mean() - 1))
    return np.array(r)


def media_juego(dir_resultados, n_semillas: int) -> dict:
    sims = [cargar_simulacion(dir_resultados, k) for k in range(1, n_semillas + 1)]
    return {"t": sims[0]["t"], "V": sims[0]["V"], "I": np.mean([s["I"] for s in sims], axis=0),
            "T": np.mean([s["T"] for s in sims], axis=0)}


def resumen(nombre, d):
    c = cambio_dentro_del_pulso(d["t"], d["V"], d["I"])
    T = f" | T pulso 5: {d['T'][4010]:.0f} -> {d['T'][4498]:.0f} K" if "T" in d else ""
    print(f"{nombre}: pulso 5 {c[4]:+.1f} %, media 5-50 {c[4:].mean():+.2f} %, sube en {(c[4:] > 0).sum()} de 46{T}")


def main():
    setup_paper_plt(plt)
    obj = cargar_objetivo()
    t, an = obj["t"], float(np.median(np.diff(obj["t"])))
    us = (t * 1e6) % 1000
    on = (obj["V"] > 0.25) & (us > 8) & (us < 492)
    p = pulso_de(t) + 1
    vista = (p >= PULSOS[0]) & (p <= PULSOS[1])
    fig, ax = nueva_figura()

    def dibujar(I, etiqueta, color):
        ref = I[(p == PULSOS[0]) & on][:5].mean()
        ax.plot(t[vista] * 1e3, np.where(on, I / ref, np.nan)[vista], color=color, lw=3, label=etiqueta)

    dibujar(obj["I_media"], "Medida", "k")
    resumen("Medida", {"t": t, "V": obj["V"], "I": obj["I_media"]})
    for i, etiqueta, color in CASOS:
        d = media_juego(DIR_LOTES / "ref_diagnostico" / f"juego_{i:02d}" / "Results", 6)
        dibujar(promediar_en_malla(d["t"], d["I"], t, an), etiqueta, color)
        resumen(etiqueta, d)
    resumen("Configuración final (semillas nuevas)", media_juego(DIR_LOTES / "ref_comprobacion/juego_00/Results", 12))
    ax.set_xlabel(r"$t$ (\si{\milli\second})")
    ax.set_ylabel("$I$ / $I$ al inicio del pulso 5")
    cerrar(fig, ax, DIR_FIG_REF / "diagnostico_dentro_del_pulso", ncol=2)


if __name__ == "__main__":
    main()
