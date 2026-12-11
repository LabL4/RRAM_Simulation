"""Evolución del filamento en la malla de cada lote, recortada a la banda, en varios instantes.

Para cada juego se elige la semilla representativa (`semilla_representativa`: válida, con I_on(50) más
cercana a la media del juego; si empatan, la de curva I_on(k) más cercana a la media) y se dibuja en el estado inicial (paso 0) y al final de la parte ON de los pulsos PULSOS (el
último paso con tensión: comun.paso_fin_on). Los paneles los dibujan las funciones de
RRAM/Representate.py; aquí solo se componen las rejillas (filas = juegos, columnas = instantes):

- evolucion:    estado con el filamento (`dibujar_estado_filamento`);
- probabilidad: probabilidad de generación por paso (`dibujar_probabilidad`), escala logarítmica común;
- temperatura:  temperatura (`dibujar_temperatura`), escala común.

Líneas de puntos: límites de la banda. Sobre cada panel: pulso, ocupación de la banda (%) y tiempo del estado.
Una figura por lote y campo; en los mapas de dos parámetros, una por valor del parámetro de GRUPO.
Salida: Ajuste_set/figuras/{sensibilidad | refinamiento}/<lote>/estados/

Uso:  python Ajuste_set/evolucion_filamento.py [--campos estado probabilidad temperatura] [lote ...]
      (por defecto, los tres campos y todos los lotes sens_*)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

from comun import DIR_LOTES, RAIZ_REPO, cargar_objetivo, paso_fin_on
from figuras_sensibilidad import SIMBOLO, cargar_lote, dir_figuras, estad, fmt_valor

sys.path.insert(0, str(RAIZ_REPO))
from RRAM.Representate import (  # noqa: E402
    dibujar_estado_filamento,
    dibujar_probabilidad,
    dibujar_temperatura,
    guardar_figura,
    leyenda_estado_filamento,
    mapa_temperatura_malla,
    setup_paper_plt,
    texto_tiempo,
)

PULSOS = [1, 2, 5, 10, 20, 50]          # final de la parte ON de estos pulsos (1-based)
MARGEN_FILAS = 4                        # filas extra a cada lado de la banda en el recorte
CAMPOS = ("estado", "probabilidad", "temperatura")
NOMBRES = {"estado": "evolucion", "probabilidad": "probabilidad", "temperatura": "temperatura"}
#: En los mapas de dos parámetros, el que separa las figuras (el otro va en las filas).
GRUPO = {"sens_mapa_Ea_gamma": "generation_energy", "ref_mapa_sigma_gamma": "sigma_0",
         "ref_mapa_Ea_gamma": "generation_energy", "ref_mapa_Ea_gamma_frio": "generation_energy",
         "ref_mapa_Ea_gamma_fino": "generation_energy"}


def semilla_representativa(juego: dict) -> int:
    """
    Semilla válida con I_on(50) más cercana a la media del juego (la 0 si no hay válidas).

    Con la banda llena todas las semillas acaban en la misma I_on(50) y ese criterio no distingue
    entre ellas: los empates se resuelven con la curva I_on(k) más cercana (RMS) a la media del juego.
    """
    validas = [s for s in juego["semillas"] if s["valida"] and np.isfinite(s["ion_final"])]
    if not validas:
        return 0
    mu = estad(juego, "ion_final")[0]
    dist = np.array([abs(s["ion_final"] - mu) for s in validas])
    empatadas = [s for s, d in zip(validas, dist) if d <= dist.min() + 1e-6 * mu]
    media = np.mean([s["ion"] for s in validas], axis=0)
    return min(empatadas, key=lambda s: np.sqrt(np.mean((s["ion"] - media) ** 2)))["k"]


def cargar_instantes(dir_sim: Path, n: int) -> dict:
    """Estados completos de los instantes de la figura, límites de la banda y tamaño de celda."""
    meta = json.loads((dir_sim / f"sim_metadata_{n}.json").read_text())
    centro = int(meta["centros_calculados"][0])
    g = int(np.ravel(meta["ctes_dict"]["grosor_filamento"])[0])
    instantes = []
    for paso in [0] + [paso_fin_on(k) for k in PULSOS]:
        with np.load(dir_sim / "set" / f"Estado_pp_set_sim_{n}_paso_{paso}.npz") as d:
            e = {"estado": d["actual_state"], "filamento": d["cf_clean_matrix"], "P": d["probabilidad_matrix"].astype(float)}
            e["T"] = mapa_temperatura_malla(d["temperatura"], e["estado"].shape)
        e["t"] = paso * float(meta["params_dict"]["paso_temporal"])
        e["occ"] = e["estado"][centro - g : centro + g + 1].mean()
        instantes.append(e)
    return {"instantes": instantes, "banda": (centro - g, centro + g)}


def _norma(campo: str, filas: list[dict]):
    """Escala de color común a toda la figura."""
    todos = [e for f in filas for e in f["instantes"]]
    if campo == "probabilidad":
        pos = np.concatenate([e["P"][e["P"] > 0].ravel() for e in todos])
        return LogNorm(np.percentile(pos, 1), pos.max())
    if campo == "temperatura":
        return Normalize(min(e["T"].min() for e in todos), max(e["T"].max() for e in todos))
    return None


def figura(campo: str, juegos: list[dict], filas: list[dict], salida: Path, titulo: str = "") -> None:
    variables = [k for k in juegos[0]["juego"] if k != "num_trampas" and len({float(j["juego"][k]) for j in juegos}) > 1]
    norma = _norma(campo, filas)
    n_filas_malla = filas[0]["instantes"][0]["estado"].shape[0]
    # Misma ventana vertical en toda la figura: la de la banda más ancha
    vista = (max(min(f["banda"][0] for f in filas) - MARGEN_FILAS, 0),
             min(max(f["banda"][1] for f in filas) + MARGEN_FILAS, n_filas_malla - 1))
    n_col = len(PULSOS) + 1
    n_columnas_malla = filas[0]["instantes"][0]["estado"].shape[1]
    ancho = 3.0                                                        # pulgadas por panel
    # Los rótulos de la izquierda y la barra de color quitan ~15 % de ancho a los paneles (aspecto 1:1)
    alto = 0.85 * ancho * (vista[1] - vista[0] + 1) / n_columnas_malla + 0.6   # + título del panel (dos líneas)

    setup_paper_plt(plt, scaling=1.2)      # antes de crear la figura
    fig, axes = plt.subplots(len(filas), n_col, figsize=(ancho * n_col, alto * len(filas) + 1.0),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for r, (j, f) in enumerate(zip(juegos, filas)):
        for c, e in enumerate(f["instantes"]):
            ax = axes[r, c]
            comunes = dict(banda=f["banda"], filas_visibles=vista)
            if campo == "estado":
                im = dibujar_estado_filamento(ax, e["estado"], e["filamento"], **comunes)
            elif campo == "probabilidad":
                im = dibujar_probabilidad(ax, e["P"], e["estado"], e["filamento"], norma, **comunes)
            else:
                im = dibujar_temperatura(ax, e["T"], e["estado"], e["filamento"], norma, **comunes)
            por_ciento = rf"{100 * e['occ']:.0f}\,\%" if plt.rcParams["text.usetex"] else f"{100 * e['occ']:.0f} %"
            extra = f", {e['T'].max():.0f} K" if campo == "temperatura" else ""
            ax.set_title(f"{'Initial' if c == 0 else f'Pulse {PULSOS[c - 1]}'}: {por_ciento}{extra}\n{texto_tiempo(e['t'])}")
            ax.label_outer()
        desc = "\n".join(f"{SIMBOLO_MALLA.get(v, v)} = {fmt_valor(v, j['juego'][v])}" for v in variables)
        axes[r, 0].set_ylabel((desc + "\n" if desc else "") + f"(seed {j['k_rep']})\n" + axes[r, 0].get_ylabel())
    if titulo:
        fig.suptitle(titulo)
    if campo == "estado":
        fig.legend(handles=leyenda_estado_filamento(), loc="outside lower center", ncol=2)
    else:
        etiqueta = "Generation probability per step" if campo == "probabilidad" else "Temperature (K)"
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01).set_label(etiqueta)
    salida.parent.mkdir(parents=True, exist_ok=True)
    guardar_figura(fig, str(salida), "png", dpi=200)
    plt.close(fig)
    print(f"  {salida.parent.parent.name}/{salida.parent.name}/{salida.name}")


#: Símbolos de las filas (figuras en inglés): el grosor se rotula con su símbolo g.
SIMBOLO_MALLA = {**SIMBOLO, "grosor": "$g$", "franja": "strip", "densidad_franja": "density"}


def figuras_grupo(juegos: list[dict], dir_lote: Path, d: Path, sufijo: str, titulo: str, campos) -> None:
    for j in juegos:
        j["k_rep"] = semilla_representativa(j)
    filas = [cargar_instantes(dir_lote / f"juego_{j['indice']:02d}" / "Results" / f"simulation_{j['k_rep'] + 1}", j["k_rep"] + 1)
             for j in juegos]
    for campo in campos:
        figura(campo, juegos, filas, d / f"{NOMBRES[campo]}{sufijo}", titulo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lotes", nargs="*")
    ap.add_argument("--campos", nargs="+", choices=CAMPOS, default=list(CAMPOS))
    ap.add_argument("--juegos", nargs="+", type=int, help="solo estos juegos (índices en lote.json); la figura lleva el sufijo _seleccion")
    ap.add_argument("--dir-lotes", type=Path, default=DIR_LOTES)
    a = ap.parse_args()
    obj = cargar_objetivo()
    nombres = a.lotes or sorted(p.name for p in a.dir_lotes.glob("sens_*") if (p / "curvas.npz").exists())
    for n in nombres:
        lote = cargar_lote(a.dir_lotes / n, obj)
        for i, j in enumerate(lote["juegos"]):
            j["indice"] = i
        d = dir_figuras(n) / "estados"
        print(f"[{n}]")
        q = GRUPO.get(n)
        if q is None:
            elegidos = [lote["juegos"][i] for i in a.juegos] if a.juegos else lote["juegos"]
            figuras_grupo(elegidos, a.dir_lotes / n, d, "_seleccion" if a.juegos else "", "", a.campos)
            continue
        for v in sorted({float(j["juego"][q]) for j in lote["juegos"]}):
            sub = [j for j in lote["juegos"] if np.isclose(float(j["juego"][q]), v)]
            figuras_grupo(sub, a.dir_lotes / n, d, f"_{q}_{v:g}", f"{SIMBOLO_MALLA[q]} = {fmt_valor(q, v)}", a.campos)


if __name__ == "__main__":
    main()
