"""Figuras y métricas del estudio de sensibilidad (sección 1 del informe).

Lee Ajuste_set/lotes/sens_*/{lote.json, curvas.npz} y escribe en Ajuste_set/figuras/sensibilidad/:
  <lote>/It_completo, It_zoom, Ion_pulso, dIon_pulso, Tmax_pulso (solo térmicos, σ₀, grosor),
  <lote>/resumen_percolacion, resumen_Ion_final, resumen_subida, resumen_llenado, ocupacion_pulso,
  <lote>/backbone_pulso, semillas/It_{completo,zoom}_<juego>,
  mapa_Ea_gamma_<métrica>, ranking_{ion,llenado,percolacion}, metricas_sensibilidad.csv,
  sens_sigma_0/Ion_final_loglog

Las curvas de corriente van alineadas en la percolación (alinear_en_percolacion): el pulso en que percola
cada semilla es el primero, y la curva se coloca en la mediana de esos pulsos para compararla con los mismos
pulsos de la medida. La caída de corriente al percolar no se analiza (decisión del usuario).

Media y desviación entre semillas VÁLIDAS (las que guarda el lanzador en curvas.npz).
La ocupación de la banda y la fracción de backbone salen de lotes/<lote>/ocupacion.npz
(ocupacion_banda.py). Los mapas de la malla los hace evolucion_filamento.py.

Uso:  python Ajuste_set/figuras_sensibilidad.py [--dir-lotes RUTA] [lote ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/Users/antonio_lopez_torres/Documents/GitHub/RRAM_plots")
from common.rram_plot_style import (  # noqa: E402
    COLOR_EXP,
    FIGSIZE,
    LW_EXP,
    config_ax,
    guardar_figura,
    legend_IV,
    setup_paper_plt,
)

from comun import DIR_AJUSTE, DIR_LOTES, N_PULSOS, cargar_objetivo, i_on_por_pulso, pulso_de  # noqa: E402

DIR_FIG = DIR_AJUSTE / "figuras" / "sensibilidad"
DIR_FIG_REF = DIR_AJUSTE / "figuras" / "refinamiento"   # lotes ref_* (sección 2 del informe)

#: Paleta del usuario (7 colores) + octavo color para barridos de 8 valores.
PALETA = ["#66c2a5", "#3288bd", "#8338EC", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#bc80bd"]
#: Figuras de un solo juego (semillas): media simulada en rojo y medida en azul, como pide el usuario.
COLOR_MEDIA_SIM = "red"
COLOR_MEDIDA = "#3288bd"
PALETA_SEMILLAS = [c for c in PALETA if c != COLOR_MEDIDA]
LW_SIM = 2.0
ALPHA_BANDA = 0.25
#: Valores que se dejan fuera de la I–t ampliada: percolan tan tarde que obligan a una ventana muy ancha.
FUERA_DEL_ZOOM = {"gamma": [5.0], "franja": [30.0]}
PULSOS_TRAS_PERCOLAR = 5    # pulsos que se dibujan después del último en que percola algún juego
OCUPACION_LLENA = 0.999     # banda llena: fracción ocupada de la banda del filamento

#: Nombre para ejes/leyendas (LaTeX) y si el eje del parámetro es logarítmico.
ETIQUETAS = {
    "generation_energy": (r"$E_a$ (\si{\electronvolt})", False),
    "gamma": (r"$\gamma$", False),
    "grosor": (r"grosor (filas a cada lado)", False),
    "sigma_0": (r"$\sigma_0$ (\si{\siemens\per\meter})", True),
    "franja": (r"ancho de la franja (filas a cada lado)", False),
    "densidad_franja": (r"densidad de la franja", False),
    "factor_generar_calor": (r"factor\_generar\_calor", False),
    "conductividad_termica_CF": (r"$k_\mathrm{CF}$ (\si{\watt\per\meter\per\kelvin})", False),
    "conductividad_termica_electrodo": (r"$k_\mathrm{elec}$ (\si{\watt\per\meter\per\kelvin})", False),
}
CON_TEMPERATURA = {"sigma_0", "grosor", "factor_generar_calor",
                   "conductividad_termica_CF", "conductividad_termica_electrodo"}


# ── Utilidades ───────────────────────────────────────────────────────────
def dir_figuras(nombre_lote: str) -> Path:
    """Carpeta de figuras de un lote: refinamiento/ para ref_*, sensibilidad/ para el resto."""
    return (DIR_FIG_REF if nombre_lote.startswith("ref_") else DIR_FIG) / nombre_lote


def fmt_valor(param: str, v) -> str:
    if param == "sigma_0":
        m, e = f"{v:.2e}".split("e")
        m = m.rstrip("0").rstrip(".")
        return rf"${m}\times10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"
    if param == "factor_generar_calor":
        return rf"${v * 1e5:g}\times10^{{-5}}$"
    if param == "grosor":
        return f"{int(v)}"
    if param == "franja":
        return rf"$\pm{int(v)}$"
    if param == "densidad_franja":
        return rf"{100 * v:g}\,\%"
    return f"{v:g}"


def pulso_llenado(occ: np.ndarray | None) -> float:
    """Primer pulso (1-based) al final de cuya parte ON la banda está llena. NaN si no se llena."""
    if occ is None:
        return np.nan
    llenos = np.where(occ >= OCUPACION_LLENA)[0]
    return float(llenos[0] + 1) if llenos.size else np.nan


def temperatura_crecimiento(t, V, T, tp: float, pulso_llen: float) -> float:
    """Temperatura media en ON desde que percola hasta el final del pulso de llenado (o del tren, si no se llena)."""
    if np.isnan(tp):
        return np.nan
    fin = N_PULSOS if np.isnan(pulso_llen) else pulso_llen
    m = (V > 0.25) & (t > tp) & (t < fin * 1e-3) & np.isfinite(T)
    return float(T[m].mean()) if m.any() else np.nan


def alinear_en_percolacion(juego: dict, obj: dict) -> None:
    """
    Añade al juego sus curvas alineadas en el pulso de percolación (el pulso 1 de cada semilla es aquel en que percola).

    - `p_ref`: pulso (1-based) en que se coloca la curva: mediana de los pulsos de percolación de las semillas válidas.
    - `I_alin` de cada semilla válida y `I_alin_media`, `I_alin_sd` del juego, en la malla medida. Son NaN antes de
      `p_ref` y, al final, donde a alguna semilla ya no le quedan pulsos (las que percolaron más tarde).
    """
    validas = [s for s in juego["semillas"] if s["valida"]]
    if not validas:
        return
    por_pulso = len(obj["t"]) // N_PULSOS
    p_ref = int(np.floor(np.median([s["pulso_perc"] for s in validas]) + 0.5))
    ini = (p_ref - 1) * por_pulso
    for s in validas:
        curva = s["I"][(int(s["pulso_perc"]) - 1) * por_pulso:]
        s["I_alin"] = np.full(len(obj["t"]), np.nan)
        n = min(len(curva), len(obj["t"]) - ini)
        s["I_alin"][ini:ini + n] = curva[:n]
    M = np.array([s["I_alin"] for s in validas])
    juego["p_ref"], juego["I_alin_media"], juego["I_alin_sd"] = p_ref, M.mean(axis=0), M.std(axis=0)
    juego["ion_alin"] = i_on_por_pulso(obj["t"], obj["V"], juego["I_alin_media"])


def metricas_forma(juego: dict, obj: dict) -> None:
    """
    Métricas de «rápido al principio, lento al final» de cada semilla válida (pulsos contados desde la percolación).

    - `i2_rel`: I_on(2)/I_on(50); `sube_final`: lo que sube entre el pulso 20 y el último, en % de I_on(50);
    - `n90`: pulso en que alcanza el 90 % de I_on(50).
    El juego guarda además `err_curva`: error RMS de su media alineada frente a la medida, desde el pulso 2 [%].
    """
    for s in juego["semillas"]:
        s["i2_rel"] = s["sube_final"] = s["n90"] = np.nan
        if not s["valida"]:
            continue
        y = s["ion"][int(s["pulso_perc"]) - 1:]
        s["i2_rel"] = y[1] / y[-1]
        s["sube_final"] = 100 * (y[-1] - y[19]) / y[-1] if len(y) > 19 else np.nan
        s["n90"] = np.argmax(y[1:] >= 0.9 * y[-1]) + 2
    if "ion_alin" in juego:
        med = i_on_por_pulso(obj["t"], obj["V"], obj["I_media"])
        k = np.isfinite(juego["ion_alin"])
        k[: juego["p_ref"]] = False
        juego["err_curva"] = 100 * np.sqrt(np.mean((juego["ion_alin"][k] - med[k]) ** 2)) / med[k].mean()


def ventana_percolacion(juegos: list[dict]) -> tuple[int, int]:
    """Pulsos (1-based) de las figuras ampliadas: del primero en que percola algún juego al último más PULSOS_TRAS_PERCOLAR."""
    refs = [j["p_ref"] for j in juegos if "p_ref" in j]
    return (1, 1 + PULSOS_TRAS_PERCOLAR) if not refs else (min(refs), min(max(refs) + PULSOS_TRAS_PERCOLAR, N_PULSOS))


def cargar_lote(dir_lote: Path, obj: dict) -> dict:
    cfg = json.loads((dir_lote / "lote.json").read_text())
    c = np.load(dir_lote / "curvas.npz")
    f_occ = dir_lote / "ocupacion.npz"
    occ_all = np.load(f_occ) if f_occ.exists() else {}
    t, V = obj["t"], obj["V"]
    juegos = []
    for i, juego in enumerate(cfg["juegos"]):
        validas = list(c[f"j{i}_validas"]) if f"j{i}_validas" in c.files else []
        semillas = []
        for k in range(cfg["n_semillas"]):
            if f"j{i}_s{k}_I" not in c.files:
                continue
            I_k = c[f"j{i}_s{k}_I"]
            tp = float(c[f"j{i}_s{k}_tp"])
            ion = i_on_por_pulso(t, V, I_k)
            occ = occ_all[f"j{i}_s{k}"] if f"j{i}_s{k}" in occ_all else None
            bb = occ_all[f"j{i}_s{k}_backbone"] if f"j{i}_s{k}_backbone" in occ_all else None
            pp = np.nan if np.isnan(tp) else int(pulso_de(tp))   # 0-based
            j0 = None if np.isnan(pp) else int(pp) + 1          # primer pulso completo tras percolar
            T_k = c[f"j{i}_s{k}_T"] if f"j{i}_s{k}_T" in c.files else None
            semillas.append({
                "k": k,
                "I": I_k,
                "valida": k in validas,
                "pulso_perc": np.nan if np.isnan(pp) else pp + 1,   # 1-based
                "ion": ion,
                "ion_final": ion[-1],
                "subida": ion[-1] / ion[j0] if j0 is not None and j0 < N_PULSOS else np.nan,
                "occ": occ,
                "occ_50": np.nan if occ is None else occ[-1],
                "pulso_llen": pulso_llenado(occ),
                "bb": bb,
                "bb_min": np.nan if bb is None or np.isnan(bb).all() else np.nanmin(bb),
                "T_crec": np.nan if T_k is None else temperatura_crecimiento(t, V, T_k, tp, pulso_llenado(occ)),
                "Tmax": None if f"j{i}_s{k}_T" not in c.files else np.nanmax(c[f"j{i}_s{k}_T"]),
            })
        res = {"juego": juego, "semillas": semillas, "n_validas": len(validas)}
        if f"j{i}_I_media" in c.files:
            res["I_media"], res["I_sd"] = c[f"j{i}_I_media"], c[f"j{i}_I_sd"]
            res["ion_media"] = i_on_por_pulso(t, V, res["I_media"])
        occ_val = [s["occ"] for s in semillas if s["valida"] and s["occ"] is not None]
        if occ_val:
            res["occ_media"], res["occ_sd"] = np.mean(occ_val, axis=0), np.std(occ_val, axis=0)
        bb_val = [s["bb"] for s in semillas if s["valida"] and s["bb"] is not None]
        if bb_val:
            # Solo pulsos en que ya han percolado todas las semillas válidas
            res["bb_media"], res["bb_sd"] = np.mean(bb_val, axis=0), np.std(bb_val, axis=0)
        if f"j{i}_T_media" in c.files:
            res["T_media"], res["T_sd"] = c[f"j{i}_T_media"], c[f"j{i}_T_sd"]
        alinear_en_percolacion(res, obj)
        metricas_forma(res, obj)
        juegos.append(res)
    return {"nombre": dir_lote.name, "dir": dir_lote, "cfg": cfg, "juegos": juegos}


def estad(juego: dict, clave: str, solo_validas=True):
    """Media y desviación de una métrica por semilla (válidas por defecto)."""
    v = np.array([s[clave] for s in juego["semillas"] if (s["valida"] or not solo_validas)], dtype=float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan, 0) if v.size == 0 else (v.mean(), v.std(), v.size)


def nueva_figura():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    config_ax(ax)
    return fig, ax


def cerrar(fig, ax, ruta: Path, ncol=4):
    legend_IV(ax, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=ncol)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    guardar_figura(fig, str(ruta), "png")
    plt.close(fig)


# ── Figuras de un barrido ────────────────────────────────────────────────
def figuras_barrido(lote: dict, param: str, obj: dict):
    d = dir_figuras(lote["nombre"])
    t_ms = obj["t"] * 1e3
    ion_obj = i_on_por_pulso(obj["t"], obj["V"], obj["I_media"])
    pulsos = np.arange(1, N_PULSOS + 1)
    nombre_param = ETIQUETAS[param][0]
    aparte = lote.get("titulo", "")       # p. ej. el valor fijo de otro parámetro en los mapas

    def etiqueta(j):
        v = j["juego"][param]
        extra = "" if "I_media" in j else " (sin semillas válidas)"
        return f"{fmt_valor(param, v)}{extra}"

    # (a) I–t completo y zoom
    # Curvas alineadas en la percolación: no se dibuja ningún pulso anterior al de percolación
    fuera = lambda j: float(j["juego"][param]) in FUERA_DEL_ZOOM.get(param, [])
    p_ini, p_fin = ventana_percolacion([j for j in lote["juegos"] if not fuera(j)])
    for sufijo, t_min, t_max in (("It_completo", 0.0, 50.0), ("It_zoom", p_ini - 1.0, p_fin - 0.5)):
        fig, ax = nueva_figura()
        m = (t_ms >= t_min) & (t_ms <= t_max)
        # Vista completa: solo los tramos ON, para que las transiciones no tapen las curvas
        v = (lambda y: np.where(obj["V"] > 0, y, np.nan)[m]) if sufijo == "It_completo" else (lambda y: y[m])
        ax.plot(t_ms[m], v(obj["I_media"]) * 1e3, color=COLOR_EXP, lw=LW_EXP, label="Medida (media)", zorder=5)
        for n, j in enumerate(lote["juegos"]):
            col = PALETA[n % len(PALETA)]
            if sufijo == "It_zoom" and fuera(j):
                continue
            if "I_alin_media" not in j:
                ax.plot([], [], color=col, lw=LW_SIM, label=etiqueta(j))
                continue
            Im, Isd = v(j["I_alin_media"]) * 1e3, v(j["I_alin_sd"]) * 1e3
            ax.fill_between(t_ms[m], np.clip(Im - Isd, 0, None), Im + Isd, color=col, alpha=ALPHA_BANDA, lw=0)
            ax.plot(t_ms[m], Im, color=col, lw=LW_SIM, label=etiqueta(j))
        ax.set_xlim(t_min, t_max)
        ax.set_xlabel(r"$t$ (\si{\milli\second})")
        ax.set_ylabel(r"$I$ (\si{\milli\ampere})")
        ax.set_title(f"Barrido de {nombre_param}{aparte}" + (" (solo tramos ON)" if sufijo == "It_completo" else ""))
        cerrar(fig, ax, d / sufijo)

    # (b) I_on por pulso y (g) ΔI_on entre pulsos
    for sufijo, dif in (("Ion_pulso", False), ("dIon_pulso", True)):
        fig, ax = nueva_figura()
        y_obj = np.diff(ion_obj) if dif else ion_obj
        x = pulsos[:-1] if dif else pulsos
        ax.plot(x, y_obj * 1e3, "o-", color=COLOR_EXP, lw=LW_EXP, ms=4, label="Medida (media)", zorder=5)
        for n, j in enumerate(lote["juegos"]):
            col = PALETA[n % len(PALETA)]
            if "ion_alin" not in j:
                ax.plot([], [], color=col, lw=LW_SIM, label=etiqueta(j))
                continue
            y = np.diff(j["ion_alin"]) if dif else j["ion_alin"]
            if dif:
                y[j["p_ref"] - 1] = np.nan      # del pulso de percolación al siguiente: es la caída, no crecimiento
            ax.plot(x, y * 1e3, "o-", color=col, lw=LW_SIM, ms=3, label=etiqueta(j))
        ax.set_xlabel("pulso $k$")
        ax.set_ylabel(r"$I_\mathrm{on}(k+1)-I_\mathrm{on}(k)$ (\si{\milli\ampere})" if dif
                      else r"$I_\mathrm{on}$ (\si{\milli\ampere})")
        if dif:
            ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"Barrido de {nombre_param}{aparte}")
        cerrar(fig, ax, d / sufijo)

    # (h) Ocupación de la banda por pulso (media ± σ de semillas válidas)
    fig, ax = nueva_figura()
    for n, j in enumerate(lote["juegos"]):
        col = PALETA[n % len(PALETA)]
        if "occ_media" not in j:
            ax.plot([], [], color=col, lw=LW_SIM, label=etiqueta(j))
            continue
        ax.fill_between(pulsos, np.clip(j["occ_media"] - j["occ_sd"], 0, 1), np.clip(j["occ_media"] + j["occ_sd"], 0, 1), color=col, alpha=ALPHA_BANDA, lw=0)
        ax.plot(pulsos, j["occ_media"], "o-", color=col, lw=LW_SIM, ms=3, label=etiqueta(j))
    ax.set_xlabel("pulso $k$")
    ax.set_ylabel("fracción ocupada de la banda (final de ON)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Barrido de {nombre_param}{aparte}")
    cerrar(fig, ax, d / "ocupacion_pulso")

    # (i) Fracción de backbone por pulso (media ± σ de semillas válidas)
    fig, ax = nueva_figura()
    for n, j in enumerate(lote["juegos"]):
        col = PALETA[n % len(PALETA)]
        if "bb_media" not in j:
            ax.plot([], [], color=col, lw=LW_SIM, label=etiqueta(j))
            continue
        ax.fill_between(pulsos, j["bb_media"] - j["bb_sd"], np.minimum(j["bb_media"] + j["bb_sd"], 1), color=col, alpha=ALPHA_BANDA, lw=0)
        ax.plot(pulsos, j["bb_media"], "o-", color=col, lw=LW_SIM, ms=3, label=etiqueta(j))
    ax.set_xlabel("pulso $k$")
    ax.set_ylabel("celdas del backbone / celdas sin ramas muertas")
    ax.set_title(f"Barrido de {nombre_param}{aparte}")
    cerrar(fig, ax, d / "backbone_pulso")

    # (d) T_max por pulso
    if param in CON_TEMPERATURA:
        fig, ax = nueva_figura()
        for n, j in enumerate(lote["juegos"]):
            col = PALETA[n % len(PALETA)]
            if "T_media" not in j:
                ax.plot([], [], color=col, lw=LW_SIM, label=etiqueta(j))
                continue
            p = np.floor(obj["t"] / 1e-3 + 1e-9).astype(int)
            tmax = np.array([np.nanmax(j["T_media"][p == q]) for q in range(N_PULSOS)])
            ax.plot(pulsos, tmax, "o-", color=col, lw=LW_SIM, ms=3, label=etiqueta(j))
        ax.set_xlabel("pulso $k$")
        ax.set_ylabel(r"$T_\mathrm{max}$ (\si{\kelvin})")
        ax.set_title(f"Barrido de {nombre_param}{aparte}")
        cerrar(fig, ax, d / "Tmax_pulso")

    # (c) Resúmenes frente al valor del parámetro (semillas válidas; percolación con todas)
    valores = np.array([j["juego"][param] for j in lote["juegos"]], dtype=float)
    resumenes = [
        ("resumen_percolacion", "pulso_perc", False, 1.0, "pulso de percolación", None),
        ("resumen_Ion_final", "ion_final", True, 1e3, r"$I_\mathrm{on}$ en el pulso 50 (\si{\milli\ampere})", ion_obj[-1] * 1e3),
        ("resumen_subida", "subida", True, 1.0, r"$I_\mathrm{on}(50)/I_\mathrm{on}(k_p+1)$", None),
        ("resumen_llenado", "pulso_llen", True, 1.0, "pulso en que se llena la banda", None),
        ("resumen_ocupacion50", "occ_50", True, 1.0, "ocupación de la banda en el pulso 50", None),
    ]
    for sufijo, clave, solo_val, escala, ylab, ref in resumenes:
        fig, ax = nueva_figura()
        est = [estad(j, clave, solo_val) for j in lote["juegos"]]
        mu = np.array([e[0] for e in est]) * escala
        sd = np.array([e[1] for e in est]) * escala
        for n, (v, m_, s_) in enumerate(zip(valores, mu, sd)):
            ax.errorbar(v, m_, yerr=s_, fmt="o", color=PALETA[n % len(PALETA)], ms=10, capsize=6, lw=2)
        ok = np.isfinite(mu)
        ax.plot(valores[ok], mu[ok], "-", color="gray", lw=1, zorder=0, label="Simulación (media $\\pm\\sigma$)")
        if ref is not None:
            ax.axhline(ref, color=COLOR_EXP, lw=LW_EXP, ls="--", label="Medida")
        if ETIQUETAS[param][1]:
            ax.set_xscale("log")
        ax.set_xlabel(nombre_param)
        ax.set_ylabel(ylab)
        cerrar(fig, ax, d / sufijo, ncol=2)


#: Mapas del paso 3: (clave, solo semillas válidas, escala, título con el valor medido, formato)
METRICAS_FORMA = [
    ("err_curva", True, 1.0, r"error de la curva desde el pulso 2 (\%)", "%.1f"),
    ("ion_final", True, 1e3, r"$I_\mathrm{on}$ en el pulso 50 (\si{\milli\ampere}); medida 2.87", "%.2f"),
    ("i2_rel", True, 1.0, r"$I_\mathrm{on}(2)/I_\mathrm{on}(50)$; medida 0.68", "%.2f"),
    ("sube_final", True, 1.0, r"subida del pulso 20 al 50 (\%); medida 9", "%.1f"),
    ("n90", True, 1.0, r"pulso en que llega al 90\,\% del final; medida 18", "%.1f"),
    ("occ_50", True, 100.0, r"ocupación de la banda en el pulso 50 (\%)", "%.1f"),
    ("pulso_perc", False, 1.0, "pulso de percolación", "%.1f"),
]


# ── Mapas de dos parámetros ──────────────────────────────────────────────
def figuras_mapa(lote: dict, py: str = "generation_energy", px: str = "gamma",
                 dir_fig: Path | None = None, prefijo: str = "mapa_Ea_gamma", metricas: list | None = None):
    """Una figura por métrica: media de las semillas en cada casilla (py en filas, px en columnas)."""
    dir_fig = dir_fig or DIR_FIG
    ys = sorted({float(j["juego"][py]) for j in lote["juegos"]})
    xs = sorted({float(j["juego"][px]) for j in lote["juegos"]})
    metricas = metricas or [
        ("pulso_perc", False, 1.0, "pulso de percolación", "%.1f"),
        ("ion_final", True, 1e3, r"$I_\mathrm{on}$ en el pulso 50 (\si{\milli\ampere})", "%.2f"),
        ("pulso_llen", True, 1.0, "pulso en que se llena la banda", "%.1f"),
        ("occ_50", True, 1.0, "ocupación de la banda en el pulso 50", "%.2f"),
        ("subida", True, 1.0, r"$I_\mathrm{on}(50)/I_\mathrm{on}(k_p+1)$", "%.2f"),
    ]
    for clave, solo_val, escala, titulo, fmt in metricas:
        M = np.full((len(ys), len(xs)), np.nan)
        for j in lote["juegos"]:
            M[ys.index(float(j["juego"][py])), xs.index(float(j["juego"][px]))] = (j.get(clave, np.nan) if clave == "err_curva" else estad(j, clave, solo_val)[0]) * escala
        fig, ax = plt.subplots(figsize=FIGSIZE)
        im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto")
        for a_ in range(len(ys)):
            for b_ in range(len(xs)):
                txt = "--" if np.isnan(M[a_, b_]) else fmt % M[a_, b_]
                ax.text(b_, a_, txt, ha="center", va="center", color="black" if np.isnan(M[a_, b_]) else "white")
        ax.set_xticks(range(len(xs)), [fmt_valor(px, v) for v in xs])
        ax.set_yticks(range(len(ys)), [fmt_valor(py, v) for v in ys])
        ax.set_xlabel(ETIQUETAS[px][0])
        ax.set_ylabel(ETIQUETAS[py][0])
        ax.set_title(titulo)
        fig.colorbar(im, ax=ax)
        dir_fig.mkdir(parents=True, exist_ok=True)
        guardar_figura(fig, str(dir_fig / f"{prefijo}_{clave}"), "png")
        plt.close(fig)


# ── I–t de cada semilla frente a la medida ───────────────────────────────
def figuras_semillas(lote: dict, obj: dict, dir_fig: Path):
    """Una figura por juego con la I–t de cada semilla, la media simulada y la media medida."""
    t_ms = obj["t"] * 1e3
    variables = [k for k in lote["juegos"][0]["juego"]
                 if len({float(j["juego"][k]) for j in lote["juegos"]}) > 1]
    for j in lote["juegos"]:
        desc = ", ".join(f"{SIMBOLO.get(k, k)} = {fmt_valor(k, j['juego'][k])}" for k in variables)
        nombre_arch = "_".join(f"{k}_{float(j['juego'][k]):g}" for k in variables) or "unico"
        on = obj["V"] > 0
        p_ini, p_fin = ventana_percolacion([j])
        for sufijo, t_min, t_max in (("completo", 0.0, 50.0), ("zoom", p_ini - 1.0, p_fin - 0.5)):
            fig, ax = nueva_figura()
            m = (t_ms >= t_min) & (t_ms <= t_max)
            # Vista completa: solo los tramos ON, para que las transiciones no tapen las semillas
            v = (lambda y: np.where(on, y, np.nan)[m]) if sufijo == "completo" else (lambda y: y[m])
            ax.plot(t_ms[m], v(obj["I_media"]) * 1e3, color=COLOR_MEDIDA, lw=LW_EXP,
                    label="Medida (media)", zorder=4)
            for n, sem in enumerate(j["semillas"]):
                color = PALETA_SEMILLAS[n % len(PALETA_SEMILLAS)]
                if "I_alin" not in sem:       # no percola o le quedan pocos pulsos: solo se nombra
                    ax.plot([], [], ":", color=color, lw=1.2, label=f"semilla {sem['k']} (no válida)")
                    continue
                ax.plot(t_ms[m], v(sem["I_alin"]) * 1e3, color=color, lw=1.2,
                        label=f"semilla {sem['k']} (pulso {int(sem['pulso_perc'])})", zorder=3)
            if "I_alin_media" in j:
                ax.plot(t_ms[m], v(j["I_alin_media"]) * 1e3, color=COLOR_MEDIA_SIM, lw=LW_EXP, label="Simulación (media)", zorder=5)
            ax.set_xlim(t_min, t_max)
            ax.set_xlabel(r"$t$ (\si{\milli\second})")
            ax.set_ylabel(r"$I$ (\si{\milli\ampere})")
            ax.set_title(desc + (" (solo tramos ON)" if sufijo == "completo" else ""))
            cerrar(fig, ax, dir_fig / "semillas" / f"It_{sufijo}_{nombre_arch}")


# ── Ranking y tabla de métricas ─────────────────────────────────────────
def es_base(juego: dict, base: dict) -> bool:
    return all(np.isclose(float(juego[k]), float(v)) for k, v in base.items())


def ranking_y_tabla(lotes: dict, base: dict):
    filas, ranking = [], []
    for nombre, lote in lotes.items():
        param = nombre.removeprefix("sens_")
        for j in lote["juegos"]:
            fila = {"lote": nombre, **{k: j["juego"][k] for k in base}, "n_validas": j["n_validas"]}
            for clave, solo in (("pulso_perc", False), ("ion_final", True), ("subida", True), ("pulso_llen", True), ("occ_50", True), ("bb_min", True), ("Tmax", True), ("T_crec", True)):
                mu, sd, n = estad(j, clave, solo)
                fila[f"{clave}_media"], fila[f"{clave}_sd"] = mu, sd
            filas.append(fila)
        if param not in ETIQUETAS:
            continue
        ion = np.array([estad(j, "ion_final")[0] for j in lote["juegos"]])
        sat = np.array([estad(j, "pulso_llen")[0] for j in lote["juegos"]])
        perc = np.array([estad(j, "pulso_perc", False)[0] for j in lote["juegos"]])
        ib = [n for n, j in enumerate(lote["juegos"]) if es_base(j["juego"], base)]
        ion_b = ion[ib[0]] if ib else np.nan
        ranking.append({
            "param": param,
            "ion_rango_rel": (np.nanmax(ion) - np.nanmin(ion)) / ion_b if np.isfinite(ion_b) and np.isfinite(ion).any() else np.nan,
            "sat_rango": np.nanmax(sat) - np.nanmin(sat) if np.isfinite(sat).any() else np.nan,
            "perc_rango": np.nanmax(perc) - np.nanmin(perc) if np.isfinite(perc).any() else np.nan,
        })

    DIR_FIG.mkdir(parents=True, exist_ok=True)
    with open(DIR_FIG / "metricas_sensibilidad.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    if ranking:
        for clave, xlab, suf in (
            ("ion_rango_rel", r"$\Delta I_\mathrm{on}(50) / I_\mathrm{on}^\mathrm{base}(50)$ en todo el rango", "ion"),
            ("sat_rango", "variación del pulso de llenado de la banda (pulsos)", "llenado"),
            ("perc_rango", "variación del pulso de percolación (pulsos)", "percolacion"),
        ):
            r = sorted(ranking, key=lambda x: -np.nan_to_num(x[clave]))
            fig, ax = nueva_figura()
            y = np.arange(len(r))
            ax.barh(y, [np.nan_to_num(x[clave]) for x in r], color=PALETA[1])
            ax.set_yticks(y, [ETIQUETAS[x["param"]][0] for x in r])
            ax.invert_yaxis()
            ax.set_xlabel(xlab)
            guardar_figura(fig, str(DIR_FIG / f"ranking_{suf}"), "png")
            plt.close(fig)
    return filas, ranking


# ── Símbolos y figuras de síntesis ───────────────────────────────────────────
SIMBOLO = {
    "franja": "franja", "densidad_franja": "densidad",
    "generation_energy": r"$E_a$", "gamma": r"$\gamma$", "sigma_0": r"$\sigma_0$", "grosor": "grosor",
    "factor_generar_calor": r"$f_\mathrm{calor}$", "conductividad_termica_CF": r"$k_\mathrm{CF}$",
    "conductividad_termica_electrodo": r"$k_\mathrm{elec}$",
}

def figuras_sintesis(lotes: dict, base: dict, obj: dict):
    """I_on(50) frente a σ₀ en log–log, con referencia ∝ σ₀."""
    ion_obj = i_on_por_pulso(obj["t"], obj["V"], obj["I_media"])[-1]

    # I_on(50) frente a σ₀ en log–log: ¿es proporcional?
    if "sens_sigma_0" in lotes:
        juegos = sorted(lotes["sens_sigma_0"]["juegos"], key=lambda j: float(j["juego"]["sigma_0"]))
        sig = np.array([float(j["juego"]["sigma_0"]) for j in juegos])
        ion = np.array([estad(j, "ion_final") for j in juegos])[:, :2] * 1e3
        occ = np.array([estad(j, "occ_50")[0] for j in juegos])
        lleno = occ >= OCUPACION_LLENA
        ib = next(n for n, j in enumerate(juegos) if es_base(j["juego"], base))
        fig, ax = nueva_figura()
        xs = np.geomspace(sig[0], sig[-1], 50)
        ax.plot(xs, ion[ib, 0] * xs / sig[ib], ":", color="0.4", lw=2, label=r"$\propto\sigma_0$ (desde la base)")
        ax.errorbar(sig[lleno], ion[lleno, 0], yerr=ion[lleno, 1], fmt="o", color=PALETA[1], ms=10, capsize=4, label="banda llena en el pulso 50")
        ax.errorbar(sig[~lleno], ion[~lleno, 0], yerr=ion[~lleno, 1], fmt="o", mfc="white", mec=PALETA[1], mew=2, ms=10, capsize=4, ecolor=PALETA[1], label="banda sin llenar")
        ax.axhline(ion_obj * 1e3, color=COLOR_EXP, ls="--", lw=LW_EXP, label="medida")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(ETIQUETAS["sigma_0"][0])
        ax.set_ylabel(r"$I_\mathrm{on}$ en el pulso 50 (\si{\milli\ampere})")
        cerrar(fig, ax, DIR_FIG / "sens_sigma_0" / "Ion_final_loglog", ncol=2)


def comprobar_base(lotes: dict, base: dict):
    """Con semillas comunes, el punto base debe dar la misma I_media en todos los lotes."""
    ref, nombre_ref = None, None
    for nombre, lote in lotes.items():
        for j in lote["juegos"]:
            if es_base(j["juego"], base) and "I_media" in j:
                if ref is None:
                    ref, nombre_ref = j["I_media"], nombre
                else:
                    dif = np.nanmax(np.abs(j["I_media"] - ref))
                    print(f"  base {nombre} vs {nombre_ref}: max |ΔI| = {dif * 1e3:.3g} mA")


#: Barridos en que cambia además otro parámetro de forma controlada (σ₀ corregida, densidad sin franja).
PARAMETRO_LOTE = {"ref_franja": "franja", "ref_densidad": "densidad_franja", "ref_fino_densidad": "densidad_franja", "ref_fino_grosor": "grosor"}


def parametro_barrido(lote: dict) -> str | None:
    """El parámetro que cambia en el lote, o None si no es un barrido de uno solo."""
    for prefijo, param in PARAMETRO_LOTE.items():
        if lote["nombre"].startswith(prefijo):
            return param
    claves = [k for k in lote["juegos"][0]["juego"] if len({float(j["juego"][k]) for j in lote["juegos"]}) > 1]
    return claves[0] if len(claves) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lotes", nargs="*")
    ap.add_argument("--dir-lotes", type=Path, default=DIR_LOTES)
    a = ap.parse_args()

    from sensibilidad import BASE
    setup_paper_plt(plt)
    obj = cargar_objetivo()
    nombres = a.lotes or sorted(p.name for p in a.dir_lotes.glob("sens_*") if (p / "curvas.npz").exists())
    lotes = {n: cargar_lote(a.dir_lotes / n, obj) for n in nombres}
    for n, lote in lotes.items():
        param = parametro_barrido(lote)
        if param in ETIQUETAS:
            figuras_barrido(lote, param, obj)
        elif n == "sens_mapa_Ea_gamma":
            figuras_mapa(lote)
        elif n.startswith("ref_mapa_Ea_gamma"):
            d = DIR_FIG_REF / n
            figuras_mapa(lote, dir_fig=d, prefijo="mapa", metricas=METRICAS_FORMA)
            for ea in sorted({float(j["juego"]["generation_energy"]) for j in lote["juegos"]}):
                sub = {"nombre": f"{n}/Ea_{ea:g}",
                       "titulo": rf", $E_a = {ea:g}$ \si{{\electronvolt}}",
                       "juegos": [j for j in lote["juegos"] if np.isclose(float(j["juego"]["generation_energy"]), ea)]}
                figuras_barrido(sub, "gamma", obj)
        elif n == "ref_mapa_sigma_gamma":
            d = DIR_FIG_REF / n
            figuras_mapa(lote, "sigma_0", "gamma", d, "mapa")
            for s0 in sorted({float(j["juego"]["sigma_0"]) for j in lote["juegos"]}):
                sub = {"nombre": f"{n}/sigma_{s0:g}",
                       "juegos": [j for j in lote["juegos"] if np.isclose(float(j["juego"]["sigma_0"]), s0)]}
                figuras_barrido(sub, "gamma", obj)
        figuras_semillas(lote, obj, dir_figuras(n))
        print(f"[{n}] figuras listas")
    # Las figuras de síntesis solo tienen sentido con el estudio de sensibilidad completo.
    sens = {n: l for n, l in lotes.items() if n.startswith("sens_")}
    if sens and not a.lotes:
        comprobar_base(sens, BASE)
        ranking_y_tabla(sens, BASE)
        figuras_sintesis(sens, BASE, obj)
    print(f"Figuras en {DIR_FIG}")


if __name__ == "__main__":
    main()
