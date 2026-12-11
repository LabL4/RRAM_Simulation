"""Piezas comunes del ajuste del SET (0.5 V, periodo 1000 µs).

- Rutas y constantes del experimento.
- Carga del objetivo (media medida) y de una simulación.
- Validez de una semilla y de un juego de parámetros.
- Métrica: solo después de percolar (t > t_p), solo en la parte ON del pulso.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# ── Rutas ────────────────────────────────────────────────────────────────
DIR_AJUSTE = Path(__file__).resolve().parent
RAIZ_REPO = DIR_AJUSTE.parent
DIR_MEDIDAS = RAIZ_REPO / "Resultados_Anteriores" / "pulsed_measurements_v4"
DIR_LOTES = DIR_AJUSTE / "lotes"
OBJETIVO_NPZ = DIR_AJUSTE / "objetivo_set_0p5V_1000us.npz"
HISTORIAL_CSV = DIR_AJUSTE / "historial.csv"

# ── Experimento ──────────────────────────────────────────────────────────
V_SET = 0.5            # V
V_RESET = -0.5         # V: solo ciclos de la campaña 1 (reset = −set), meas_0..97
RAMP_US = 1000         # periodo completo [µs]
PASOS_ON = 500         # con paso_temporal = 1e-6 s, pasos = µs
PASOS_OFF = 500
N_PULSOS = 50
PERIODO_S = RAMP_US * 1e-6

# ── Criterios de validez (acordados con el usuario) ──────────────────────
MIN_PULSOS_PERCOLADOS = 20     # pulsos completos después de percolar
FRACCION_MIN_SEMILLAS = 0.5    # el juego vale si al menos la mitad de semillas valen

# ── Regla de trampas iniciales ───────────────────────────────────────────
FRACCION_TRAMPAS = 0.35        # ≈ 35 % de las celdas de la banda (g=3 → 98)
N_COLUMNAS = 40


def num_trampas_para(grosor: int) -> int:
    """Trampas iniciales ≈ 35 % de la banda del filamento: (2g+1) filas × 40 columnas."""
    return int(round(FRACCION_TRAMPAS * (2 * grosor + 1) * N_COLUMNAS))


# ── Objetivo ─────────────────────────────────────────────────────────────
def cargar_objetivo(ruta: Path = OBJETIVO_NPZ) -> dict:
    """Devuelve t, V, I_media, I_sd, n_ciclos de la media medida."""
    d = np.load(ruta)
    return {k: d[k] for k in d.files}


# ── Simulación ───────────────────────────────────────────────────────────
def cargar_simulacion(dir_results: Path, n_save: int) -> dict | None:
    """Lee Data_pp_set y metadata de Results/simulation_{n_save}. None si no existe."""
    carpeta = Path(dir_results) / f"simulation_{n_save}"
    f_datos = carpeta / f"Data_pp_set_{n_save}.npz"
    f_meta = carpeta / f"sim_metadata_{n_save}.json"
    if not (f_datos.exists() and f_meta.exists()):
        return None
    d = np.load(f_datos)
    cab = str(d["header_datos_sim"][0]).split(",")
    D = d["datos_sim"]
    meta = json.loads(f_meta.read_text())
    col = {nombre: i for i, nombre in enumerate(cab)}
    paso_p = meta.get("paso_percolacion")
    t = D[:, col["t[s]"]]
    return {
        "t": t,
        "V": D[:, col["V[V]"]],
        "I": D[:, col["I_total[A]"]],
        "T": D[:, col["T_1[K]"]] if "T_1[K]" in col else None,
        "paso_percolacion": paso_p,
        "t_percolacion": float(t[paso_p]) if paso_p is not None and paso_p < len(t) else None,
    }


def promediar_en_malla(t_sim, x_sim, t_malla, ancho):
    """Media de x_sim en ventanas [t_i − ancho/2, t_i + ancho/2) centradas en la malla medida.

    La medida promedia 5 µs por punto; así la simulación (1 µs) se compara igual.
    """
    lo = np.searchsorted(t_sim, t_malla - ancho / 2, side="left")
    hi = np.searchsorted(t_sim, t_malla + ancho / 2, side="left")
    acum = np.concatenate([[0.0], np.cumsum(x_sim)])
    n = hi - lo
    out = np.full(len(t_malla), np.nan)
    ok = n > 0
    out[ok] = (acum[hi[ok]] - acum[lo[ok]]) / n[ok]
    return out


def pulso_de(t):
    """Índice de pulso (0-based) del instante t."""
    return np.floor(np.asarray(t) / PERIODO_S + 1e-9).astype(int)


def paso_fin_on(pulso: int) -> int:
    """Último paso con tensión del pulso (1-based): 499, 1499... El siguiente es ya el primero a 0 V."""
    return (pulso - 1) * (PASOS_ON + PASOS_OFF) + PASOS_ON - 1


def i_on_por_pulso(t, V, I):
    """Corriente media en la parte ON de cada pulso (NaN si el pulso no tiene puntos ON)."""
    p = pulso_de(t)
    on = V > V_SET / 2
    res = np.full(N_PULSOS, np.nan)
    for j in range(N_PULSOS):
        m = on & (p == j)
        if m.any():
            res[j] = I[m].mean()
    return res


def evaluar_semilla(sim: dict | None) -> dict:
    """Validez de una semilla: percola y le quedan ≥ MIN_PULSOS_PERCOLADOS pulsos completos."""
    if sim is None:
        return {"valida": False, "motivo": "sin datos", "pulso_percolacion": None, "pulsos_percolados": 0}
    if sim["t_percolacion"] is None:
        return {"valida": False, "motivo": "no percola", "pulso_percolacion": None, "pulsos_percolados": 0}
    j_p = int(pulso_de(sim["t_percolacion"]))
    completos = N_PULSOS - (j_p + 1)
    valida = completos >= MIN_PULSOS_PERCOLADOS
    return {
        "valida": valida,
        "motivo": "" if valida else f"solo {completos} pulsos percolados",
        "pulso_percolacion": j_p,
        "pulsos_percolados": completos,
    }


def evaluar_juego(sims: list[dict | None], objetivo: dict) -> dict:
    """Métrica de un juego de parámetros (varias semillas).

    - Solo semillas válidas.
    - Ventana: puntos ON medidos con t > t_p de TODAS las semillas válidas
      (la media no cambia de composición dentro de la ventana).
    - err_rel = RMS(I_sim − I_med) / media(I_med) en la ventana.
    - Además: I_on por pulso (sim y medida) y su error relativo en los pulsos percolados.
    """
    info = [evaluar_semilla(s) for s in sims]
    validas = [s for s, i in zip(sims, info) if i["valida"]]
    n_val, n_tot = len(validas), len(sims)
    res = {
        "n_semillas": n_tot,
        "n_validas": n_val,
        "semillas": info,
        "valido": n_val >= math.ceil(FRACCION_MIN_SEMILLAS * n_tot) and n_val > 0,
    }
    if not res["valido"]:
        res.update(err_rel=np.nan, err_ion=np.nan, motivo=f"{n_val}/{n_tot} semillas válidas")
        return res

    t_m, V_m, I_m = objetivo["t"], objetivo["V"], objetivo["I_media"]
    ancho = float(np.median(np.diff(t_m)))
    curvas = np.array([promediar_en_malla(s["t"], s["I"], t_m, ancho) for s in validas])
    I_sim = curvas.mean(axis=0)
    t_p_max = max(s["t_percolacion"] for s in validas)
    ventana = (V_m > V_SET / 2) & (t_m > t_p_max) & np.isfinite(I_sim)

    err = I_sim[ventana] - I_m[ventana]
    ion_sim = i_on_por_pulso(t_m, V_m, I_sim)
    ion_med = i_on_por_pulso(t_m, V_m, I_m)
    j0 = int(pulso_de(t_p_max)) + 1          # primer pulso completo con todas percoladas
    ion_err = (ion_sim[j0:] - ion_med[j0:]) / ion_med[j0:]

    res.update(
        motivo="",
        t_p_max=t_p_max,
        primer_pulso_comparado=j0,
        n_puntos=int(ventana.sum()),
        err_rel=float(np.sqrt(np.mean(err**2)) / np.mean(I_m[ventana])),
        sesgo_rel=float(np.mean(err) / np.mean(I_m[ventana])),
        err_ion=float(np.sqrt(np.nanmean(ion_err**2))),
        ion_sim_primero=float(ion_sim[j0]),
        ion_sim_ultimo=float(ion_sim[-1]),
        ion_med_primero=float(ion_med[j0]),
        ion_med_ultimo=float(ion_med[-1]),
        subida_sim=float(ion_sim[-1] / ion_sim[j0]),
        subida_med=float(ion_med[-1] / ion_med[j0]),
        I_sim=I_sim,
        ion_sim=ion_sim,
        ion_med=ion_med,
    )
    return res
