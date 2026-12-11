"""Lanza un lote de juegos de parámetros (varias semillas cada uno) y lo evalúa.

Cada lote vive en Ajuste_set/lotes/<lote>/ y no toca Init_data/, Results/ ni logs/
del proyecto: cada juego tiene su propio Init_data, Results y logs.

- Máximo 6 simulaciones a la vez (MAX_PARALELO).
- Semillas comunes entre juegos (lista explícita, o seed_base + k): la misma en init y en exec,
  para que las diferencias entre juegos no sean ruido de semillas distintas.
- Protocolo: tren de 50 pulsos 0.5 V, 500 µs ON / 500 µs OFF (igual que la medida).
- Solo PP_set, sin muro. Guarda estados intermedios cada PASOS_GUARDAR_ESTADO pasos.
- evaluar_lote guarda en curvas.npz la curva de cada semilla y, por juego, la media y la
  desviación típica de I y T entre las semillas válidas.

Uso desde Python:
    from lanzador import lanzar_lote
    lanzar_lote("sens_01", [{"generation_energy": 1.0, "grosor": 6}, ...])

Uso por línea de comandos (juegos en un JSON con una lista de dicts):
    python lanzador.py <lote> <juegos.json> [--semillas 6] [--seed-base 1000]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from comun import (
    DIR_LOTES,
    HISTORIAL_CSV,
    N_COLUMNAS,
    N_PULSOS,
    PASOS_OFF,
    PASOS_ON,
    RAIZ_REPO,
    V_SET,
    cargar_objetivo,
    cargar_simulacion,
    evaluar_juego,
    num_trampas_para,
)

MAX_PARALELO = 6
N_SEMILLAS = 6
SEED_BASE = 1000
PASOS_GUARDAR_ESTADO = 100   # 5 estados por semiperiodo (500 pasos); ≈ 16 MB por simulación

# Parámetros libres del ajuste (y el nombre del juego en el CSV de simulación).
LIBRES = [
    "generation_energy",
    "gamma",
    "grosor",
    "sigma_0",
    "factor_generar_calor",
    "conductividad_termica_CF",
    "conductividad_termica_electrodo",
    "r_termica_no_percola",    # temperatura Joule antes de percolar [K/W]
    "franja",                  # semiancho [filas] de la franja donde se siembran las vacantes iniciales
    "densidad_franja",         # fracción de celdas de la franja con vacante inicial
    "divisor_gamma_1_filamento",
    "alpha_T",                   # 0: la resistencia no depende de la temperatura (solo para el diagnóstico)
    "k_electrodo_enfriamiento",  # 0: electrodo fijo a Temperatura_electrodo (300 K) durante todo el SET
    "generacion_t_acumulado",  # True: t_ef = n·dt en la generación del SET; False: dt fijo
]


def num_trampas_juego(juego: dict) -> int | None:
    """Vacantes iniciales del juego: densidad_franja de la franja, o el 35 % de la banda si no hay franja."""
    if "num_trampas" in juego:
        return int(juego["num_trampas"])
    if "franja" in juego:
        return int(round(juego["densidad_franja"] * (2 * int(juego["franja"]) + 1) * N_COLUMNAS))
    return num_trampas_para(int(juego["grosor"])) if "grosor" in juego else None


def _params_simulacion(juego: dict) -> dict:
    """Traduce un juego (claves de LIBRES) a parámetros de ConfigManager."""
    p = dict(juego)
    p.setdefault("pasos_guardar_estado", PASOS_GUARDAR_ESTADO)
    if (n := num_trampas_juego(juego)) is not None:
        p["num_trampas"] = n
    if "grosor" in p:
        p["grosor_filamento"] = [int(p.pop("grosor"))]
    if "franja" in p:
        p["grosor_filamento_init"] = [int(p.pop("franja"))]
        del p["densidad_franja"]
    return p


def _protocolo():
    from RRAM.voltage_controller import constante, tren_pulsos

    return {
        "pp_set": tren_pulsos(V_SET, PASOS_ON, 0.0, PASOS_OFF, N_PULSOS),
        "sp_set": [constante(0.0, 1)],
        "pp_reset": [constante(0.0, 1)],
        "sp_reset": [constante(0.0, 1)],
    }


def _entorno():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(RAIZ_REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("RRAM_LOG_LEVEL", "WARNING")
    return env


def preparar_juego(dir_juego: Path, juego: dict, semillas: list[int]) -> None:
    """
    Escribe el Init_data del juego (una fila idéntica por semilla) y genera los estados iniciales.

    Se detiene si algún estado inicial contiene ya un filamento (condición del usuario).
    """
    sys.path.insert(0, str(RAIZ_REPO))
    from RRAM import init_simulation, simulation_config
    from RRAM.topologia_filamentos import percola

    n_semillas = len(semillas)

    manager = simulation_config.ConfigManager()
    params = _params_simulacion(juego)
    params["protocolo_voltaje"] = _protocolo()
    manager.add_zip(zip_params={"num_filamentos": [1] * n_semillas}, fixed_params=params)

    init_dir = dir_juego / "Init_data"
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):      # el resumen de voltaje se repite por fila
        manager.export_to_init_data(str(init_dir))

    # init siembra la fila i con seed + i: para que la fila k use semillas[k] se genera con
    # seed = semillas[k] - k y se conserva solo esa fila.
    estados = []
    for k, semilla in enumerate(semillas):
        init_simulation.build_initial_states(init_dir, seed=semilla - k)
        with np.load(init_dir / f"init_state_{k}.npz") as d:
            estados.append(d["actual_state"])
    for k, (semilla, estado) in enumerate(zip(semillas, estados)):
        if percola(estado):
            raise ValueError(f"{dir_juego.name}: con la semilla {semilla} el estado inicial ya contiene un filamento")
        np.savez_compressed(init_dir / f"init_state_{k}.npz", actual_state=estado)


def _exec(dir_juego: Path, k: int, semilla: int) -> tuple[Path, int, int, float]:
    cmd = [
        sys.executable, "-m", "RRAM", "exec", str(k),
        "--init-data-dir", str(dir_juego / "Init_data"),
        "--results-dir", str(dir_juego / "Results"),
        "--seed", str(semilla),
        "--stop-at", "pp_set",
        "--no-muro",
    ]
    t0 = time.time()
    with open(dir_juego / f"exec_{k}.out", "w") as fh:
        r = subprocess.run(cmd, cwd=dir_juego, env=_entorno(), stdout=fh, stderr=subprocess.STDOUT)
    return dir_juego, k, r.returncode, time.time() - t0


def evaluar_lote(lote: str, escribir_historial: bool = True) -> list[dict]:
    """Evalúa todos los juegos de un lote; guarda resultados.csv y curvas.npz en el lote."""
    dir_lote = DIR_LOTES / lote
    cfg = json.loads((dir_lote / "lote.json").read_text())
    objetivo = cargar_objetivo()
    filas, curvas = [], {}
    for i, juego in enumerate(cfg["juegos"]):
        dir_juego = dir_lote / f"juego_{i:02d}"
        sims = [cargar_simulacion(dir_juego / "Results", k + 1) for k in range(cfg["n_semillas"])]
        r = evaluar_juego(sims, objetivo)
        fila = {"lote": lote, "juego": i, **{c: juego.get(c, "") for c in LIBRES}}
        fila["num_trampas"] = num_trampas_juego(juego) or ""
        fila.update({
            "valido": r["valido"],
            "n_validas": r["n_validas"],
            "pulsos_percolacion": ";".join(
                "-" if s["pulso_percolacion"] is None else str(s["pulso_percolacion"]) for s in r["semillas"]
            ),
            **{c: r.get(c, "") for c in (
                "err_rel", "sesgo_rel", "err_ion", "primer_pulso_comparado",
                "ion_sim_primero", "ion_sim_ultimo", "ion_med_primero", "ion_med_ultimo",
                "subida_sim", "subida_med", "motivo",
            )},
        })
        filas.append(fila)
        # Curvas de cada semilla en la malla medida (para el resumen de sensibilidad)
        t_m = objetivo["t"]
        ancho = float(np.median(np.diff(t_m)))
        from comun import promediar_en_malla
        for k, s in enumerate(sims):
            if s is not None:
                curvas[f"j{i}_s{k}_I"] = promediar_en_malla(s["t"], s["I"], t_m, ancho)
                if s["T"] is not None:
                    curvas[f"j{i}_s{k}_T"] = promediar_en_malla(s["t"], s["T"], t_m, ancho)
                curvas[f"j{i}_s{k}_tp"] = np.nan if s["t_percolacion"] is None else s["t_percolacion"]
        # Media y desviación típica entre las semillas VÁLIDAS (criterio de comun.evaluar_semilla)
        validas = [k for k, info in enumerate(r["semillas"]) if info["valida"]]
        curvas[f"j{i}_validas"] = np.array(validas, dtype=int)
        for magnitud in ("I", "T"):
            claves = [f"j{i}_s{k}_{magnitud}" for k in validas if f"j{i}_s{k}_{magnitud}" in curvas]
            if claves:
                M = np.array([curvas[c] for c in claves])
                curvas[f"j{i}_{magnitud}_media"] = M.mean(axis=0)
                curvas[f"j{i}_{magnitud}_sd"] = M.std(axis=0)

    np.savez(dir_lote / "curvas.npz", t=objetivo["t"], **curvas)
    columnas = list(filas[0].keys())
    with open(dir_lote / "resultados.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)
    if escribir_historial:
        # Si el lote trae columnas que el historial no tiene, se reescribe entero con la unión
        # de columnas (las filas antiguas quedan vacías en las nuevas): nunca filas desalineadas.
        previas, cab = [], []
        if HISTORIAL_CSV.exists():
            with open(HISTORIAL_CSV, newline="") as fh:
                lector = csv.DictReader(fh)
                cab = list(lector.fieldnames or [])
                previas = list(lector)
        cab += [c for c in columnas if c not in cab]
        with open(HISTORIAL_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cab, restval="")
            w.writeheader()
            w.writerows(previas + filas)
    return filas


def lanzar_lote(lote: str, juegos: list[dict], n_semillas: int = N_SEMILLAS, seed_base: int = SEED_BASE,
                semillas: list[int] | None = None) -> list[dict]:
    """
    Prepara, ejecuta (≤ 6 a la vez) y evalúa un lote de juegos.

    semillas: lista explícita de semillas comunes a todos los juegos; None → seed_base, seed_base + 1...
    """
    semillas = list(semillas) if semillas is not None else [seed_base + k for k in range(n_semillas)]
    n_semillas = len(semillas)
    for j in juegos:
        desconocidas = set(j) - set(LIBRES) - {"num_trampas"}
        if desconocidas:
            raise ValueError(f"Claves no previstas en un juego: {desconocidas}")
    dir_lote = DIR_LOTES / lote
    if dir_lote.exists():
        raise FileExistsError(f"El lote {lote} ya existe: elige otro nombre")
    dir_lote.mkdir(parents=True)
    (dir_lote / "lote.json").write_text(json.dumps(
        {"juegos": juegos, "n_semillas": n_semillas, "semillas": semillas}, indent=2))

    t0 = time.time()
    dirs = []
    for i, juego in enumerate(juegos):
        d = dir_lote / f"juego_{i:02d}"
        d.mkdir()
        preparar_juego(d, juego, semillas)
        dirs.append(d)
    print(f"[{lote}] init listo para {len(juegos)} juegos × {n_semillas} semillas ({time.time() - t0:.0f} s)")

    tareas = [(d, k) for d in dirs for k in range(n_semillas)]
    fallos = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALELO) as ex:
        futs = [ex.submit(_exec, d, k, semillas[k]) for d, k in tareas]
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            d, k, rc, dt = f.result()
            if rc != 0:
                fallos.append((d.name, k, rc))
            print(f"[{lote}] {n}/{len(tareas)}  {d.name} semilla {k}  rc={rc}  {dt:.0f} s", flush=True)
    print(f"[{lote}] exec terminado en {(time.time() - t0) / 60:.1f} min; fallos: {fallos or 'ninguno'}")

    filas = evaluar_lote(lote)
    for f in filas:
        print(f"  juego {f['juego']:2d}: válido={f['valido']} err_rel={f['err_rel']} subida sim/med="
              f"{f['subida_sim']}/{f['subida_med']} percola en pulsos {f['pulsos_percolacion']}")
    return filas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lote")
    ap.add_argument("juegos_json")
    ap.add_argument("--semillas", type=int, default=N_SEMILLAS)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    a = ap.parse_args()
    lanzar_lote(a.lote, json.loads(Path(a.juegos_json).read_text()), a.semillas, a.seed_base)
