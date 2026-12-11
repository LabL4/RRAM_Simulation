"""Ocupación de la banda y fracción de backbone al final de la parte ON de cada pulso.

Lee los estados intermedios (Estado_pp_set_sim_N_paso_P.npz) de cada semilla en el último paso con
tensión de cada pulso (comun.paso_fin_on: 499, 1499...; lo guarda `guardar_extremos_tramos`) y calcula:

- ocupación: fracción de celdas de la banda (filas centro ± grosor) ocupadas por vacantes;
- fracción de backbone: celdas del filamento actual (backbone) / celdas que habría dejado la poda
  anterior (solo ramas muertas) sobre ese mismo estado. 1 = la poda a backbone no quita nada.
  NaN si el estado no percola.

Escribe Ajuste_set/lotes/<lote>/ocupacion.npz con:
    j{i}_s{k}            fracción ocupada por pulso (50 valores; NaN si falta el estado)
    j{i}_s{k}_backbone   fracción de backbone por pulso (50 valores)
    j{i}_celdas          nº de celdas de la banda

Uso:  python Ajuste_set/ocupacion_banda.py [lote ...]     (por defecto, todos los sens_*)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from comun import DIR_LOTES, N_COLUMNAS, N_PULSOS, RAIZ_REPO, paso_fin_on

sys.path.insert(0, str(RAIZ_REPO))
from RRAM.topologia_filamentos import _backbone, _componentes_entre_electrodos, _podar_ramas_muertas  # noqa: E402


def fraccion_backbone(estado: np.ndarray) -> float:
    """Celdas del backbone / celdas que conserva la poda de ramas muertas. NaN si no percola."""
    validas = _componentes_entre_electrodos(np.asarray(estado) >= 1)
    if not validas.any():
        return np.nan
    return float(_backbone(validas).sum() / _podar_ramas_muertas(validas).sum())


def medir_semilla(dir_sim: Path, n_save: int) -> tuple[np.ndarray, np.ndarray, int] | None:
    """(ocupación, fracción de backbone, celdas de la banda) de una semilla; None si no hay metadata."""
    f_meta = dir_sim / f"sim_metadata_{n_save}.json"
    if not f_meta.exists():
        return None
    meta = json.loads(f_meta.read_text())
    centro = int(meta["centros_calculados"][0])
    g = int(np.ravel(meta["ctes_dict"]["grosor_filamento"])[0])
    filas = slice(centro - g, centro + g + 1)
    celdas = (2 * g + 1) * N_COLUMNAS
    occ, bb = np.full(N_PULSOS, np.nan), np.full(N_PULSOS, np.nan)
    for k in range(N_PULSOS):
        f = dir_sim / "set" / f"Estado_pp_set_sim_{n_save}_paso_{paso_fin_on(k + 1)}.npz"
        if f.exists():
            with np.load(f) as d:
                estado = d["actual_state"]
            occ[k] = estado[filas].sum() / celdas
            bb[k] = fraccion_backbone(estado)
    return occ, bb, celdas


def procesar_lote(dir_lote: Path) -> None:
    cfg = json.loads((dir_lote / "lote.json").read_text())
    out, faltan = {}, 0
    for i in range(len(cfg["juegos"])):
        for k in range(cfg["n_semillas"]):
            r = medir_semilla(dir_lote / f"juego_{i:02d}" / "Results" / f"simulation_{k + 1}", k + 1)
            if r is None:
                faltan += N_PULSOS
                continue
            out[f"j{i}_s{k}"], out[f"j{i}_s{k}_backbone"], out[f"j{i}_celdas"] = r
            faltan += int(np.isnan(r[0]).sum())
    np.savez(dir_lote / "ocupacion.npz", **out)
    print(f"[{dir_lote.name}] ocupación guardada ({len(cfg['juegos'])} juegos; estados que faltan: {faltan})")


def main():
    nombres = sys.argv[1:] or sorted(p.name for p in DIR_LOTES.glob("sens_*") if (p / "lote.json").exists())
    for n in nombres:
        procesar_lote(DIR_LOTES / n)


if __name__ == "__main__":
    main()
