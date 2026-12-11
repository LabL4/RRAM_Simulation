"""Crea el objetivo del ajuste: media punto a punto de la etapa SET medida a 0.5 V y 1000 µs.

Solo se usan los ciclos cuyo reset es V_RESET (−0.5 V, campaña 1: meas_0..97);
de cada ciclo se toma únicamente la parte de set.

Uso:  python Ajuste_set/crear_objetivo.py
Salida: Ajuste_set/objetivo_set_0p5V_1000us.npz  (t, V, I_media, I_sd, n_ciclos)
"""

import pickle

import numpy as np
import pandas as pd

from comun import DIR_MEDIDAS, OBJETIVO_NPZ, RAMP_US, V_RESET, V_SET


def main():
    idx = pd.read_csv(DIR_MEDIDAS / "indice_medidas.csv")
    sel = idx[
        np.isclose(idx.v_set, V_SET)
        & np.isclose(idx.v_reset, V_RESET)
        & np.isclose(idx.ramp_us, RAMP_US)
    ]
    if sel.empty:
        raise ValueError(
            f"No hay medidas con V_set={V_SET} V, V_reset={V_RESET} V y periodo {RAMP_US} µs"
        )

    ciclos = []
    for ruta in sel.ruta:
        with open(DIR_MEDIDAS / ruta, "rb") as fh:
            datos = pickle.load(fh)["set"]["data"]
        ciclos.append([[x["time"], x["voltage"], x["current"]] for x in datos])
    n = min(len(c) for c in ciclos)
    A = np.array([c[:n] for c in ciclos], dtype=float)     # (ciclos, puntos, 3)

    t = A[0, :, 0]
    if not np.allclose(A[:, :, 0], t, atol=1e-9):
        raise ValueError("Los ciclos no comparten la malla temporal")
    np.savez(
        OBJETIVO_NPZ,
        t=t,
        V=A[:, :, 1].mean(axis=0),
        I_media=A[:, :, 2].mean(axis=0),
        I_sd=A[:, :, 2].std(axis=0),
        n_ciclos=len(ciclos),
    )
    print(f"{len(ciclos)} ciclos, {n} puntos → {OBJETIVO_NPZ}")


if __name__ == "__main__":
    main()
