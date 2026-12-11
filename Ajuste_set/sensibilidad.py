"""Estudio de sensibilidad de la curva I–t del SET a cada parámetro (sección 1 del informe; valores en ARRANQUE_DESDE_CERO.md, sección 2).

- Barridos de un solo parámetro alrededor de BASE (un lote por parámetro: sens_<nombre>).
- Mapa conjunto E_a × γ (lote sens_mapa_Ea_gamma).
Cada lote incluye su propio punto base: con semillas comunes debe dar lo mismo en todos.

Uso:
    python Ajuste_set/sensibilidad.py                 # todos los lotes que falten
    python Ajuste_set/sensibilidad.py sens_sigma_0    # solo los lotes indicados
    python Ajuste_set/sensibilidad.py --listar        # muestra los juegos sin lanzar
"""

from __future__ import annotations

import argparse
import itertools
import time

from comun import DIR_LOTES
from lanzador import lanzar_lote

#: Punto base (aprobado el 10 de diciembre de 2026). Todo lo que no aparece queda en su valor por defecto.
#: r_termica_no_percola no se barre; va aquí para que quede guardada en cada lote.
BASE = {
    "generation_energy": 1.00,
    "gamma": 9.0,
    "grosor": 30,
    "sigma_0": 1.5e7,
    "factor_generar_calor": 6e-5,
    "conductividad_termica_CF": 20.0,
    "conductividad_termica_electrodo": 50.0,
    "r_termica_no_percola": 10000.0,
}

#: Barridos de un solo parámetro (el resto en BASE). Objetivo: ver cómo afecta cada uno a la curva I–t.
BARRIDOS = {
    "generation_energy": [0.95, 0.97, 0.99, 1.00, 1.01, 1.03, 1.05],
    "gamma": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    "grosor": [6, 10, 15, 20, 25, 30],
    "sigma_0": [1e5, 1e6, 5e6, 1e7, 1.5e7, 2e7, 3e7, 5e7],
    "factor_generar_calor": [4e-5, 5e-5, 6e-5, 7e-5, 8e-5],
    "conductividad_termica_CF": [5.0, 7.5, 10.0, 15.0, 20.0],
    "conductividad_termica_electrodo": [25.0, 50.0, 75.0, 100.0],
}

#: Mapa conjunto E_a × γ (el resto en BASE).
MAPA_EA = [0.95, 0.975, 1.00, 1.025, 1.05]
MAPA_GAMMA = [6.0, 7.0, 8.0, 9.0, 10.0]


def lotes() -> dict[str, list[dict]]:
    """Nombre de lote → lista de juegos."""
    out = {}
    for nombre, valores in BARRIDOS.items():
        out[f"sens_{nombre}"] = [{**BASE, nombre: v} for v in valores]
    out["sens_mapa_Ea_gamma"] = [
        {**BASE, "generation_energy": ea, "gamma": g} for ea, g in itertools.product(MAPA_EA, MAPA_GAMMA)
    ]
    # Comprobación del plan: k_electrodo > k_CF en todos los juegos
    for nombre, juegos in out.items():
        for j in juegos:
            if not j["conductividad_termica_electrodo"] > j["conductividad_termica_CF"]:
                raise ValueError(f"{nombre}: k_electrodo <= k_CF en {j}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lotes", nargs="*", help="lotes a lanzar (por defecto, todos los que falten)")
    ap.add_argument("--listar", action="store_true")
    a = ap.parse_args()

    todos = lotes()
    elegidos = a.lotes or list(todos)
    for nombre in elegidos:
        if nombre not in todos:
            raise SystemExit(f"Lote desconocido: {nombre}. Opciones: {list(todos)}")

    if a.listar:
        for nombre in elegidos:
            print(f"{nombre}: {len(todos[nombre])} juegos")
            for i, j in enumerate(todos[nombre]):
                print(f"  juego_{i:02d}: {j}")
        return

    t0 = time.time()
    for nombre in elegidos:
        if (DIR_LOTES / nombre).exists():
            print(f"[{nombre}] ya existe: se salta")
            continue
        lanzar_lote(nombre, todos[nombre])
    print(f"Estudio terminado en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
