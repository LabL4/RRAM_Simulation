"""Sección 2 del ajuste del SET: reproducir la curva medida después de percolar (PLAN_SECCION2.md).

- Manda la corriente del último pulso: I_on(50) = 2.87 mA. La forma se compara después.
- Vacantes iniciales en una franja central (±franja filas, densidad_franja) de una banda más ancha.
- Solo semillas cuyo estado inicial no contiene un filamento, en ningún juego del plan.
- El usuario elige el valor de cada paso antes de definir el siguiente.

Uso:
    python Ajuste_set/refinamiento.py                # lanza los lotes que falten
    python Ajuste_set/refinamiento.py --listar
"""

from __future__ import annotations

import argparse
import itertools
import time

from comun import DIR_LOTES
from lanzador import lanzar_lote

#: Semillas sin filamento inicial en todos los anchos y densidades del plan (y sin franja).
#: Los lotes ref_sigma_0 y ref_franja usaron 1079 en lugar de 1089; con ±24 al 55 % la 1079 empieza con filamento.
SEMILLAS = [1014, 1021, 1035, 1040, 1077, 1089]

BASE_REF = {
    "generation_energy": 1.05,
    "gamma": 7.0,
    "grosor": 30,
    "sigma_0": 1.57e7,          # elegido por el usuario tras el paso 1
    "franja": 24,                # elegido por el usuario tras el paso 2a
    "densidad_franja": 0.60,
    "factor_generar_calor": 6e-5,
    "conductividad_termica_CF": 20.0,
    "conductividad_termica_electrodo": 50.0,
    "r_termica_no_percola": 10000.0,
}

#: Desde el 10 de diciembre de 2026, electrodo fijo a 300 K (decisión del usuario, solo en el ajuste): con el modelo
#: por defecto el electrodo se calienta durante el pulso y la corriente baja; en la medida sube. El filamento queda
#: casi frío, así que σ₀ se reajusta: 1.9e7 da 2.87 mA con la banda al 80 % (piloto).
BASE_FRIO = {**BASE_REF, "k_electrodo_enfriamiento": 0.0, "sigma_0": 1.9e7}

#: Semillas nuevas (no usadas en ningún ajuste) sin filamento inicial, para la comprobación final
SEMILLAS_COMPROBACION = [1098, 1105, 1132, 1137, 1139, 1148, 1166, 1168, 1174, 1176, 1187, 1192]
#: Las 100 primeras semillas desde la 2000 sin filamento inicial con ±24 filas al 60 % (77 de las 177 probadas lo tienen)
SEMILLAS_100 = [
    2000, 2003, 2004, 2005, 2006, 2007, 2008, 2010, 2011, 2012, 2013, 2014, 2016, 2018, 2019, 2020, 2022,
    2024, 2025, 2026, 2027, 2028, 2033, 2035, 2036, 2037, 2040, 2042, 2044, 2048, 2049, 2054, 2056, 2057,
    2059, 2060, 2061, 2063, 2065, 2066, 2068, 2069, 2070, 2073, 2074, 2076, 2078, 2080, 2083, 2086, 2088,
    2089, 2090, 2091, 2092, 2093, 2094, 2095, 2099, 2100, 2102, 2103, 2105, 2110, 2111, 2112, 2113, 2114,
    2115, 2118, 2119, 2120, 2121, 2122, 2124, 2125, 2126, 2129, 2131, 2133, 2134, 2135, 2142, 2144, 2146,
    2150, 2151, 2155, 2156, 2157, 2158, 2160, 2163, 2164, 2166, 2167, 2168, 2174, 2175, 2176,
]

# ── Sección 3: filamento más fino ──────────────────────────────────────────
#: Banda de ±15 filas y franja inicial de ±12 (elegido por el usuario). σ₀ sube en proporción a las filas de la
#: franja, 1.9e7 · 49/25, para conservar la corriente final.
BASE_FINO = {**BASE_FRIO, "generation_energy": 1.00, "gamma": 6.0, "grosor": 15, "franja": 12, "sigma_0": 3.72e7}
#: Densidad REAL de la franja → vacantes iniciales. El sorteo deja algunas fuera de la franja (unas 50), así que
#: hacen falta más que densidad × celdas. En la sección 2, el 60 % nominal de ±24 era un 58 % real.
TRAMPAS_FINO = {0.55: 593, 0.58: 627, 0.60: 650, 0.62: 672, 0.65: 707}
#: Sin filamento inicial en ninguna de esas densidades. Con 70 % lo tiene el 98 % de los sorteos: no se usa.
SEMILLAS_FINO = [3076, 3090, 3095, 3113, 3126, 3153]
#: (banda, franja, vacantes iniciales) del barrido de grosores: franja al 58 % real y cerca del 80 % de la banda
GROSORES_FINO = [(30, 24, 1177), (20, 16, 812), (15, 12, 629), (10, 8, 447), (6, 5, 310)]
SEMILLAS_GROSOR = [3004, 3005, 3006, 3009, 3015, 3016]     # sin filamento inicial en los cinco grosores
#: Las 100 primeras semillas desde la 4000 sin filamento inicial con ±12 filas al 58 % (9 de las 109 probadas lo tienen)
SEMILLAS_FINO_100 = [
    4000, 4001, 4002, 4003, 4004, 4006, 4007, 4008, 4009, 4010, 4011, 4012, 4014, 4015, 4016, 4017, 4018,
    4019, 4020, 4021, 4022, 4023, 4024, 4025, 4026, 4027, 4028, 4030, 4031, 4032, 4033, 4034, 4035, 4036,
    4037, 4038, 4039, 4041, 4042, 4043, 4044, 4045, 4046, 4047, 4048, 4049, 4050, 4051, 4052, 4053, 4054,
    4056, 4057, 4058, 4060, 4062, 4063, 4064, 4066, 4067, 4068, 4069, 4070, 4071, 4072, 4073, 4074, 4075,
    4076, 4077, 4078, 4079, 4080, 4081, 4082, 4083, 4084, 4085, 4086, 4087, 4088, 4089, 4090, 4091, 4092,
    4093, 4094, 4095, 4096, 4097, 4098, 4099, 4100, 4101, 4102, 4103, 4104, 4105, 4107, 4108,
]

SEMILLAS_LOTE = {"ref_comprobacion": SEMILLAS_COMPROBACION, "ref_final_100": SEMILLAS_100,
                 "ref_fino_densidad": SEMILLAS_FINO, "ref_mapa_Ea_gamma_fino": SEMILLAS_FINO,
                 "ref_fino_final_100": SEMILLAS_FINO_100,
                 "ref_fino_ritmo_densidad": SEMILLAS_FINO,
                 "ref_fino_k_CF": SEMILLAS_FINO, "ref_fino_grosor": SEMILLAS_GROSOR}

LOTES = {
    # Paso 1: corriente final
    "ref_sigma_0": [{**BASE_REF, "franja": 21, "sigma_0": s} for s in (1.5e7, 1.55e7, 1.6e7, 1.65e7, 1.7e7, 1.8e7)],
    # Paso 2a: ancho de la franja. ±30 = sin franja: vacantes en toda la banda, al 35 % como en la sección 1
    "ref_franja": [{**BASE_REF, "franja": f} for f in (15, 18, 21, 24, 27)]
                  + [{**BASE_REF, "franja": 30, "densidad_franja": 0.35}],
    # Paso 2b: densidad de la franja
    "ref_densidad": [{**BASE_REF, "densidad_franja": d} for d in (0.45, 0.50, 0.55, 0.60)],
    # Paso 3: mapa conjunto. Las parejas equivalentes de la sección 1 caen en diagonal
    "ref_mapa_Ea_gamma": [{**BASE_REF, "generation_energy": ea, "gamma": g}
                          for ea, g in itertools.product((0.975, 1.00, 1.025, 1.05), (4.0, 5.0, 6.0, 7.0, 8.0))],
    # Diagnóstico de la bajada dentro del pulso, sobre la mejor pareja con el modelo térmico por defecto
    "ref_diagnostico": [dict(BASE_REF), {**BASE_REF, "alpha_T": 0.0}, {**BASE_REF, "k_electrodo_enfriamiento": 0.0}],
    # Paso 3 repetido con el electrodo fijo
    "ref_mapa_Ea_gamma_frio": [{**BASE_FRIO, "generation_energy": ea, "gamma": g}
                               for ea, g in itertools.product((0.975, 1.00, 1.025, 1.05), (5.0, 6.0, 7.0, 8.0))],
    # Paso 5: la mejor pareja con semillas nuevas
    "ref_comprobacion": [{**BASE_FRIO, "generation_energy": 1.00, "gamma": 6.0}],
    # La misma configuración con 100 semillas, tantas como ciclos medidos
    "ref_final_100": [{**BASE_FRIO, "generation_energy": 1.00, "gamma": 6.0}],
    # Sección 3, paso 1: densidad de la franja en el filamento fino
    "ref_fino_densidad": [{**BASE_FINO, "densidad_franja": d, "num_trampas": n} for d, n in TRAMPAS_FINO.items()],
    # Sección 3, paso 2: mapa conjunto con la densidad elegida por el usuario (58 % real)
    "ref_mapa_Ea_gamma_fino": [{**BASE_FINO, "densidad_franja": 0.58, "num_trampas": TRAMPAS_FINO[0.58],
                                "generation_energy": ea, "gamma": g}
                               for ea, g in itertools.product((0.975, 1.00, 1.025, 1.05), (5.0, 6.0, 7.0, 8.0))],
    # Sección 3, paso 4: la pareja elegida por el usuario con 100 semillas nuevas
    "ref_fino_final_100": [{**BASE_FINO, "densidad_franja": 0.58, "num_trampas": TRAMPAS_FINO[0.58],
                            "generation_energy": 1.025, "gamma": 7.0}],
    # Sección 3, mejora: σ₀ mayor, crecimiento más lento (menos γ con E_a = 1.05, el máximo) y más densidad.
    # σ₀ solo escala la curva (el filamento apenas se calienta): la mejor de cada juego se calcula después.
    "ref_fino_ritmo_densidad": [{**BASE_FINO, "sigma_0": 3.9e7, "generation_energy": 1.05, "gamma": g,
                                 "densidad_franja": d, "num_trampas": TRAMPAS_FINO[d]}
                                for d, g in itertools.product((0.60, 0.62, 0.65), (7.0, 7.25, 7.5, 7.75))],
    # Sección 3, mejora: menos conductividad térmica en el filamento, para que se caliente al subir la corriente
    "ref_fino_k_CF": [{**BASE_FINO, "generation_energy": 1.025, "gamma": g, "conductividad_termica_CF": k,
                       "densidad_franja": d, "num_trampas": TRAMPAS_FINO[d]}
                      for k, d, g in itertools.product((5.0, 10.0), (0.58, 0.60), (6.0, 6.25, 6.5, 6.75))],
    # Sección 3, barrido de grosores previo (E_a y γ de la sección 2; σ₀ según las filas de la franja)
    "ref_fino_grosor": [{**BASE_FRIO, "generation_energy": 1.00, "gamma": 6.0, "grosor": g, "franja": f,
                         "densidad_franja": 0.58, "num_trampas": n, "sigma_0": 1.9e7 * 49 / (2 * f + 1)}
                        for g, f, n in GROSORES_FINO],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lotes", nargs="*", help="lotes a lanzar (por defecto, todos los que falten)")
    ap.add_argument("--listar", action="store_true")
    a = ap.parse_args()
    elegidos = a.lotes or list(LOTES)
    for n in elegidos:
        if n not in LOTES:
            raise SystemExit(f"Lote desconocido: {n}. Opciones: {list(LOTES)}")
    if a.listar:
        for n in elegidos:
            for i, j in enumerate(LOTES[n]):
                print(f"{n} juego_{i:02d}: {j}")
        return
    t0 = time.time()
    for n in elegidos:
        if (DIR_LOTES / n).exists():
            print(f"[{n}] ya existe: se salta")
            continue
        lanzar_lote(n, LOTES[n], semillas=SEMILLAS_LOTE.get(n, SEMILLAS))
    print(f"Refinamiento terminado en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
