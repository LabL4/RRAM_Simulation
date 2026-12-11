import difflib
import itertools
import logging
import os
from dataclasses import fields
from typing import Any, Dict, List, Optional

import pandas as pd

from .constants_simulation import SimulationConstants
from .parameters import SimulationParameters
from .voltage_controller import ProtocoloVoltaje

logger = logging.getLogger(__name__)


# ============================================================================
# PARÁMETROS MATERIALES (HfOx)
# ============================================================================
MATERIAL_DEFAULTS = {
    "cte_red": 0.25e-9,
    "permitividad_relativa_set": 299.977,
    "permitividad_relativa_reset": 399.998,
    "generation_energy": 1.04,
    "recombination_energy": 1.27,
    "pb_metal_insul_set": 0.0026,
    "pb_metal_insul_reset": 0.0307,
    "recom_enchancement_factor": 3e3,
    "long_decaimiento_concentracion": 1e-9,  # sin uso desde el realce g(t); se conserva en la configuración
    # Realce por permanencia en la recombinación: g(t) = 1 + (G - 1)·t/(t + τ_c), t = reloj de igual voltaje·dt.
    "realce_max_recombinacion": 1.5,  # G: realce máximo (g → G para t >> τ_c)
    "tau_c_recombinacion": 4e-4,  # τ_c [s]: con t = τ_c el realce va por la mitad
    # sigma(T) = sigma_0 / (1 + alpha_T * (T - T_0)).
    "sigma_0": 4.5e8,
    "alpha_T": 1.1e-3,
    # Espesor Delta z de la rama eléctrica/resistencia (R = rho/delta_z_r), independiente de atom_size (paso de red en el plano) y del Delta z del solver térmico. Por defecto igual a atom_size para reproducir exactamente el comportamiento histórico.
    "delta_z_r": 0.25e-9,
    "num_filamentos": 1,
    "grosor_filamento": [3],
    # None (defecto) → las trampas/vacantes iniciales se distribuyen con el
    # mismo grosor que grosor_filamento (comportamiento histórico). Si se fija
    # (p.ej. [10]), el sorteo de trampas en `init` usa ESE grosor en vez de
    # grosor_filamento, sin tocar la máscara de crecimiento ni el resto de la
    # física, que siguen usando grosor_filamento. Ver init_simulation.build_initial_states.
    "grosor_filamento_init": None,
}

# ============================================================================
# CONSTANTES FÍSICAS
# ============================================================================
PHYSICAL_CONSTANTS = {
    "vibration_frequency": 1e13,
    "gamma": 3.0,
    "gamma_drift": 10.0,
    "E_m": 0.6,
}

# ============================================================================
# PARÁMETROS ELÉCTRICOS
# ============================================================================
ELECTRICAL_DEFAULTS = {
    "I_0_set": 2.9806e-04,
    "I_0_reset": 7.2588e-04,
}

# ============================================================================
# PARÁMETROS TÉRMICOS
# ============================================================================
THERMAL_DEFAULTS = {
    "init_temp": 300.0,
    "r_termica_no_percola": 10000,
    "conductividad_termica_dielectrico": 0.49,
    "conductividad_termica_CF": 5.0,
    "conductividad_termica_aislante": 0.000001,
    "conductividad_termica_electrodo": 5.0,
    "Temperatura_electrodo": 300,
    "factor_generar_calor": 6e-5,  # 5.5e-5,
    "pendiente_temperatura": -28,  # -24.7,
    # Amortiguación de caídas bruscas de T (ver amortiguacion.amortiguar_enfriamiento):
    # donde T cae más que 'umbral_caida_temperatura' [K] respecto al paso anterior,
    # T = T_0 + (T_prev - T_0) * exp(-k * paso_temporal). k = 0 la desactiva.
    "k_amortiguacion_termica": 1000,  # [1/s]
    "umbral_caida_temperatura": 0.001,  # [K], > 0
    # Perfil de temperatura de los electrodos (ver amortiguacion.actualizar_temperatura_electrodo):
    # columna adyacente sin amortiguar en las filas centro ± grosor de cada filamento y
    # init_temp en el resto; las celdas que caen más que 'umbral_caida_electrodo' [K] se
    # enfrían con exp(-k * paso_temporal). k = 0 lo desactiva (electrodo fijo).
    "k_electrodo_enfriamiento": 2000,  # [1/s]
    "umbral_caida_electrodo": 0.001,  # [K], > 0
}


# ============================================================================
# PARÁMETROS GEOMÉTRICOS Y DE SIMULACIÓN
# ============================================================================
SIMULATION_DEFAULTS = {
    "device_size_x": 10e-9,  # 10e-9 Ancho entre electrodos, debe corresponder a los dispositivos medidos
    "device_size_y": 30e-9,
    "atom_size": 0.25e-9,  # Se deberia llamar tamaño de red
    "num_trampas": 100,
    # Paso temporal [s]. ENTRADA obligatoria. Cambiarlo altera la física
    "paso_temporal": 1e-6,
    # El voltaje NO tiene valores por defecto: cada simulación debe traer su
    # "protocolo_voltaje" (ver RRAM.voltage_controller.ProtocoloVoltaje).
    "densidad_vacantes": 4.0,  # vacantes / nm²
    "centros_filamento": None,
}

# ============================================================================
# PARÁMETROS SET / RESET
# ============================================================================
SET_RESET_DEFAULTS = {
    "ocupacion_max_pp_set": 0.99,
    # 0.0 → SP_set no genera vacantes. Subirlo (p. ej. 0.45) hace que SP_set siga generando hasta esa ocupación.
    "ocupacion_max_sp_set": 0.45,
    # Cada cuántos pasos se guarda el estado intermedio (matrices) en las cuatro etapas.
    "pasos_guardar_estado": 10,
    # True → además de la cadencia, se guarda el primer y el último paso de cada tramo (segmento) del
    # protocolo de voltaje: en un tren de pulsos, el inicio y el final de cada parte ON y OFF.
    "guardar_extremos_tramos": True,
    "factor_vecinos_pp_set": 1.0,
    "factor_libre_pp_set": 1.0,
    "factor_vecinos_sp_set": 1.0,
    "factor_libre_sp_set": 0.9,
    # Vecinos que cuentan en la generación de vacantes: "horizontal", "vertical" o "both".
    "neighbor_mode_pp_set": "both",
    "neighbor_mode_sp_set": "both",
    "voltaje_gen_oxigeno_pp_1": 0.3,
    "num_oxigenos_pp_reset_1": 7,  # 2
    "voltaje_gen_oxigeno_pp_2": 0.45,
    "num_oxigenos_pp_reset_2": 4,  # 10
    "voltaje_gen_oxigeno_sp": -0.2,
    "num_oxigenos_sp_reset": 5,
    # Máximo de iones de oxígeno simultáneos en el reset. None (defecto) → se usa 'vacantes_generadas_set' del estado del set. Si se fija, manda este valor (aviso en el log). Obligatorio si el reset arranca de un estado sin 'vacantes_generadas_set'.
    "max_oxigenos_reset": 150,
    # Velocidad de los iones de oxígeno [m/s] por encima de cada umbral de voltaje del RESET.
    "velocidad_iones_pp_1": 3e-07,
    "velocidad_iones_pp_2": 5.2e-07,
    "velocidad_iones_sp": 5.2e-07,
    # Divisor de gamma al formarse filamentos (1, 2 o 3+ filamentos en el dispositivo).
    "divisor_gamma_1_filamento": 1.0,
    "divisor_gamma_2_filamentos": 1.5,
    "divisor_gamma_n_filamentos": 1.2,
    # Δt de la probabilidad de generación del SET. True: tiempo efectivo acumulado (t_ef = n·dt mientras V no cambia; ver acumulador_tiempo). False: dt fijo en cada paso.
    "generacion_t_acumulado": True,
}

DEFAULT_PARAMS = {
    **MATERIAL_DEFAULTS,
    **PHYSICAL_CONSTANTS,
    **ELECTRICAL_DEFAULTS,
    **THERMAL_DEFAULTS,
    **SIMULATION_DEFAULTS,
    **SET_RESET_DEFAULTS,
}


# Una simulación del barrido: su id y sus parámetros (base + modificaciones). No confundir con
# init_simulation.SimulationConfig, la configuración ya cargada para ejecutar.
class CasoSimulacion:
    def __init__(self, sim_id: int):
        self.sim_id = sim_id
        # Solo copiamos los valores por defecto. NO calculamos nada derivado.
        self.params = DEFAULT_PARAMS.copy()

    def update(self, modifications: Dict[str, Any]):
        self.params.update(modifications)
        # Ya no llamamos a recalculate_derived porque NO existe.

    @classmethod
    def from_base(cls, sim_id: int, modifications: Optional[Dict[str, Any]] = None):
        instance = cls(sim_id)
        if modifications:
            instance.update(modifications)
        return instance


class ConfigManager:
    def __init__(self):
        self.simulations: List[CasoSimulacion] = []

    def add_config(self, config: CasoSimulacion):
        self.simulations.append(config)

    def add_zip(self, zip_params: Dict[str, List[Any]], fixed_params: Optional[Dict[str, Any]] = None):
        """
        Genera simulaciones emparejando los valores por posición (zip), no por producto cartesiano. Todas las listas deben tener la misma longitud.

        Args:
            zip_params: Diccionario de parámetros a emparejar por posición.
                Ej: {"grosor_filamento": [[15,15],[15,10]], "num_trampas": [197, 100]}
            fixed_params: Parámetros fijos adicionales aplicados a todas las sims.
                Ej: {"device_size_y": 15e-9}

        Raises:
            ValueError: Si las listas no tienen la misma longitud.
        """
        longitudes = {k: len(v) for k, v in zip_params.items()}
        if len(set(longitudes.values())) > 1:
            raise ValueError(
                f"Todas las listas en zip_params deben tener la misma longitud. Longitudes encontradas: {longitudes}"
            )

        keys = list(zip_params.keys())
        casos_totales = 0

        for valores in zip(*zip_params.values()):
            mods = dict(zip(keys, valores))
            if fixed_params:
                mods.update(fixed_params)
            sim_id = len(self.simulations)
            self.simulations.append(CasoSimulacion.from_base(sim_id, mods))
            casos_totales += 1

        logger.info(f"-> Generadas {casos_totales} combinaciones por zip.")

    def add_sweep(self, sweep_params: Dict[str, List[Any]]):
        # ... (Este método se queda igual) ...
        keys = list(sweep_params.keys())
        values = list(sweep_params.values())
        casos_totales = 0
        for combinacion in itertools.product(*values):
            mods = dict(zip(keys, combinacion))
            sim_id = len(self.simulations)
            self.simulations.append(CasoSimulacion.from_base(sim_id, mods))
            casos_totales += 1
        logger.info(f"-> Generadas {casos_totales} combinaciones.")

    def export_to_init_data(self, output_dir: str = "Init_data"):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # === LIMPIEZA: SOLO EXPORTAMOS LOS INPUTS ===
        # Quitamos x_size, y_size, etc. porque se calcularán solos al cargar.
        # Una columna por campo de entrada del dataclass (la semilla se fija por CLI, no va al CSV).
        cols_params = [f.name for f in fields(SimulationParameters) if f.init and f.name != "seed"]

        # Quitamos conductividades calculadas y diccionarios complejos
        cols_ctes = [f.name for f in fields(SimulationConstants)]

        # Una clave que no es de ninguna columna no llegaría al CSV: se exportaría el valor por
        # defecto sin avisar (p. ej. una errata en un barrido). Se rechaza aquí.
        admitidas = set(cols_params) | set(cols_ctes) | set(DEFAULT_PARAMS) | {"protocolo_voltaje"}
        for sim in self.simulations:
            for clave in sim.params:
                if clave not in admitidas:
                    parecidas = difflib.get_close_matches(str(clave), admitidas, n=1)
                    sugerencia = f" ¿Querías decir {parecidas[0]!r}?" if parecidas else ""
                    raise ValueError(f"sim {sim.sim_id}: parámetro desconocido {clave!r}.{sugerencia}")

        # Protocolo de voltaje: obligatorio, validado aquí (una errata falla en el
        # notebook y no a mitad de simulación) y exportado a su propio CSV.
        protocolos = []
        for sim in self.simulations:
            if "protocolo_voltaje" not in sim.params:
                raise ValueError(
                    f"sim {sim.sim_id}: falta 'protocolo_voltaje'. Cada simulación debe definir su voltaje "
                    f"(ver RRAM.voltage_controller.ProtocoloVoltaje)."
                )
            try:
                protocolos.append(ProtocoloVoltaje.desde_config(sim.params["protocolo_voltaje"]))
            except ValueError as e:
                raise ValueError(f"sim {sim.sim_id}: protocolo_voltaje inválido: {e}") from e

        data_params = [{col: sim.params[col] for col in cols_params} for sim in self.simulations]
        data_ctes = [{col: sim.params[col] for col in cols_ctes} for sim in self.simulations]

        # Se construyen los mismos objetos que cargará la simulación: sus validaciones
        # (modos de vecinos, umbrales, tipos...) saltan aquí y no al ejecutar.
        for sim, fila_params, fila_ctes in zip(self.simulations, data_params, data_ctes):
            try:
                SimulationParameters.from_dict(fila_params)
                SimulationConstants.from_dict(fila_ctes)
            except (ValueError, TypeError) as e:
                raise ValueError(f"sim {sim.sim_id}: configuración inválida: {e}") from e

        df_params = pd.DataFrame(data_params)
        df_ctes = pd.DataFrame(data_ctes)

        df_params.to_csv(os.path.join(output_dir, "simulation_parameters.csv"), index=False)
        df_ctes.to_csv(os.path.join(output_dir, "simulation_constants.csv"), index=False)
        pd.DataFrame({"protocolo_voltaje": [p.a_texto() for p in protocolos]}).to_csv(
            os.path.join(output_dir, "simulation_voltage.csv"), index=False
        )

        # Resumen del voltaje de cada simulación: hace visible un salto o una errata
        # aunque no se llame a voltage_controller.previsualizar().
        for sim, p in zip(self.simulations, protocolos):
            print(f"--- sim {sim.sim_id}: protocolo de voltaje ---")
            print(p.resumen())

        logger.info(f"✅ Exportados parámetros y constantes ({len(self.simulations)} casos) a {output_dir}/")
