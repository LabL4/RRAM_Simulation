"""Constantes físicas inmutables de la simulación RRAM."""

import ast
import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Union, get_type_hints

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SimulationConstants:
    vibration_frequency: float
    cte_red: float
    permitividad_relativa_set: float
    permitividad_relativa_reset: float
    generation_energy: float
    recombination_energy: float
    pb_metal_insul_set: float
    pb_metal_insul_reset: float
    recom_enchancement_factor: float
    long_decaimiento_concentracion: float
    # Conductividad eléctrica del filamento dependiente de la temperatura:
    #     sigma(T) = sigma_0 / (1 + alpha_T * (T - T_0))
    # con T_0 = params.init_temp. Equivale a R(T) = R_ref * (1 + alpha_T * (T - T_0)),
    # donde R_ref = 1 / (sigma_0 * delta_z_r) es la resistencia de celda a T_0.
    sigma_0: float  # Conductividad de referencia a T_0 [S/m]
    alpha_T: float  # Coeficiente térmico de resistencia (TCR) [1/K]
    # Espesor fuera de plano (Delta z) de la rama eléctrica/resistencia: R = rho/delta_z_r
    # y el volumen de celda que usa calculate_heat_source es atom_size**2 * delta_z_r.
    # Independiente del espesor que asuma el solver termico (Delta z_T), que no lo usa.
    delta_z_r: float  # Espesor Delta z de la resistencia [m]
    num_filamentos: int
    # grosor "oficial": define la máscara que limita DÓNDE se generan vacantes
    # NUEVAS durante el crecimiento (PP_set) y se usa en logging/metadata.
    grosor_filamento: Union[int, List[int]]
    gamma: float
    gamma_drift: float
    E_m: float
    I_0_set: float
    I_0_reset: float
    r_termica_no_percola: float
    conductividad_termica_dielectrico: float
    conductividad_termica_CF: float
    conductividad_termica_aislante: float
    conductividad_termica_electrodo: float
    Temperatura_electrodo: float
    factor_generar_calor: float
    pendiente_temperatura: float
    ocupacion_max_pp_set: float
    ocupacion_max_sp_set: float
    # Cada cuántos pasos se guarda el estado intermedio (matrices) en las cuatro etapas.
    pasos_guardar_estado: int
    factor_vecinos_pp_set: float
    factor_libre_pp_set: float
    factor_vecinos_sp_set: float
    factor_libre_sp_set: float
    voltaje_gen_oxigeno_pp_1: float
    num_oxigenos_pp_reset_1: int
    voltaje_gen_oxigeno_pp_2: float
    num_oxigenos_pp_reset_2: int
    voltaje_gen_oxigeno_sp: float
    num_oxigenos_sp_reset: int
    centros_filamento: Optional[List[int]] = None  # ← nuevo
    # grosor usado SOLO para ponderar el sorteo de trampas iniciales (init).
    # None (defecto) → se usa grosor_filamento (comportamiento histórico: un
    # único grosor para todo). Si se especifica, las vacantes/trampas iniciales
    # se distribuyen como si el filamento tuviera este grosor, mientras que
    # grosor_filamento sigue mandando en la máscara de generación durante el
    # crecimiento y en el resto de la física/metadata.
    grosor_filamento_init: Optional[Any] = None
    # Amortiguación de caídas bruscas de temperatura (amortiguacion.amortiguar_enfriamiento).
    # k = 0 (defecto) la desactiva; los CSV antiguos sin estas columnas siguen cargando.
    k_amortiguacion_termica: float = 0.0
    umbral_caida_temperatura: float = 10.0
    # Perfil de temperatura de los electrodos (amortiguacion.actualizar_temperatura_electrodo).
    # k = 0 (defecto) lo desactiva: el electrodo se queda fijo en Temperatura_electrodo.
    # Con k > 0, las celdas del perfil que caen más que umbral_caida_electrodo [K] se
    # enfrían con exp(-k * paso_temporal).
    k_electrodo_enfriamiento: float = 0.0
    umbral_caida_electrodo: float = 0.1
    # Qué vecinos cuentan en la lógica de generación de vacantes (factor_vecinos_* / factor_libre_*):
    # "horizontal", "vertical" o "both" (los 4 vecinos directos). Uno por fase de SET.
    neighbor_mode_pp_set: str = "both"
    neighbor_mode_sp_set: str = "both"
    # Máximo de iones de oxígeno simultáneos en el reset (ver Recombination.resolver_limite_oxigenos).
    # None (defecto) → se usa 'vacantes_generadas_set' del estado del set.
    max_oxigenos_reset: Optional[int] = None
    # Realce por permanencia en la recombinación (Recombination.Prob_Recombination):
    # g(t) = 1 + (G - 1)·t/(t + τ_c), con t = reloj de igual voltaje del ion · paso_temporal.
    # Con defecto para que los CSV antiguos sin estas columnas sigan cargando.
    realce_max_recombinacion: float = 1.5  # G
    tau_c_recombinacion: float = 4e-4  # τ_c [s]
    # Velocidad de los iones de oxígeno [m/s] cuando el voltaje del RESET supera cada umbral
    # voltaje_gen_oxigeno_pp_1, voltaje_gen_oxigeno_pp_2 y voltaje_gen_oxigeno_sp.
    velocidad_iones_pp_1: float = 3e-07
    velocidad_iones_pp_2: float = 5.2e-07
    velocidad_iones_sp: float = 5.2e-07
    # Divisor de gamma al formarse filamentos, según cuántos filamentos tenga el dispositivo:
    # uno (al formarse), dos (a cada uno de los dos) y tres o más (a cada nuevo filamento).
    divisor_gamma_1_filamento: float = 1.0
    divisor_gamma_2_filamentos: float = 1.5
    divisor_gamma_n_filamentos: float = 1.2
    # Δt de la probabilidad de generación del SET (PP_set y SP_set):
    # True (defecto) → tiempo efectivo acumulado t_ef = n·dt (AcumuladorTiempo); False → paso_temporal fijo.
    generacion_t_acumulado: bool = True
    # True → se guarda también el primer y el último paso de cada tramo del protocolo de voltaje.
    guardar_extremos_tramos: bool = True

    def __post_init__(self):
        from .Generation import NEIGHBOR_MODES

        for clave in ("neighbor_mode_pp_set", "neighbor_mode_sp_set"):
            if getattr(self, clave) not in NEIGHBOR_MODES:
                raise ValueError(f"{clave} debe ser uno de {NEIGHBOR_MODES}, recibido {getattr(self, clave)!r}")
        if not isinstance(self.guardar_extremos_tramos, bool):
            raise ValueError(f"guardar_extremos_tramos debe ser True o False, recibido {self.guardar_extremos_tramos!r}")
        if not isinstance(self.generacion_t_acumulado, bool):
            raise ValueError(f"generacion_t_acumulado debe ser True o False, recibido {self.generacion_t_acumulado!r}")
        for clave in ("umbral_caida_temperatura", "umbral_caida_electrodo"):
            if not getattr(self, clave) > 0:
                raise ValueError(f"{clave} debe ser > 0, recibido {getattr(self, clave)!r}")
        # Los dos umbrales de PP_reset se distinguen por su |V|: iguales, uno de los dos se perdería
        if abs(float(self.voltaje_gen_oxigeno_pp_1)) == abs(float(self.voltaje_gen_oxigeno_pp_2)):
            raise ValueError(
                f"voltaje_gen_oxigeno_pp_1 y voltaje_gen_oxigeno_pp_2 no pueden tener el mismo valor absoluto "
                f"({self.voltaje_gen_oxigeno_pp_1!r} y {self.voltaje_gen_oxigeno_pp_2!r})."
            )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConstants":
        """
        Crea una instancia desde un diccionario, parseando strings que contienen listas.
        Respeta los tipos definidos en el dataclass.

        Args:
            data: Diccionario con los valores de las constantes.
                Los valores pueden ser strings con formato de lista "[1,2,3]".

        Returns:
            Instancia de SimulationConstants con valores parseados.
        """

        # Obtener los tipos definidos en el dataclass
        type_hints = get_type_hints(cls)
        parsed_data = {}

        for key, value in data.items():
            if key not in type_hints:
                # Clave desconocida (p.ej. columna de un CSV antiguo, como la
                # extinta compliance_voltage): se ignora en vez de reventar el
                # constructor del dataclass con un TypeError.
                continue

            expected_type = type_hints[key]

            if isinstance(value, str):
                value_stripped = value.strip()

                # Celda vacía o "None" del CSV → None (campos opcionales como
                # centros_filamento sin valor).
                if value_stripped in ("", "None", "none", "nan"):
                    parsed_data[key] = None
                    continue

                # Detectar si el string representa una lista
                if value_stripped.startswith("[") and value_stripped.endswith("]"):
                    try:
                        parsed_data[key] = ast.literal_eval(value_stripped)
                    except (ValueError, SyntaxError):
                        parsed_data[key] = value
                else:
                    # Convertir según el tipo esperado
                    try:
                        # Manejar Union types (extraer el tipo base)
                        if hasattr(expected_type, "__origin__"):
                            # Para Union[int, List[int]], tomar int como base
                            base_types = expected_type.__args__
                            # Filtrar tipos que no sean List
                            non_list_types = [
                                t for t in base_types if not (hasattr(t, "__origin__") and t.__origin__ is list)
                            ]
                            if non_list_types:
                                expected_type = non_list_types[0]

                        if expected_type == bool:
                            if value_stripped.lower() in ("true", "1", "1.0"):
                                parsed_data[key] = True
                            elif value_stripped.lower() in ("false", "0", "0.0"):
                                parsed_data[key] = False
                            else:
                                raise ValueError(f"{key} debe ser True o False, recibido {value!r}")
                        elif expected_type == int:
                            parsed_data[key] = int(float(value))
                        elif expected_type == float:
                            parsed_data[key] = float(value)
                        else:
                            parsed_data[key] = value
                    except (ValueError, TypeError):
                        parsed_data[key] = value
            else:
                parsed_data[key] = value

        return cls(**parsed_data)

    @property
    def propiedades_termicas(self) -> dict:
        return {
            0: {"k": self.conductividad_termica_dielectrico},
            1: {"k": self.conductividad_termica_CF},
            2: {"k": self.conductividad_termica_aislante},
            3: {"k": self.conductividad_termica_electrodo},
        }

    def _actualizar(self, atributo: str, nuevo_valor: Any) -> "SimulationConstants":
        """
        Devuelve una copia con `atributo` cambiado y deja el cambio en el log.

        Todos los métodos update_* pasan por aquí, de modo que cualquier cambio de
        una constante durante la simulación queda registrado (valor anterior y
        nuevo), venga de donde venga.
        """
        logger.info(f"{atributo}: {getattr(self, atributo)} → {nuevo_valor}")
        return replace(self, **{atributo: nuevo_valor})

    def update_gamma(self, nuevo_valor_gamma: float):
        # gamma no tiene distinción de set/reset en los atributos originales,
        # por lo que este se queda igual, pero asegurándonos de que la variable exista.
        return self._actualizar("gamma", nuevo_valor_gamma)

    def update_I_0(self, nuevo_I_0: float, fase: str = "set"):
        """Actualiza la corriente de referencia I_0 dependiendo de la fase ('set' o 'reset')."""
        if fase not in ["set", "reset"]:
            raise ValueError("El parámetro 'fase' debe ser 'set' o 'reset'.")
        return self._actualizar(f"I_0_{fase}", nuevo_I_0)

    def update_pb_metal_insul(self, nuevo_pb_metal_insul: float, fase: str = "set"):
        """Actualiza la barrera de potencial dependiendo de la fase ('set' o 'reset')."""
        if fase not in ["set", "reset"]:
            raise ValueError("El parámetro 'fase' debe ser 'set' o 'reset'.")
        return self._actualizar(f"pb_metal_insul_{fase}", nuevo_pb_metal_insul)

    def update_permitividad_relativa(self, permitividad_relativa_nuevo: float, fase: str = "set"):
        """Actualiza la permitividad relativa dependiendo de la fase ('set' o 'reset')."""
        if fase not in ["set", "reset"]:
            raise ValueError("El parámetro 'fase' debe ser 'set' o 'reset'.")
        return self._actualizar(f"permitividad_relativa_{fase}", permitividad_relativa_nuevo)

    def update_generation_energy(self, nueva_energia: float):
        """Actualiza la energía de generación."""
        return self._actualizar("generation_energy", nueva_energia)

    def update_recombination_energy(self, nueva_energia: float):
        """Actualiza la energía de recombinación."""
        return self._actualizar("recombination_energy", nueva_energia)

    def update_temperatura_electrodo(self, nueva_Temperatura: float):
        """Actualiza la temperatura de los electrodos."""
        return self._actualizar("Temperatura_electrodo", nueva_Temperatura)

    def __repr__(self):
        # Crear lista de líneas con "nombre=valor" para cada atributo
        atributos = []
        # Usar vars(self) para incluir también campos calculados en __post_init__
        for nombre, valor in vars(self).items():
            atributos.append(f"   {nombre}={valor}")
        # Formatear en varias líneas
        return "Las constantes de la simulación son:\n" + ",\n".join(atributos) + "\n"
