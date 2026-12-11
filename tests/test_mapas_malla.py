"""Funciones de malla de Representate (estado con filamento, probabilidad, temperatura).

Uso:  PYTHONPATH=. python tests/test_mapas_malla.py
"""
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from RRAM import Representate as rp  # noqa: E402

rp.configurar_latex(False)
ESTADO = np.zeros((12, 6), dtype=np.int8)
ESTADO[5] = 1            # fila que percola
ESTADO[7, 2] = 1         # vacante suelta
FILAMENTO = np.zeros_like(ESTADO)
FILAMENTO[5] = 1
VACIO = np.array([])     # lo que guarda el simulador cuando no hay matriz


def test_temperatura_escalar_fvm_y_malla():
    assert (rp.mapa_temperatura_malla(np.float32(310.0), (12, 6)) == 310.0).all()
    T = np.tile(np.arange(8.0), (12, 1))
    assert np.array_equal(rp.mapa_temperatura_malla(T, (12, 6)), T[:, 1:-1])
    assert np.array_equal(rp.mapa_temperatura_malla(T[:, :6], (12, 6)), T[:, :6])
    try:
        rp.mapa_temperatura_malla(np.zeros((3, 3)), (12, 6))
    except ValueError:
        return
    raise AssertionError("una forma distinta de la malla debe dar ValueError")


def test_estado_distingue_filamento():
    fig, ax = plt.subplots()
    datos = np.asarray(rp.dibujar_estado_filamento(ax, ESTADO, FILAMENTO, banda=(4, 6), filas_visibles=(2, 8)).get_array())
    assert (datos[5] == 2).all() and datos[7, 2] == 1 and datos.sum() == 13
    assert np.allclose(ax.get_ylim(), (0.5, 2.25))     # filas 2 a 8, ambas incluidas, de 0.25 nm
    sin = np.asarray(rp.dibujar_estado_filamento(ax, ESTADO, VACIO).get_array())
    assert sin.max() == 1
    plt.close(fig)


def test_figuras_se_guardan():
    P = np.where(ESTADO == 0, 1e-5, 0.0)
    P[:4] = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d) / "sub"
        rp.RepresentateEstadoFilamento(ESTADO, FILAMENTO, 0.5, str(d / "e.png"), dpi=50)
        rp.RepresentateProbabilidad(P, ESTADO, 0.5, str(d / "p.png"), FILAMENTO, dpi=50)
        rp.RepresentateProbabilidad(VACIO, ESTADO, 0.5, str(d / "p0.png"), dpi=50)
        rp.RepresentateTemperatura(np.full((12, 8), 320.0), ESTADO, 0.5, str(d / "t.png"), FILAMENTO, dpi=50)
        rp.RepresentateTemperatura(300.0, ESTADO, 0.5, str(d / "t0.png"), VACIO, dpi=50)
        assert len(list(d.glob("*.png"))) == 5


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("ok  ", nombre)
    print("Todo OK")
