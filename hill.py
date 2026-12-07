"""
hill.py — Funciones de Hill para la dinámica regulatoria.

Traducción directa de 1_funciones_hill.jl al ecosistema NumPy.
Todas las funciones son escalares y sin estado.
"""

import numpy as np


def activacion(s: float, k: float, n: float) -> float:
    """
    Función de activación de Hill.
    H_act(s) = (s/k)^n / (1 + (s/k)^n)
    """
    if k == 0 or s < 0:
        return 0.0
    try:
        sus = s / k
        return (sus ** n) / (1.0 + sus ** n)
    except (ZeroDivisionError, OverflowError):
        return 0.0


def inhibicion(s: float, k: float, n: float) -> float:
    """
    Función de inhibición de Hill.
    H_inh(s) = 1 / (1 + (s/k)^n)
    """
    if k == 0 or s < 0:
        return 0.0
    try:
        sus = s / k
        return 1.0 / (1.0 + sus ** n)
    except (ZeroDivisionError, OverflowError):
        return 0.0


def degradacion(x: float, b: float) -> float:
    """Degradación lineal: b * x"""
    return x * b


def inhibicion_con_cero(
    delta: float,
    ka: float, nsa: float,
    ga0: float, ga1: float,
    kb: float, sa0: float,
    ab: float, nab: float
) -> float:
    """
    Inhibición compuesta que incluye el término de producción basal ga0.
    Implementa el motivo IFFL con autorregulación.

    H_inh_0 = 1 / (1 + ((ga0 + ga1 * act(delta, sa0, nsa)) / ka / ab)^nab)
    """
    if sa0 == 0:
        return 0.0
    try:
        act_delta = (delta / sa0) ** nsa / (1.0 + (delta / sa0) ** nsa)
        g_eff = (ga0 + ga1 * act_delta) / ka
        return 1.0 / (1.0 + (g_eff / ab) ** nab)
    except (ZeroDivisionError, OverflowError):
        return 0.0
