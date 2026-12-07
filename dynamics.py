"""
dynamics.py — Dinámica regulatoria del agente (Salmonella / IFFL + autorregulación).

El sistema tiene 2 variables dinámicas:
  - delta (δ): señal ambiental / inductor externo (parámetro de barrido)
  - x:         variable de estado interna (proteína / factor de virulencia)

La ecuación diferencial para x dado δ fijo es:
  dx/dt = f(δ, x; params)
        = gb0 + gb1 * act(δ, sb, nsb) * act(x, bb0, nbb) * inh_0(δ, ...) - kb * x

Los 14 parámetros están divididos en:
  - 12 fijos (contexto biológico c):
      sb, nsb, bb0, nbb, nsa, ga1, ka, ab, nab, gb1, kb, (gb0 o ga0 según experimento)
  - 2 libres (espacio de búsqueda):
      ga0  ∈ [0, 10]   producción basal del represor A
      sa0  ∈ [0, 500]  umbral de activación del represor A
"""

from typing import Callable, Dict
from hill import activacion, inhibicion_con_cero, degradacion


# ─────────────────────────────────────────────
# Parámetros base del experimento (punto ★)
# ─────────────────────────────────────────────
BASE_PARAMS: Dict[str, float] = {
    "sb":  50.0,
    "nsb":  8.0,
    "bb0": 116.0,
    "nbb":  8.0,
    "sa0": 200.0,   # ← LIBRE (eje y del mapa)
    "nsa":  3.0,
    "ga0":  3.0,    # ← LIBRE (eje x del mapa)
    "ga1": 20.0,
    "ka":   0.01,
    "ab":  750.0,
    "nab":  8.0,
    "gb0":  4.0,
    "gb1": 70.0,
    "kb":   0.07,
}

# Rangos normalizados para los 2 parámetros libres
PARAM_RANGES: Dict[str, tuple] = {
    "ga0": (0.0,  10.0),
    "sa0": (0.0, 500.0),
}

# Parámetros fijos (contexto c ∈ ℝ¹²)
FIXED_PARAMS = [k for k in BASE_PARAMS if k not in PARAM_RANGES]


def construir_dinamica(params: Dict[str, float]) -> Callable[[float, float], float]:
    """
    Dado un diccionario de parámetros, devuelve la función escalar f(δ, x).

    f(δ, x) = gb0 + gb1 · act(δ, sb, nsb) · act(x, bb0, nbb)
                  · inh_0(δ, ka, nsa, ga0, ga1, kb, sa0, ab, nab)
              − kb · x

    Args:
        params: diccionario con los 14 parámetros.

    Returns:
        Callable f(delta, x) -> float  (dx/dt)
    """
    gb0 = params["gb0"]
    gb1 = params["gb1"]
    sb  = params["sb"]
    nsb = params["nsb"]
    bb0 = params["bb0"]
    nbb = params["nbb"]
    kb  = params["kb"]
    ka  = params["ka"]
    nsa = params["nsa"]
    ga0 = params["ga0"]
    ga1 = params["ga1"]
    sa0 = params["sa0"]
    ab  = params["ab"]
    nab = params["nab"]

    def f(delta: float, x: float) -> float:
        produccion = (
            gb0
            + gb1
            * activacion(delta, sb, nsb)
            * activacion(x, bb0, nbb)
            * inhibicion_con_cero(delta, ka, nsa, ga0, ga1, kb, sa0, ab, nab)
        )
        return produccion - degradacion(x, kb)

    f.params = dict(params)   # permite al clasificador vectorizado usar la ruta rápida
    return f


def dinamica_vec(P: Dict, delta, x):
    """
    Versión vectorizada de f(δ, x) (misma fórmula que construir_dinamica).

    Fuente única de verdad del modelo para la ruta rápida: cada P[k] puede ser
    escalar o ndarray con forma broadcastable con delta y x. Replica la
    semántica escalar de hill.py: activación = 0 si s < 0 o k == 0;
    inhibición compuesta = 0 si sa0 == 0; términos no finitos → 0.0
    (el código escalar los obtiene vía OverflowError).
    """
    import numpy as np
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        def act(s, k, n):
            sus = np.where(s < 0, 0.0, s) / np.where(k == 0, 1.0, k)
            v = sus ** n / (1.0 + sus ** n)
            v = np.where(np.isfinite(v), v, 0.0)
            return np.where((k == 0) | (s < 0), 0.0, v)

        sa0 = P["sa0"]
        sa0_seguro = np.where(sa0 == 0, 1.0, sa0)
        d_sa = delta / sa0_seguro
        act_delta = d_sa ** P["nsa"] / (1.0 + d_sa ** P["nsa"])
        g_eff = (P["ga0"] + P["ga1"] * act_delta) / P["ka"]
        inh = 1.0 / (1.0 + (g_eff / P["ab"]) ** P["nab"])
        inh = np.where(np.isfinite(inh) & (sa0 != 0), inh, 0.0)

        prod = (P["gb0"]
                + P["gb1"] * act(delta, P["sb"], P["nsb"])
                * act(x, P["bb0"], P["nbb"]) * inh)
        return prod - x * P["kb"]


def normalizar(param: str, valor: float) -> float:
    """Normaliza un parámetro libre a [0, 1]."""
    lo, hi = PARAM_RANGES[param]
    return (valor - lo) / (hi - lo)


def desnormalizar(param: str, valor_norm: float) -> float:
    """Convierte de [0, 1] al espacio original del parámetro."""
    lo, hi = PARAM_RANGES[param]
    return lo + valor_norm * (hi - lo)


# Rangos biológicos de los 14 parámetros (los 12 fijos son los de la normalización
# original del contexto; ga0 y sa0 son los de PARAM_RANGES; gb0, ga1, gb1 pueden ser
# intervenibles según el experimento del protocolo)
RANGOS_TODOS: Dict[str, tuple] = {
    "sb":  (0.0,  200.0), "nsb": (1.0,   20.0), "bb0": (0.0,  500.0),
    "nbb": (1.0,   20.0), "nsa": (1.0,   10.0), "ga1": (0.0,  100.0),
    "ka":  (0.001,  0.1), "ab":  (0.0, 2000.0), "nab": (1.0,   20.0),
    "gb0": (0.0,   50.0), "gb1": (0.0,  200.0), "kb":  (0.001,  0.2),
    "ga0": (0.0,   10.0), "sa0": (0.0,  500.0),
}

# Pares de parámetros intervenibles del protocolo (Exp. A, B, C)
PARES: Dict[str, tuple] = {
    "ga0_gb0": ("ga0", "gb0"),   # Exp. A
    "ga0_sa0": ("ga0", "sa0"),   # Exp. B (el implementado originalmente)
    "ga1_gb1": ("ga1", "gb1"),   # Exp. C
}


def parametros_fijos(par=("ga0", "sa0")):
    """Los 12 parámetros que forman el contexto cuando (p1, p2) = par."""
    return [k for k in BASE_PARAMS if k not in par]


def contexto_normalizado(params: Dict[str, float], par=("ga0", "sa0")) -> list:
    """
    Devuelve el vector de contexto c ∈ ℝ¹² con los 12 parámetros fijos
    normalizados a [0, 1] según rangos biológicos razonables.
    """
    c = []
    for k in parametros_fijos(par):
        lo, hi = RANGOS_TODOS[k]
        c.append((params[k] - lo) / (hi - lo))
    return c


def perturbar_contexto(base: Dict[str, float], rho: float, rng, par=("ga0", "sa0")) -> Dict[str, float]:
    """
    Heterogeneidad paramétrica: cada parámetro fijo se multiplica por un factor
    U(1-ρ, 1+ρ) independiente y se recorta a su rango biológico. `rng` debe
    exponer .uniform (np.random o un Generator). Con rho == 0 no consume
    números aleatorios.
    """
    if rho <= 0:
        return dict(base)
    claves = parametros_fijos(par)
    f = rng.uniform(1.0 - rho, 1.0 + rho, size=len(claves))
    out = dict(base)
    for k, fk in zip(claves, f):
        lo, hi = RANGOS_TODOS[k]
        out[k] = float(min(max(base[k] * fk, lo), hi))
    return out
