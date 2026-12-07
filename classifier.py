"""
classifier.py — Clasificador de bifurcaciones vectorizado (NumPy, solo Python).

Misma lógica y misma API que la versión original (congelada en
classifier_ref.py), pero:

  1. Evalúa f(δ, x) sobre TODA la malla δ × x en una sola operación NumPy
     (antes: ~15 000 llamadas escalares por clasificación).
  2. Refina las raíces con bisección vectorizada (40 iteraciones → ancho
     ≈ 2e-11) en lugar de un brentq por intervalo.
  3. Estabilidad por derivada central vectorizada (mismo h = 1e-4).
  4. clasificar_lote(): clasifica B conjuntos de parámetros en una sola pasada
     (robustez con vecinos, heterogeneidad ρ de comunidades, barridos).
  5. Sin multiprocessing interno: el paralelismo se hace a nivel de semilla /
     experimento, evitando sobresuscripción de CPU.

La equivalencia con la referencia se verifica en
tests/test_classifier_equivalence.py (tipo, neck_gap y nº de ciclos idénticos;
raíces dentro de 1e-6).
"""

from typing import Callable, Dict, List, Optional, Sequence
import numpy as np

from dynamics import dinamica_vec, PARAM_RANGES

# ── Parámetros del barrido (idénticos a la referencia) ───────────
DELTA_MIN  =   0.0
DELTA_MAX  = 1500.0   # ventana ampliada (decisión 2026-11-22; antes 280: cortaba pliegues y etiquetaba Hongos como M/N)
DELTA_STEP =   2.0
N_GRID     = 100
X_MAX      = 2000.0
DERIV_H    = 1e-4
N_BISECCION = 40

_CLAVES = ("sb", "nsb", "bb0", "nbb", "sa0", "nsa", "ga0", "ga1",
           "ka", "ab", "nab", "gb0", "gb1", "kb")


# ── Núcleo vectorizado ───────────────────────────────────────────

def _deltas(delta_min, delta_max, delta_step) -> np.ndarray:
    return np.arange(delta_min, delta_max + delta_step, delta_step)


def _stack_params(params_list: Sequence[Dict[str, float]]) -> Dict[str, np.ndarray]:
    return {k: np.array([p[k] for p in params_list], dtype=np.float64)
            for k in _CLAVES}


def _raices_lote(P: Dict[str, np.ndarray], deltas: np.ndarray, n_grid: int,
                 x_max: Optional[float] = None, x_log: bool = False):
    """
    Devuelve, para un lote de B conjuntos de parámetros, todas las raíces de
    f(δ, ·) en la malla de δ, con su signo de derivada.

    `x_max` (opcional) fija el tope de la malla en x; con None se usa X_MAX (= 2000, el valor
    de la referencia congelada), de modo que el comportamiento por defecto no cambia.
    `x_log=True` usa una malla logarítmica en [1e-3, x_max] (resolución relativa constante); por defecto, lineal.

    Returns: (b_idx, d_idx, x_raiz, df) — arreglos 1-D ordenados por (b, δ, x).
    """
    B, D = len(P["ga0"]), len(deltas)
    xm = X_MAX if x_max is None else float(x_max)
    xs = np.geomspace(1e-3, xm, n_grid) if x_log else np.linspace(1e-6, xm, n_grid)

    Pg = {k: v[:, None, None] for k, v in P.items()}
    Y = dinamica_vec(Pg, deltas[None, :, None], xs[None, None, :])   # (B, D, G)

    cambio = Y[:, :, :-1] * Y[:, :, 1:] < 0
    b_idx, d_idx, g_idx = np.nonzero(cambio)
    if b_idx.size == 0:
        e = np.empty(0)
        return b_idx, d_idx, e, e

    Pk = {k: v[b_idx] for k, v in P.items()}
    dk = deltas[d_idx]
    lo, hi = xs[g_idx].copy(), xs[g_idx + 1].copy()
    f_lo = Y[b_idx, d_idx, g_idx]
    for _ in range(N_BISECCION):
        mid = 0.5 * (lo + hi)
        f_mid = dinamica_vec(Pk, dk, mid)
        izq = f_mid * f_lo <= 0          # la raíz queda en [lo, mid]
        hi = np.where(izq, mid, hi)
        lo = np.where(izq, lo, mid)
        f_lo = np.where(izq, f_lo, f_mid)
    x_r = 0.5 * (lo + hi)

    df = (dinamica_vec(Pk, dk, x_r + DERIV_H)
          - dinamica_vec(Pk, dk, x_r - DERIV_H)) / (2 * DERIV_H)
    return b_idx, d_idx, x_r, df


def _resultado(deltas, n_est, n_inest, sillas_b) -> Dict:
    cambios = int(np.count_nonzero(np.diff(n_est)))
    if   cambios == 4: tipo = "Hongo"
    elif cambios == 2: tipo = "Isola"
    elif cambios == 3: tipo = "Multiestabilidad"
    elif cambios == 0: tipo = "Equilibrio estable"
    else:              tipo = f"Desconocido ({cambios} cambios)"

    sillas_sup, neck_gap, width_izq, width_der = _extraer_sillas(sillas_b, tipo)
    return {
        "tipo":          tipo,
        "n_cambios":     cambios,
        "puntos_silla":  sillas_b,
        "sillas_sup":    sillas_sup,
        "neck_gap":      neck_gap,
        "width_izq":     width_izq,
        "width_der":     width_der,
        "estabilidades": [(float(d), int(e), int(i))
                          for d, e, i in zip(deltas, n_est, n_inest)],
    }


def clasificar_lote(
    params_list: Sequence[Dict[str, float]],
    delta_min: float = DELTA_MIN,
    delta_max: float = DELTA_MAX,
    delta_step: float = DELTA_STEP,
    n_grid: int = N_GRID,
    x_max: Optional[float] = None,
    x_log: bool = False,
    max_elementos: float = 28e6,
) -> List[Dict]:
    """Clasifica B conjuntos de parámetros en una sola pasada vectorizada.
    `x_max=None` usa X_MAX (2000, valor de la referencia); pasar otro valor solo para análisis exploratorios.
    `max_elementos` acota la memoria: el tensor interno es B × nδ × n_grid; los lotes mayores se procesan por
    trozos (el resultado es idéntico, cada conjunto de parámetros es independiente)."""
    deltas = _deltas(delta_min, delta_max, delta_step)
    B, D = len(params_list), len(deltas)
    por_trozo = max(1, int(max_elementos // (D * n_grid)))
    if B > por_trozo:
        salida: List[Dict] = []
        for i in range(0, B, por_trozo):
            salida.extend(clasificar_lote(params_list[i:i + por_trozo], delta_min, delta_max, delta_step,
                                          n_grid, x_max, x_log, max_elementos))
        return salida
    P = _stack_params(params_list)
    b_idx, d_idx, x_r, df = _raices_lote(P, deltas, n_grid, x_max, x_log)

    estable = df < 0
    n_est = np.zeros((B, D), dtype=np.int64)
    n_inest = np.zeros((B, D), dtype=np.int64)
    np.add.at(n_est, (b_idx[estable], d_idx[estable]), 1)
    np.add.at(n_inest, (b_idx[~estable], d_idx[~estable]), 1)

    sillas: List[List[Dict]] = [[] for _ in range(B)]
    for b, d, x, g in zip(b_idx[~estable], d_idx[~estable],
                          x_r[~estable], df[~estable]):
        sillas[b].append({"delta": float(deltas[d]), "x": float(x), "df": float(g)})

    return [_resultado(deltas, n_est[b], n_inest[b], sillas[b]) for b in range(B)]


def clasificar_params(params: Dict[str, float], **kw) -> Dict:
    """Clasifica un único conjunto de parámetros (ruta rápida)."""
    return clasificar_lote([params], **kw)[0]


def clasificar_bifurcacion(
    f: Callable,
    delta_min: float = DELTA_MIN,
    delta_max: float = DELTA_MAX,
    delta_step: float = DELTA_STEP,
) -> Dict:
    """
    API original. Si f proviene de dynamics.construir_dinamica (lleva
    f.params) usa la ruta vectorizada; si es un callable arbitrario cae a la
    implementación escalar de referencia.
    """
    params = getattr(f, "params", None)
    if params is not None:
        return clasificar_params(params, delta_min=delta_min,
                                 delta_max=delta_max, delta_step=delta_step)
    import classifier_ref
    return classifier_ref.clasificar_bifurcacion(f, delta_min, delta_max, delta_step)


# ── Extracción de puntos silla (idéntica a la referencia) ────────

def _extraer_sillas(todos_silla, tipo):
    if not todos_silla:
        return [], 0.0, 0.0, 0.0

    deltas_silla = sorted(set(round(s["delta"], 1) for s in todos_silla))

    if tipo == "Hongo" and len(deltas_silla) >= 4:
        gaps     = [(deltas_silla[i+1]-deltas_silla[i], i) for i in range(len(deltas_silla)-1)]
        _, idx   = max(gaps, key=lambda g: g[0])
        r_izq    = deltas_silla[:idx+1]
        r_der    = deltas_silla[idx+1:]
        if not r_izq or not r_der:
            return _sillas_simple(todos_silla, tipo)

        d_ps1, d_ps2 = min(r_izq), max(r_izq)
        d_ps3, d_ps4 = min(r_der), max(r_der)

        def punto_en(d):
            cands = [s for s in todos_silla if abs(s["delta"]-d) < DELTA_STEP*1.5]
            return max(cands, key=lambda s: s["x"]) if cands else None

        sillas = [p for p in [punto_en(d_ps1), punto_en(d_ps2),
                               punto_en(d_ps3), punto_en(d_ps4)] if p]
        return sillas, float(d_ps3-d_ps2), float(d_ps2-d_ps1), float(d_ps4-d_ps3)

    elif tipo == "Isola":
        d_ps1, d_ps4 = min(deltas_silla), max(deltas_silla)
        def punto_en(d):
            cands = [s for s in todos_silla if abs(s["delta"]-d) < DELTA_STEP*1.5]
            return max(cands, key=lambda s: s["x"]) if cands else None
        sillas = [p for p in [punto_en(d_ps1), punto_en(d_ps4)] if p]
        return sillas, 0.0, 0.0, float(d_ps4-d_ps1)

    return _sillas_simple(todos_silla, tipo)


def _sillas_simple(todos_silla, tipo):
    if len(todos_silla) < 2:
        return todos_silla, 0.0, 0.0, 0.0
    ps1 = min(todos_silla, key=lambda s: s["delta"])
    ps4 = max(todos_silla, key=lambda s: s["delta"])
    return [ps1, ps4], 0.0, 0.0, float(ps4["delta"]-ps1["delta"])


def neck_gap_rapido(f, delta_min=DELTA_MIN, delta_max=DELTA_MAX, delta_step=DELTA_STEP):
    r = clasificar_bifurcacion(f, delta_min, delta_max, delta_step)
    return r["neck_gap"], r["tipo"]


# ── Robustez: fracción de vecinos que siguen siendo Isola ────────

def distancia_a_frontera_isola(
    ga0, sa0, params_base,
    epsilon=0.3, n_muestras=6,
    paralelo=False,   # se conserva por compatibilidad; ya no se usa (todo es un lote)
    delta_max: float = DELTA_MAX,
) -> float:
    """Fracción de la vecindad (n_muestras en círculo) que mantiene tipo Isola ∈ [0,1]."""
    ga0_lo, ga0_hi = PARAM_RANGES["ga0"]
    sa0_lo, sa0_hi = PARAM_RANGES["sa0"]
    angulos = np.linspace(0, 2*np.pi, n_muestras, endpoint=False)

    vecinos = []
    for ang in angulos:
        p = dict(params_base)
        p["ga0"] = float(np.clip(ga0 + epsilon*np.cos(ang), ga0_lo, ga0_hi))
        p["sa0"] = float(np.clip(sa0 + epsilon*50*np.sin(ang), sa0_lo, sa0_hi))
        vecinos.append(p)

    res = clasificar_lote(vecinos, delta_max=delta_max)
    return float(sum(r["tipo"] == "Isola" for r in res)) / n_muestras
