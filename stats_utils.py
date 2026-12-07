"""Utilidades estadisticas: intervalos de Wilson, bootstrap y prueba de signos exacta (apareada)."""
import numpy as np
from scipy.stats import binomtest

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (float(max(0, c-h)), float(min(1, c+h)))

def boot_ci(x, fn=np.mean, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) == 0: return (float("nan"), float("nan"))
    v = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

def sign_test(a_ok, b_ok):
    """Prueba de signos exacta bilateral sobre pares discordantes: ¿A acierta mas que B?  Devuelve (a_gana, b_gana, p)."""
    a = np.asarray(a_ok, bool); b = np.asarray(b_ok, bool); n1 = int((a & ~b).sum()); n2 = int((~a & b).sum())
    p = 1.0 if n1+n2 == 0 else float(binomtest(n1, n1+n2, 0.5).pvalue)
    return n1, n2, p
