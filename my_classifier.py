"""Adaptador de TU clasificador (classifier.py + dynamics.py) al contrato del proyecto.

Requiere que `classifier.py` y `dynamics.py` (los tuyos) esten en esta carpeta o en el PYTHONPATH.
Usa las funciones internas de classifier.py (_raices_lote, _resultado, _stack_params, _deltas) para
obtener en UNA pasada: zona, ancho de Isola, cuello del Hongo, diagrama (2x64x64) y la nube de equilibrios.
Los umbrales y reglas de zona son exactamente los de tu clasificador.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import classifier as C            # tu classifier.py (importa dynamics.py)

PARAM_NAMES = ["sb","nsb","sa0","nsa","ga0","ga1","ka","ab","nab","gb0","gb1","kb","bb0","nbb"]
ZMAP = {"Equilibrio estable":0, "Isola":1, "Hongo":2, "Multiestabilidad":3}   # lo demas -> 4 (N)
IMG, EPS_MAX, LOGB_MAX = 64, 1500.0, 3.5
EQ_STEP = 10.0                    # malla de eps de la nube de equilibrios (paso 10)

def analyze_batch(theta, chunk=128, x_max=None, x_log=False):
    """theta [N,14] (valores reales, orden PARAM_NAMES) -> dict(zone,width,neck,diagram,eq)."""
    theta = np.asarray(theta, float); N = len(theta)
    zone = np.zeros(N, int); width = np.zeros(N); neck = np.zeros(N); spec = -np.ones((N,6))
    diagram = np.zeros((N,2,IMG,IMG), np.float32); eq = []
    deltas = C._deltas(C.DELTA_MIN, C.DELTA_MAX, C.DELTA_STEP); D = len(deltas)
    stride = max(1, int(round(EQ_STEP / C.DELTA_STEP)))
    for s in range(0, N, chunk):
        th = theta[s:s+chunk]; B = len(th)
        P = C._stack_params([dict(zip(PARAM_NAMES, row)) for row in th])
        b_idx, d_idx, x_r, df = C._raices_lote(P, deltas, C.N_GRID, x_max, x_log)
        est = df < 0
        n_est = np.zeros((B,D), np.int64); n_inest = np.zeros((B,D), np.int64)
        np.add.at(n_est,   (b_idx[est],  d_idx[est]),  1)
        np.add.at(n_inest, (b_idx[~est], d_idx[~est]), 1)
        sillas = [[] for _ in range(B)]
        for b, d, x, g in zip(b_idx[~est], d_idx[~est], x_r[~est], df[~est]):
            sillas[b].append({"delta": float(deltas[d]), "x": float(x), "df": float(g)})
        for b in range(B):
            r = C._resultado(deltas, n_est[b], n_inest[b], sillas[b])
            z = ZMAP.get(r["tipo"], 4); zone[s+b] = z
            idx = np.nonzero(np.diff(n_est[b]))[0][:6]; spec[s+b, :len(idx)] = 0.5*(deltas[idx]+deltas[idx+1])/EPS_MAX   # ubicaciones de tus 'cambios'
            if z == 1: width[s+b] = r["width_der"]        # d_ps4 - d_ps1 (ancho de la Isola en delta)
            if z == 2: neck[s+b]  = r["neck_gap"]         # d_ps3 - d_ps2 (cuello del Hongo)
        if b_idx.size:
            yb = np.clip((np.log10(x_r+1)/LOGB_MAX*IMG).astype(int), 0, IMG-1)
            eb = np.minimum((deltas[d_idx]/EPS_MAX*IMG).astype(int), IMG-1)
            diagram[s+b_idx, np.where(est,0,1), yb, eb] = 1
        keep = (d_idx % stride == 0); bi, di, xi, ei = b_idx[keep], d_idx[keep], x_r[keep], est[keep]
        cuts = np.searchsorted(bi, np.arange(B+1))
        for b in range(B):
            sl = slice(cuts[b], cuts[b+1])
            eq.append(np.stack([deltas[di[sl]], xi[sl], ei[sl].astype(float)], 1).astype(np.float32))
    return dict(zone=zone, width=width, neck=neck, spec=spec, diagram=diagram, eq=eq)

def classify_batch(theta, **kw):
    r = analyze_batch(theta, **kw); r.pop("eq"); return r

def equilibria_batch(theta, **kw):
    return analyze_batch(theta, **kw)["eq"]
