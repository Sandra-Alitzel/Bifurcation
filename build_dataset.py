"""Genera el dataset con el clasificador (o el stand-in): muestreo log-uniforme en la caja extendida +
refinamiento local alrededor de zonas raras (cuotas por zona). Guarda: parametros, zona, ancho de Isola, cuello de Hongo,
diagrama 2x64x64 y 'spec' (ubicaciones de bifurcacion, para el prior condicional p(z|D)).
Solo se muestrean parametros con (gb0+gb1)/kb <= X_MAX (=2000 de el clasificador): B no puede exceder ese tope, asi la malla de tu
clasificador cubre todos los equilibrios y las etiquetas no se truncan.
Reanudable: tras cada ronda guarda dataset_partial.npz (escritura atomica); si existe, continua desde la ultima ronda completada
(--fresh lo ignora). Uso: python build_dataset.py [--quick] [--fresh]"""
import numpy as np, time, sys, os, json
from sim import *
from multiprocessing import Pool
QUICK = "--quick" in sys.argv
QUOTA = {"E":5000,"I":6000,"H":4000,"M":3000,"N":3000}
if QUICK: QUOTA = {k:v//25 for k,v in QUOTA.items()}
N_UNI, N_ROUNDS, N_LOC = (8000,3,4000) if QUICK else (40000,14,8000)
rng = np.random.default_rng(1)
PART = "dataset_partial.npz"; SIG = json.dumps([QUOTA, N_UNI, N_ROUNDS, N_LOC])   # firma: si cambia la configuracion, el parcial se descarta
def save_partial(store, ph, rnd, t_prev):
    arrs = {f"{z}__{k}": np.concatenate(store[z][k]) for z in ZONES for k in ("u", "w", "n", "d", "sp") if store[z][k]}
    meta = json.dumps(dict(sig=SIG, phase=ph, rnd=rnd, t=t_prev, rng=rng.bit_generator.state))
    np.savez_compressed("_tmp_partial.npz", meta=np.array(meta), **arrs); os.replace("_tmp_partial.npz", PART)
def load_partial():
    if "--fresh" in sys.argv or not os.path.exists(PART): return None
    try:
        P = np.load(PART); meta = json.loads(str(P["meta"]))
        if meta["sig"] != SIG: print("parcial con otra configuracion: se ignora"); return None
        st = {z: dict(u=[], w=[], n=[], d=[], sp=[]) for z in ZONES}
        for z in ZONES:
            for k in ("u", "w", "n", "d", "sp"):
                if f"{z}__{k}" in P.files: st[z][k].append(P[f"{z}__{k}"])
        rng.bit_generator.state = meta["rng"]; return st, meta
    except Exception as e: print("parcial ilegible (", e, ") -> se empieza de cero"); return None

def work(u):
    r = analyze_batch(to_theta(u))
    return r["zone"], r["width"], r["neck"], r["diagram"].astype(np.uint8), r["spec"]

def run(U, pool, bs=500):
    res = [o.get() for o in [pool.apply_async(work, (U[i:i+bs],)) for i in range(0, len(U), bs)]]
    return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res]),
            np.concatenate([r[3] for r in res]), np.concatenate([r[4] for r in res]))

if __name__ == "__main__":
    t0 = time.time(); store = {z: dict(u=[], w=[], n=[], d=[], sp=[]) for z in ZONES}
    cnt = lambda k: sum(len(x) for x in store[k]["u"])
    def add(U, z, w, n, d, sp):
        for i, zn in enumerate(ZONES):
            room = QUOTA[zn]-cnt(zn)
            if room <= 0: continue
            idx = np.nonzero(z == i)[0][:room]
            if len(idx): 
                store[zn]["u"].append(U[idx]); store[zn]["w"].append(w[idx]); store[zn]["n"].append(n[idx]); store[zn]["d"].append(d[idx]); store[zn]["sp"].append(sp[idx])
    ph0, r0, tprev = "uni", 0, 0.0; L = load_partial()
    if L: store, meta = L; ph0, r0, tprev = meta["phase"], meta["rnd"], meta["t"]; print("REANUDANDO desde", ph0, "ronda", r0, {k: cnt(k) for k in ZONES}, flush=True)
    t0 -= tprev
    with Pool(max(1, (os.cpu_count() or 2))) as pool:
        for rnd in range(r0 if ph0 == "uni" else N_ROUNDS, N_ROUNDS):
            U = rng.random((N_UNI, 14)); U = U[valid_mask(to_theta(U))]; add(U, *run(U, pool)); print("uniforme", rnd, {k: cnt(k) for k in ZONES}, "%.0fs" % (time.time()-t0), flush=True)
            save_partial(store, "uni", rnd+1, time.time()-t0)
        for rnd in range(r0 if ph0 == "loc" else 0, 60):
            need = [k for k in ZONES if cnt(k) < QUOTA[k] and len(store[k]["u"])]
            if not need: break
            parts = []
            for k in need:
                seeds = np.concatenate(store[k]["u"]); sig = rng.choice([0.02, 0.05, 0.1], size=(N_LOC, 1))
                S = seeds[rng.integers(0, len(seeds), N_LOC)]; parts.append(np.clip(S+sig*rng.standard_normal(S.shape), 0, 1))
            U = np.concatenate(parts); U = U[valid_mask(to_theta(U))]; add(U, *run(U, pool)); print("local", rnd, {k: cnt(k) for k in ZONES}, "%.0fs" % (time.time()-t0), flush=True)
            save_partial(store, "loc", rnd+1, time.time()-t0)
    U = np.concatenate([np.concatenate(store[k]["u"]) for k in ZONES if store[k]["u"]])
    Z = np.concatenate([np.full(cnt(k), ZIDX[k]) for k in ZONES if store[k]["u"]])
    cat = lambda key: np.concatenate([np.concatenate(store[k][key]) for k in ZONES if store[k][key]])
    W, NK, D, SP = cat("w"), cat("n"), cat("d"), cat("sp")
    val = np.zeros(len(U), bool); val[rng.choice(len(U), len(U)//10, replace=False)] = True
    np.savez_compressed("dataset.npz", u=U.astype(np.float32), zone=Z, width=(W/EPS_MAX).astype(np.float32), neck=(NK/EPS_MAX).astype(np.float32), spec=SP.astype(np.float32),
                        diagram=D.astype(np.uint8), val=val)
    print("guardado", U.shape, np.bincount(Z), "| clasificador:", "TUYO" if EXTERNAL else "STAND-IN", "| %.0fs" % (time.time()-t0))
