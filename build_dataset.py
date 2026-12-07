"""Genera el dataset con TU clasificador (o el stand-in): muestreo log-uniforme en la caja extendida +
refinamiento local alrededor de zonas raras (cuotas por zona). Guarda: parametros, zona, ancho de Isola, cuello de Hongo,
diagrama 2x64x64 y 'spec' (ubicaciones de bifurcacion, para el prior condicional p(z|D)).
Solo se muestrean parametros con (gb0+gb1)/kb <= X_MAX (=2000 de tu clasificador): B no puede exceder ese tope, asi la malla de tu
clasificador cubre todos los equilibrios y las etiquetas no se truncan.
Uso: python build_dataset.py [--quick]      (--quick: version minuscula para probar el pipeline)"""
import numpy as np, time, sys, os
from sim import *
from multiprocessing import Pool
QUICK = "--quick" in sys.argv
QUOTA = {"E":5000,"I":6000,"H":4000,"M":3000,"N":3000}
if QUICK: QUOTA = {k:v//25 for k,v in QUOTA.items()}
N_UNI, N_ROUNDS, N_LOC = (8000,3,4000) if QUICK else (40000,14,8000)
rng = np.random.default_rng(1)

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
    with Pool(max(1, (os.cpu_count() or 2))) as pool:
        for rnd in range(N_ROUNDS):
            U = rng.random((N_UNI, 14)); U = U[valid_mask(to_theta(U))]; add(U, *run(U, pool)); print("uniforme", rnd, {k: cnt(k) for k in ZONES}, "%.0fs" % (time.time()-t0), flush=True)
        for rnd in range(60):
            need = [k for k in ZONES if cnt(k) < QUOTA[k] and len(store[k]["u"])]
            if not need: break
            parts = []
            for k in need:
                seeds = np.concatenate(store[k]["u"]); sig = rng.choice([0.02, 0.05, 0.1], size=(N_LOC, 1))
                S = seeds[rng.integers(0, len(seeds), N_LOC)]; parts.append(np.clip(S+sig*rng.standard_normal(S.shape), 0, 1))
            U = np.concatenate(parts); U = U[valid_mask(to_theta(U))]; add(U, *run(U, pool)); print("local", rnd, {k: cnt(k) for k in ZONES}, "%.0fs" % (time.time()-t0), flush=True)
    U = np.concatenate([np.concatenate(store[k]["u"]) for k in ZONES if store[k]["u"]])
    Z = np.concatenate([np.full(cnt(k), ZIDX[k]) for k in ZONES if store[k]["u"]])
    cat = lambda key: np.concatenate([np.concatenate(store[k][key]) for k in ZONES if store[k][key]])
    W, NK, D, SP = cat("w"), cat("n"), cat("d"), cat("sp")
    val = np.zeros(len(U), bool); val[rng.choice(len(U), len(U)//10, replace=False)] = True
    np.savez_compressed("dataset.npz", u=U.astype(np.float32), zone=Z, width=(W/EPS_MAX).astype(np.float32), neck=(NK/EPS_MAX).astype(np.float32), spec=SP.astype(np.float32),
                        diagram=D.astype(np.uint8), val=val)
    print("guardado", U.shape, np.bincount(Z), "| clasificador:", "TUYO" if EXTERNAL else "STAND-IN", "| %.0fs" % (time.time()-t0))
