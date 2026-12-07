"""Diseno inverso: ¿ayuda la propuesta del espacio latente? Compara, sobre diagramas de VALIDACION (theta conocido, D = sus ubicaciones de bifurcacion):
  (a) multi-start aleatorio + refinamiento de Dalchau          (linea base del articulo)
  (b) solo la propuesta del latente p(z|D) (sin refinar)
  (c) propuesta del latente + refinamiento de Dalchau
Exito = |P|=|D| y max|P_i - D_i| <= tol (eps). Solo se usan tareas CONSISTENTES (el buscador fino de folds recupera D desde theta real).
Uso: python evaluate_inverse.py [n_tareas_por_zona=10] [starts=6] [iters=100]"""
import sys, json, time, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from atlas_api import AtlasAPI; from inverse_design import *; from bifurcation_cost import fold_locations
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 10; S = int(sys.argv[2]) if len(sys.argv) > 2 else 6; IT = int(sys.argv[3]) if len(sys.argv) > 3 else 100; TOL = 15.0
A = AtlasAPI(); rng = np.random.default_rng(0); R = {}; curves = {}
for zn, nd in [("I", 2), ("H", 4), ("M", 3)]:
    cand = np.nonzero((A.Z == ZIDX[zn]) & A.val)[0]; rng.shuffle(cand); tasks = []
    for i in cand:
        D = A.SP[i]; D = D[D >= 0]*EPS_MAX
        if len(D) != nd: continue
        Pt = fold_locations(to_theta(A.U[i:i+1])[0])
        if match_error(Pt, D) <= TOL: tasks.append((i, D))
        if len(tasks) >= NT: break
    res = {k: dict(ok=0, err=[], it=[], t=[]) for k in ["aleatorio+Dalchau", "latente (sin refinar)", "latente+Dalchau"]}
    for i, D in tasks:
        t0 = time.time(); last, _ = design(D, random_starts(S, int(i)), iters=IT, tol=TOL); r = res["aleatorio+Dalchau"]; r["t"].append(time.time()-t0)
        r["ok"] += bool(last["done"].any()); r["err"].append(float(last["err"].min())); r["it"].append(float(last["first"][last["first"] >= 0].min()) if last["done"].any() else np.nan)
        _, thu = A.propose(D, S, 1.0, int(i)); thu = np.clip(thu, 1e-3, 1-1e-3)
        e0 = [match_error(fold_locations(to_theta(u[None])[0]), D) for u in thu]; r = res["latente (sin refinar)"]; r["ok"] += bool(min(e0) <= TOL); r["err"].append(min(e0)); r["it"].append(0 if min(e0) <= TOL else np.nan)
        t0 = time.time(); last, _ = design(D, thu, iters=IT, tol=TOL); r = res["latente+Dalchau"]; r["t"].append(time.time()-t0)
        r["ok"] += bool(last["done"].any()); r["err"].append(float(last["err"].min())); r["it"].append(float(last["first"][last["first"] >= 0].min()) if last["done"].any() else np.nan)
    R[zn] = {"tareas": len(tasks), "starts": S, "iters": IT, "tol_eps": TOL}
    for k, v in res.items(): R[zn][k] = dict(exito=v["ok"]/max(len(tasks), 1), iter_mediana_al_exito=float(np.nanmedian(v["it"])) if np.isfinite(v["it"]).any() else None, error_mediano=float(np.median([e for e in v["err"] if np.isfinite(e)])) if any(np.isfinite(v["err"])) else None, seg_por_tarea=float(np.mean(v["t"])) if v["t"] else 0.0)
    print(zn, json.dumps(R[zn], ensure_ascii=False), flush=True)
json.dump(R, open("results_inverse.json", "w"), indent=1, ensure_ascii=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); names = ["aleatorio+Dalchau", "latente (sin refinar)", "latente+Dalchau"]; x = np.arange(3)
for j, zn in enumerate(["I", "H", "M"]): ax[0].bar(x+0.27*(j-1), [R[zn][n]["exito"] for n in names], 0.27, label=zn)
ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=7); ax[0].set_ylabel("tasa de exito"); ax[0].legend(title="zona"); ax[0].set_title("¿Se recuperan las bifurcaciones pedidas?")
for j, zn in enumerate(["I", "H", "M"]): ax[1].bar(x+0.27*(j-1), [R[zn][n]["iter_mediana_al_exito"] or 0 for n in names], 0.27, label=zn)
ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=7); ax[1].set_ylabel("iteracion mediana al exito"); plt.tight_layout(); plt.savefig("fig_inverse.png", dpi=120)
