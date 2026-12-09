"""Diseno inverso: ¿ayuda la propuesta del espacio latente? Sobre diagramas de VALIDACION (D = ubicaciones de bifurcacion de un theta conocido):
  (a) multi-start aleatorio + refinamiento de Dalchau  |  (b) solo propuesta del latente p(z|D)  |  (c) propuesta + refinamiento
METRICA UNICA (igual para los tres metodos): el theta final se valida con el clasificador; exito = mismo numero de bifurcaciones y
max|D_clasificador - D| <= tol. (La metrica interna del optimizador, basada en el buscador de pliegues, se reporta aparte como 'exito_interno'.)
Reporta Wilson 95 %, prueba de signos apareada, y subconjuntos: todas / consistentes (el buscador de pliegues recupera D desde theta real) /
lejanas (tareas cuyo theta esta lejos de todo theta de entrenamiento -> auditoria de fuga de datos).
Reanudable: cada tarea se guarda en inverse_tasks.jsonl y se salta si ya esta.
Uso: python evaluate_inverse.py [--tareas 30] [--starts 6] [--iters 100] [--zonas I,H,M] [--tol 15]"""
import argparse, json, os, time, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import sim
from atlas_api import AtlasAPI; from inverse_design import *; from bifurcation_cost import fold_locations; from stats_utils import wilson, sign_test
ap = argparse.ArgumentParser(); ap.add_argument("--tareas", type=int, default=30); ap.add_argument("--starts", type=int, default=6); ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--zonas", default="I,H,M"); ap.add_argument("--tol", type=float, default=15.0); a = ap.parse_args()
NT, S, IT, TOL = a.tareas, a.starts, a.iters, a.tol; ND = {"I": 2, "H": 4, "M": 3}; METH = ["aleatorio+Dalchau", "latente (sin refinar)", "latente+Dalchau"]; LOG = "inverse_tasks.jsonl"
A = AtlasAPI(); rng = np.random.default_rng(0)

def val_err(theta_phys, D):
    """error validado con el clasificador del usuario: min sobre los inicios de max|D_clf - D| (inf si el numero de bifurcaciones difiere)."""
    r = sim.analyze_batch(np.asarray(theta_phys, float)); out = []
    for sp in r["spec"]: Dc = sp[sp >= 0]*EPS_MAX; out.append(match_error(Dc, D))
    return np.array(out)

# auditoria de fuga: distancia (espacio unitario de theta) de cada tarea al theta de entrenamiento mas cercano
nn = NearestNeighbors(n_neighbors=1).fit(A.U[~A.val]); vidx = np.nonzero(A.val)[0]; vd = nn.kneighbors(A.U[vidx])[0][:, 0]; MED = float(np.median(vd))
print(f"auditoria de fuga: distancia mediana val->train en theta (unitario) = {MED:.3f}")
done = {}
if os.path.exists(LOG):
    for ln in open(LOG): r = json.loads(ln); done[(r["zona"], r["i"])] = r
    print("reanudando:", len(done), "tareas ya hechas")
for zn in a.zonas.split(","):
    nd = ND[zn]; cand = np.nonzero((A.Z == ZIDX[zn]) & A.val)[0]; rng2 = np.random.default_rng(0); rng2.shuffle(cand); n_z = 0
    for i in cand:
        D = A.SP[i]; D = D[D >= 0]*EPS_MAX
        if len(D) != nd: continue
        n_z += 1
        if n_z > NT: break
        if (zn, int(i)) in done: continue
        th_true = to_theta(A.U[i:i+1])[0]; cons = bool(match_error(fold_locations(th_true), D) <= TOL); dist = float(nn.kneighbors(A.U[i:i+1])[0][0, 0])
        rec = dict(zona=zn, i=int(i), D=[float(x) for x in D], consistente=cons, dist_train=dist, lejana=bool(dist >= MED))
        t0 = time.time(); last, _ = design(D, random_starts(S, int(i)), iters=IT, tol=TOL); t1 = time.time()-t0
        e = val_err(last["best_theta"], D); rec[METH[0]] = dict(err=float(e.min()), t=t1, ok_int=bool(last["done"].any()), it=float(last["first"][last["first"] >= 0].min()) if last["done"].any() else None)
        _, thu = A.propose(D, S, 1.0, int(i)); thu = np.clip(thu, 1e-3, 1-1e-3); e = val_err(to_theta(thu), D)
        rec[METH[1]] = dict(err=float(e.min()), t=0.0, ok_int=None, it=None)
        t0 = time.time(); last, _ = design(D, thu, iters=IT, tol=TOL); t1 = time.time()-t0
        e = val_err(last["best_theta"], D); rec[METH[2]] = dict(err=float(e.min()), t=t1, ok_int=bool(last["done"].any()), it=float(last["first"][last["first"] >= 0].min()) if last["done"].any() else None)
        for m in METH: rec[m]["ok"] = bool(rec[m]["err"] <= TOL); rec[m]["err"] = rec[m]["err"] if np.isfinite(rec[m]["err"]) else None
        done[(zn, int(i))] = rec; open(LOG, "a").write(json.dumps(rec)+"\n")
        print(zn, n_z, "/", NT, {m: rec[m]["ok"] for m in METH}, "consistente" if cons else "NO-consistente", f"d_train={dist:.2f}", flush=True)

# ---------- resumen
R = {}; SUBS = {"todas": lambda r: True, "consistentes": lambda r: r["consistente"], "lejanas": lambda r: r["lejana"]}
for zn in a.zonas.split(","):
    rs = [r for r in done.values() if r["zona"] == zn]; R[zn] = {}
    for sn, f in SUBS.items():
        sub = [r for r in rs if f(r)]; n = len(sub); d = dict(tareas=n, starts=S, iters=IT, tol_eps=TOL)
        for m in METH:
            k = sum(r[m]["ok"] for r in sub); lo, hi = wilson(k, n); errs = [r[m]["err"] for r in sub if r[m]["err"] is not None]; its = [r[m]["it"] for r in sub if r[m]["it"] is not None]
            d[m] = dict(exito=k/n if n else None, ic95=[lo, hi], exito_interno=(sum(bool(r[m]["ok_int"]) for r in sub)/n if n and m != METH[1] else None),
                        frac_numero_correcto=len(errs)/n if n else None, error_mediano_validado=float(np.median(errs)) if errs else None,
                        iter_mediana_al_exito=float(np.median(its)) if its else None, seg_por_tarea=float(np.mean([r[m]["t"] for r in sub])) if n else None)
        if n:
            for x, y in [(2, 0), (2, 1), (1, 0)]:
                g1, g2, p = sign_test([r[METH[x]]["ok"] for r in sub], [r[METH[y]]["ok"] for r in sub]); d[f"signos {METH[x]} vs {METH[y]}"] = dict(a_gana=g1, b_gana=g2, p=p)
        R[zn][sn] = d
    R[zn]["_fraccion_tareas_consistentes"] = float(np.mean([r["consistente"] for r in rs])) if rs else None
json.dump(R, open("results_inverse.json", "w"), indent=1, ensure_ascii=False)
for zn in R:
    for sn in SUBS:
        d = R[zn][sn]
        if d["tareas"]: print(f"[{zn} | {sn} | n={d['tareas']}] " + " ; ".join(f"{m}: {d[m]['exito']:.2f} [{d[m]['ic95'][0]:.2f},{d[m]['ic95'][1]:.2f}]" for m in METH))
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); zs = [z for z in a.zonas.split(",") if R[z]["todas"]["tareas"]]; x = np.arange(3); w = 0.8/max(len(zs), 1)
for j, zn in enumerate(zs):
    d = R[zn]["todas"]; y = np.array([d[m]["exito"] for m in METH]); lo = np.array([d[m]["ic95"][0] for m in METH]); hi = np.array([d[m]["ic95"][1] for m in METH])
    ax[0].bar(x+w*(j-(len(zs)-1)/2), y, w, yerr=[y-lo, hi-y], capsize=3, label=f"{zn} (n={d['tareas']})")
    its = [d[m]["iter_mediana_al_exito"] or 0 for m in METH]; ax[1].bar(x+w*(j-(len(zs)-1)/2), its, w, label=zn)
for k_ in (0, 1): ax[k_].set_xticks(x); ax[k_].set_xticklabels(METH, fontsize=7)
ax[0].set_ylabel("tasa de exito (validada con el clasificador)"); ax[0].set_ylim(0, 1.05); ax[0].legend(title="zona"); ax[0].set_title("¿Se recuperan las bifurcaciones pedidas? (IC Wilson 95 %)")
ax[1].set_ylabel("iteracion mediana al exito"); plt.tight_layout(); plt.savefig("fig_inverse.png", dpi=120)
