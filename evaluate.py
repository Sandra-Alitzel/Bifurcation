"""¿Organiza el espacio latente las zonas de forma continua? Metricas y figuras (contra la propuesta de investigacion):
 1) calidad: acierto de zona, R2 de theta, recuperacion diagrama->theta por el codificador contrastivo (acc@1/@5)
 2) organizacion: pureza kNN de zona en el latente; caminos H->I: nº de cambios de zona en el latente vs recta en theta
 3) 'lamina y frontera' (como en JEPAWG): puntos de cruce de frontera de los caminos sobre el mapa PCA
 4) direcciones lineales: ancho de Isola y cuello de Hongo (sonda ridge; Spearman) + recorrido del latente a lo largo de la direccion de cuello
Uso: python evaluate.py"""
import json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier; from sklearn.linear_model import Ridge; from scipy.stats import spearmanr
import torch.nn.functional as F
from atlas_api import *; from plotting import plot_diagram; import sim; from stats_utils import wilson, boot_ci
A = AtlasAPI(); rng = np.random.default_rng(0); R = {}; v = A.val; mu = A.mu
NAMES = {"E": "Equilibrio", "I": "Isola", "H": "Hongo", "M": "Multiest.", "N": "Otro"}; COL = {"E": "#999", "I": "#2ca02c", "H": "#d62728", "M": "#9467bd", "N": "#ff7f0e"}
zp, wp = A.predict_from_z(mu[v]); R["val_zone_acc"] = float((zp.argmax(1) == A.Z[v]).mean()); th = A.theta_from_z(mu[v]); R["val_theta_R2"] = float(1-((th-A.U[v])**2).mean()/A.U[v].var(0).mean())
vi = np.nonzero(v)[0][:1000]; e = F.normalize(torch.tensor(A.encode_theta(A.U[vi])), dim=1); mm = F.normalize(torch.tensor(mu[vi]), dim=1); S = (e@mm.T).numpy(); rk = (-S).argsort(1)
h1 = (rk[:, 0] == np.arange(len(vi))); h5 = (rk[:, :5] == np.arange(len(vi))[:, None]).any(1)
R["retrieval_theta_a_diagrama_acc@1"] = float(h1.mean()); R["retrieval_acc@1_ic95"] = wilson(int(h1.sum()), len(h1)); R["retrieval_acc@5"] = float(h5.mean()); R["retrieval_acc@5_ic95"] = wilson(int(h5.sum()), len(h5))
R["val_zone_acc_ic95"] = wilson(int((zp.argmax(1) == A.Z[v]).sum()), int(v.sum()))
kn = KNeighborsClassifier(10).fit(mu[~v], A.Z[~v]); R["knn10_pureza_zona_val"] = float((kn.predict(mu[v]) == A.Z[v]).mean())
R["knn10_por_zona"] = {NAMES[z]: float((kn.predict(mu[v & (A.Z == k)]) == k).mean()) for k, z in enumerate(ZONES) if (v & (A.Z == k)).any()}
# R2(theta) es una metrica enganosa (no identificabilidad: muchos theta -> mismo diagrama). Metrica funcional: ¿el theta decodificado REPRODUCE el diagrama (zona y ubicaciones de bifurcacion) segun el clasificador?
R["reproduccion_de_diagrama"] = {}
for k_, zn_ in [(ZIDX["E"], "Equilibrio"), (ZIDX["I"], "Isola"), (ZIDX["H"], "Hongo"), (ZIDX["M"], "Multiest.")]:
    ix = np.nonzero(v & (A.Z == k_))[0][:200]
    if len(ix) < 5: continue
    rr = sim.analyze_batch(to_theta(np.clip(A.theta_from_z(mu[ix]), 0, 1))); zok = rr["zone"] == A.Z[ix]; errs = []; cnt = []
    for sp_t, sp_r in zip(A.SP[ix], rr["spec"]):
        Dt = sp_t[sp_t >= 0]*EPS_MAX; Dr = sp_r[sp_r >= 0]*EPS_MAX; cnt.append(len(Dt) == len(Dr))
        if len(Dt) == len(Dr) and len(Dt): errs.append(np.abs(np.sort(Dt)-np.sort(Dr)).max())
    R["reproduccion_de_diagrama"][zn_] = dict(n=len(ix), misma_zona=float(zok.mean()), misma_zona_ic95=wilson(int(zok.sum()), len(ix)), mismo_numero_de_bifurcaciones=float(np.mean(cnt)),
        error_mediano_ubicacion_eps=(float(np.median(errs)) if errs else None), frac_dentro_de_15eps=(float(np.mean(np.array(errs) <= 15)) if errs else None))
# caminos H -> I
hi = np.nonzero((A.Z == ZIDX["H"]) & v)[0]; ii = np.nonzero((A.Z == ZIDX["I"]) & v)[0]; P = 200; a = rng.choice(hi, P); b = rng.choice(ii, P); T = 21
lat = np.stack([np.clip(A.theta_from_z(A.interpolate(mu[x], mu[y], T)), 0, 1) for x, y in zip(a, b)]); lin = np.stack([np.linspace(A.U[x], A.U[y], T) for x, y in zip(a, b)])
zl = A.validate(lat.reshape(-1, 14))[0].reshape(P, T); zc = A.validate(lin.reshape(-1, 14))[0].reshape(P, T)
sw = lambda z: (z[:, 1:] != z[:, :-1]).sum(1)
dif = sw(zl)-sw(zc); R["caminos_H_a_I_diferencia_cambios_latente_menos_recta"] = dict(media=float(dif.mean()), ic95=boot_ci(dif), nota="<0: el latente cruza menos fronteras que la recta en theta; IC que contiene 0 = sin evidencia de diferencia")
R["caminos_H_a_I"] = dict(n_caminos=P, cambios_de_zona_latente=float(sw(zl).mean()), cambios_de_zona_recta_theta=float(sw(zc).mean()), terminan_en_I_latente=float((zl[:, -1] == ZIDX["I"]).mean()), terminan_en_I_recta=float((zc[:, -1] == ZIDX["I"]).mean()),
    pasan_por_M_o_N_latente=float(np.isin(zl, [ZIDX["M"], ZIDX["N"]]).any(1).mean()), pasan_por_M_o_N_recta=float(np.isin(zc, [ZIDX["M"], ZIDX["N"]]).any(1).mean()))
# direcciones lineales
im = (A.Z == ZIDX["I"]); hm = (A.Z == ZIDX["H"])
for nm, msk, y, dirv in [("ancho_Isola", im, A.W, A.wdir), ("cuello_Hongo", hm, A.NK, A.ndir)]:
    tr, te = msk & ~v, msk & v
    if te.sum() > 5 and tr.sum() > 5: r_ = Ridge(1.0).fit(mu[tr], y[tr]); R[f"sonda_lineal_{nm}"] = dict(R2_val=float(r_.score(mu[te], y[te])), spearman_val=float(spearmanr(mu[te]@dirv, y[te])[0]))
json.dump(R, open("results.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
# --- figuras
from sklearn.decomposition import PCA
pm = A.pmu; fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for k, zn in enumerate(ZONES): m_ = A.Z == k; ax[0].scatter(pm[m_, 0], pm[m_, 1], s=2, c=COL[zn], label=NAMES[zn], alpha=.5)
ax[0].legend(markerscale=4); ax[0].set_title("Espacio latente (PCA 2D) por zona")
sc = ax[1].scatter(pm[im, 0], pm[im, 1], s=3, c=A.W[im], cmap="viridis"); plt.colorbar(sc, ax=ax[1], label="ancho de Isola/1500"); ax[1].set_title("Isolas coloreadas por ancho")
sc = ax[2].scatter(pm[hm, 0], pm[hm, 1], s=3, c=A.NK[hm], cmap="magma"); plt.colorbar(sc, ax=ax[2], label="cuello de Hongo/1500"); ax[2].set_title("Hongos coloreados por cuello"); plt.tight_layout(); plt.savefig("fig_latent.png", dpi=130); plt.close()
# frontera: cruces de zona a lo largo de los caminos latentes
fig, ax = plt.subplots(figsize=(6.5, 5.5)); [ax.scatter(pm[A.Z == k, 0], pm[A.Z == k, 1], s=1, c=COL[z], alpha=.15) for k, z in enumerate(ZONES)]
for p_ in range(P):
    Pz = A.pca.transform(A.interpolate(mu[a[p_]], mu[b[p_]], T)); ax.plot(Pz[:, 0], Pz[:, 1], "k-", lw=.4, alpha=.4); ch = np.nonzero(zl[p_, 1:] != zl[p_, :-1])[0]; ax.scatter(Pz[ch+1, 0], Pz[ch+1, 1], s=12, c="k", zorder=3)
ax.set_title("Caminos H→I y puntos donde cambia la zona (frontera)"); plt.tight_layout(); plt.savefig("fig_frontera.png", dpi=130); plt.close()
# recorrido por la direccion de cuello
z0 = A.sample("H", 3, 0.5, 5); alphas = [-3, 0, 3]; fig, axs = plt.subplots(3, 3, figsize=(12, 9))
for r_ in range(3):
    for c_, al in enumerate(alphas):
        zz = z0[r_:r_+1]+al*A.ndir; u = np.clip(A.theta_from_z(zz), 0, 1); tz, _, nk_ = A.validate(u)[:3]; plot_diagram(axs[r_, c_], to_theta(u)[0], f"cuello α={al}: {NAMES[ZONES[tz[0]]]}")
plt.tight_layout(); plt.savefig("fig_cuello.png", dpi=110); plt.close()
