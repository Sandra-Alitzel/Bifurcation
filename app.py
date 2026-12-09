"""Interfaz Gradio — Espacio latente de diagramas de bifurcación (I1-FFL) + diseño inverso a la Dalchau et al.
Uso: python app.py  ->  http://127.0.0.1:7860
Pestañas 1-2 funcionan SIN modelo entrenado (2: modo 'aleatorio'); las demás requieren atlas.pt + dataset.npz."""
import os, time, numpy as np, gradio as gr, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sim
from sim import *
from plotting import plot_diagram

NAMES = {"E":"Equilibrio","I":"Isola","H":"Hongo","M":"Multiestabilidad","N":"Otro"}
COL = {"E":"#999999","I":"#2ca02c","H":"#d62728","M":"#9467bd","N":"#ff7f0e"}
ZCH = [(f"{NAMES[z]} ({z})", z) for z in ZONES]
_api = None
HERE = os.path.dirname(os.path.abspath(__file__))
def model_paths():
    """(atlas.pt, dataset.npz) del mismo directorio: el del proyecto o atlas_bifurcaciones/ (descarga de Drive); None si faltan."""
    for d in (HERE, os.path.join(HERE, "atlas_bifurcaciones")):
        ps = os.path.join(d, "atlas.pt"), os.path.join(d, "dataset.npz")
        if all(map(os.path.exists, ps)): return ps
    return None
def api():
    global _api
    if _api is None:
        if not have_model(): raise gr.Error("Falta el modelo: python build_dataset.py && python train.py (ver README).")
        from atlas_api import AtlasAPI; _api = AtlasAPI(*model_paths())
    return _api
def have_model(): return model_paths() is not None
zname = lambda i: NAMES[ZONES[int(i)]]
def verdict(u): r = classify_batch(np.atleast_2d(to_theta(np.clip(u, 0, 1)))); return int(r["zone"][0]), float(r["width"][0]), float(r["neck"][0])
def sliders_to_theta(f): return np.clip(BASE*np.array([10**x if not IS_EXP[i] else 4**x for i, x in enumerate(f)]), LO, HI)
def theta_to_sliders(th): return [float(np.clip(np.log10(th[i]/BASE[i]), -1, 1)) if not IS_EXP[i] else float(np.clip(np.log(th[i]/BASE[i])/np.log(4), -.6, .6)) for i in range(14)]

# ---------- 1: explorador ----------
def explorer(*f):
    th = sliders_to_theta(f); z, w, nk = verdict(to_unit(th)); fig, ax = plt.subplots(figsize=(6.2, 4.2)); plot_diagram(ax, th, f"Clasificador: {zname(z)}"); ax.legend(fontsize=7); plt.tight_layout()
    return fig, f"**{zname(z)}**" + (f" · ancho de Isola = {w:.0f}" if z == 1 else "") + (f" · cuello del Hongo = {nk:.0f}" if z == 2 else "") + ("" if valid_mask(th)[0] else "  \n⚠️ (gb0+gb1)/kb > X_MAX: B puede exceder el tope de la malla del clasificador; la zona podría estar truncada.")
def find_example(zone, seed):
    rng = np.random.default_rng(int(seed)); k = ZIDX[zone]
    for _ in range(60):
        u = rng.random((1500, 14)); u = u[valid_mask(to_theta(u))]; idx = np.nonzero(classify_batch(to_theta(u))["zone"] == k)[0]
        if len(idx): return theta_to_sliders(to_theta(u[idx[0]][None])[0])
    raise gr.Error("No encontré un ejemplo de esa zona (zona rara).")

# ---------- 2: diseño inverso (Dalchau) ----------
def design_run(n_t, t1, t2, t3, t4, init, starts, iters, lr, temp, seed, *f):
    from inverse_design import design_stream, random_starts
    D = np.array([t1, t2, t3, t4][:int(n_t)], float); starts = int(starts)
    if init == "latente (propuesta p(z|D))":
        if not have_model(): raise gr.Error("Para iniciar desde el latente falta atlas.pt (python train.py).")
        _, u0 = api().propose(D, starts, temp, int(seed)); u0 = np.clip(u0, 1e-3, 1-1e-3)
    elif init == "sliders del explorador": u0 = np.repeat(to_unit(sliders_to_theta(f))[None], starts, 0)
    else: u0 = random_starts(starts, int(seed))
    hist = []; best_theta = None
    for h in design_stream(D, u0, iters=int(iters), lr=lr, tol=15.0):
        hist.append((h["loss"], h["err"])); b = int(np.argmin(np.where(np.isfinite(h["err"]), h["err"], 1e9)+1e-3*h["loss"])); best_theta = h["theta"][b]
        if h["it"] % 5 == 0 or h["done"].any() or h["it"] == int(iters):
            fig, ax = plt.subplots(1, 2, figsize=(14, 4.4)); th = h["theta"][b]; plot_diagram(ax[0], th, f"inicio {b}: iteración {h['it']} — zona {zname(h['zone'][b])}", eq=h["eq"][b]); ax[0].legend(fontsize=7)
            for d in D: ax[0].axvline(d, color="k", ls="--", lw=1)
            for p in h["P"][b]: ax[0].plot([p], [ax[0].get_ylim()[0]], "^", color="orange", ms=9)
            L = np.array([x[0] for x in hist]); [ax[1].plot(L[:, j], lw=1, label=f"inicio {j}" if j < 6 else None, color=("tab:green" if h["done"][j] else None)) for j in range(L.shape[1])]
            ax[1].set_yscale("symlog", linthresh=1e-3); ax[1].set_xlabel("iteración"); ax[1].set_ylabel("costo de Dalchau"); ax[1].legend(fontsize=7); plt.tight_layout()
            txt = f"iter {h['it']} · objetivos D = {np.round(D, 0).tolist()} · folds del mejor inicio P = {np.round(h['P'][b], 1).tolist()} · error = {h['err'][b]:.1f} · inicios que cumplen: **{int(h['done'].sum())}/{starts}**"
            yield fig, txt, best_theta; plt.close(fig)
def load_to_explorer(th):
    if th is None: raise gr.Error("Primero corre el diseño inverso.")
    return theta_to_sliders(np.asarray(th))

# ---------- 3: navegador latente ----------
def navigate(*a):
    p6 = np.array(a[:6], float); A = api(); z = A.z_from_p6(p6); u = np.clip(A.theta_from_z(z), 0, 1); th = to_theta(u)[0]; zt, wt, nt = verdict(u[0]); probs, wp = A.predict_from_z(z); nk = A.neck_from_z(z)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2)); d = A.diagram_from_z(z)[0]
    ax[0].imshow(d[0]+0.5*d[1], origin="lower", aspect="auto", extent=[0, EPS_MAX, 0, LOGB_MAX], cmap="Blues"); ax[0].set_title("Diagrama decodificado por el VAE", fontsize=10); ax[0].set_xlabel("ε"); ax[0].set_ylabel("log10(B+1)")
    plot_diagram(ax[1], th, f"Clasificador sobre θ̂(z): {zname(zt)}"); ax[1].legend(fontsize=7)
    ax[2].bar([NAMES[z_] for z_ in ZONES], probs[0], color=[COL[z_] for z_ in ZONES]); ax[2].set_ylim(0, 1); ax[2].set_title("Zona predicha desde z", fontsize=10); ax[2].tick_params(axis="x", labelsize=7)
    for k, zn in enumerate(ZONES): m = A.Z == k; ax[3].scatter(A.pmu[m, 0], A.pmu[m, 1], s=1.5, c=COL[zn], alpha=.25)
    q = A.pca.transform(z)[0]; ax[3].scatter([q[0]], [q[1]], s=200, marker="*", c="k", zorder=5); ax[3].set_title("Posición en el atlas latente (PCA)", fontsize=10); plt.tight_layout()
    return fig, f"Clasificador sobre θ̂: **{zname(zt)}** · ancho predicho {wp[0]*EPS_MAX:.0f} (real {wt:.0f}) · cuello predicho {nk[0]*EPS_MAX:.0f} (real {nt:.0f})"
def goto_zone(zone): return list(map(float, api().p6_centroid(zone)))

# ---------- 4: generar por zona ----------
def generate(zone, temp, seed, n, wdir, ndir):
    A = api(); n = int(n); z = A.sample(zone, n, temp, int(seed))+wdir*A.wdir+ndir*A.ndir; u = np.clip(A.theta_from_z(z), 0, 1); tz = A.validate(u)[0]; k = ZIDX[zone]
    cols = min(n, 3); rows = (n+cols-1)//cols; fig, axs = plt.subplots(rows, cols, figsize=(4.6*cols, 3.4*rows), squeeze=False)
    for i in range(rows*cols):
        ax = axs[i//cols, i % cols]
        if i < n: plot_diagram(ax, to_theta(u[i:i+1])[0], f"pedido {NAMES[zone]} → clasificador: {zname(tz[i])}"+(" ✓" if tz[i] == k else " ✗"))
        else: ax.axis("off")
    plt.tight_layout(); return fig, f"Validez (el clasificador confirma la zona pedida): **{(tz == k).mean():.0%}** de {n}."
# ---------- 5: interpolar ----------
def interp(z0, s0, z1, s1, steps, compare):
    A = api(); steps = int(steps); a_ = A.sample(z0, 1, 0.7, int(s0))[0]; b_ = A.sample(z1, 1, 0.7, int(s1))[0]; Z = A.interpolate(a_, b_, steps); u = np.clip(A.theta_from_z(Z), 0, 1); tz = A.validate(u)[0]
    show = np.unique(np.linspace(0, steps-1, 6).astype(int)); fig, axs = plt.subplots(2 if compare else 1, len(show), figsize=(3.3*len(show), 3.1*(2 if compare else 1)), squeeze=False)
    for j, i in enumerate(show): plot_diagram(axs[0, j], to_theta(u[i:i+1])[0], f"latente t={i/(steps-1):.2f}: {zname(tz[i])}")
    zl = None
    if compare:
        ul = np.linspace(np.clip(A.theta_from_z(a_), 0, 1)[0], np.clip(A.theta_from_z(b_), 0, 1)[0], steps); zl = A.validate(ul)[0]
        for j, i in enumerate(show): plot_diagram(axs[1, j], to_theta(ul[i:i+1])[0], f"lineal en θ t={i/(steps-1):.2f}: {zname(zl[i])}")
    plt.tight_layout(); fig2, ax = plt.subplots(figsize=(5.2, 4.4))
    for k, zn in enumerate(ZONES): m = A.Z == k; ax.scatter(A.pmu[m, 0], A.pmu[m, 1], s=2, c=COL[zn], alpha=.25, label=NAMES[zn])
    P = A.pca.transform(Z); ax.plot(P[:, 0], P[:, 1], "k-", lw=1.5); ax.scatter(P[:, 0], P[:, 1], c=[COL[ZONES[t]] for t in tz], s=30, edgecolor="k", zorder=3); ax.legend(markerscale=4, fontsize=7); ax.set_title("Camino en el atlas latente (PCA)"); plt.tight_layout()
    txt = "Secuencia (latente): `"+" → ".join(ZONES[t] for t in tz)+"`"+("\n\nSecuencia (lineal en θ): `"+" → ".join(ZONES[t] for t in zl)+"`" if zl is not None else ""); return fig, fig2, txt
# ---------- 6: aritmética ----------
def arith(src, dst, alpha, seed, n):
    A = api(); n = int(n); z0 = A.sample(src, n, 0.7, int(seed)); d = A.direction(src, dst); ua = np.clip(A.theta_from_z(z0), 0, 1); ub = np.clip(A.theta_from_z(z0+alpha*d), 0, 1); ta = A.validate(ua)[0]; tb = A.validate(ub)[0]
    cols = min(n, 3); fig, axs = plt.subplots(2, cols, figsize=(4.6*cols, 6.6), squeeze=False)
    for j in range(cols): plot_diagram(axs[0, j], to_theta(ua[j:j+1])[0], f"base {NAMES[src]}: {zname(ta[j])}"); plot_diagram(axs[1, j], to_theta(ub[j:j+1])[0], f"+{alpha:.1f}·({dst}−{src}): {zname(tb[j])}")
    plt.tight_layout(); k = ZIDX[dst]; return fig, f"Con α={alpha:.1f}: **{(tb == k).mean():.0%}** de {n} llegan a {NAMES[dst]} (de {(ta == k).mean():.0%} sin mover)."
# ---------- 7: diagrama -> parámetros (codificador contrastivo) ----------
def retrieve(zone, idx):
    A = api(); import torch, torch.nn.functional as F
    ids = np.nonzero((A.Z == ZIDX[zone]) & A.val)[0]; i = ids[int(idx) % len(ids)]; mu = A.mu[i]; thh = to_theta(np.clip(A.theta_from_z(mu), 0, 1))[0]; tth = to_theta(A.U[i:i+1])[0]; tz = A.validate(A.theta_from_z(mu))[0]
    e = F.normalize(torch.tensor(A.encode_theta(A.U[~A.val][:5000])), dim=1); q = F.normalize(torch.tensor(mu[None]), dim=1); j = int((e@q.T).argmax()); tj = to_theta(A.U[~A.val][j:j+1])[0]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8)); plot_diagram(axs[0], tth, f"diagrama dado ({NAMES[zone]})"); plot_diagram(axs[1], thh, f"θ̂ decodificado desde z: {zname(tz[0])}"); plot_diagram(axs[2], tj, "θ más cercano en el espacio contrastivo (entrenamiento)"); plt.tight_layout()
    return fig, "| parámetro | real | decodificado | recuperado (contrastivo) |\n|---|---|---|---|\n"+"\n".join(f"| {n} | {a:.4g} | {b:.4g} | {c:.4g} |" for n, a, b, c in zip(PARAM_NAMES, tth, thh, tj))

with gr.Blocks(title="Espacio latente de diagramas de bifurcación I1-FFL") as demo:
    gr.Markdown("# Espacio latente de diagramas de bifurcación (I1-FFL)\n"+("✅ Usando **el clasificador** (`my_classifier.py`).\n" if sim.EXTERNAL else f"⚠️ **Modo stand-in** ({sim.EXTERNAL_ERROR}).\n")
        +"Un **VAE** aprende el espacio latente de los diagramas (con codificador de parámetros **contrastivo** y prior condicional p(z|D)); el **diseño inverso** usa el costo diferenciable de Szep, Csikász-Nagy y Dalchau (2021). el clasificador es el juez de todo.")
    with gr.Tab("1 · Explorador del simulador"):
        gr.Markdown("Mueve los 14 parámetros (log respecto al valor base; exponentes de Hill en pasos ×4). **Alimenta la pestaña 2 (inicio 'sliders').** No requiere modelo.")
        with gr.Row():
            with gr.Column():
                sl = [gr.Slider(-0.6 if IS_EXP[i] else -1, 0.6 if IS_EXP[i] else 1, 0, step=0.02, label=PARAM_NAMES[i]+(" (exp.)" if IS_EXP[i] else "")) for i in range(14)]
                with gr.Row(): zs = gr.Dropdown(ZCH, value="I", label="Buscar ejemplo de"); sd = gr.Number(0, label="semilla", precision=0); bt = gr.Button("🎲 Buscar")
            with gr.Column(): out = gr.Plot(); lab = gr.Markdown()
        for s_ in sl: s_.change(explorer, sl, [out, lab], show_progress="hidden", trigger_mode="always_last")
        bt.click(find_example, [zs, sd], sl); demo.load(explorer, sl, [out, lab])
    with gr.Tab("2 · Diseño inverso (Dalchau)"):
        gr.Markdown("**Describe el diagrama por la ubicación de sus bifurcaciones** (como en el artículo): 2 = Isola, 3 = Multiestabilidad, 4 = Hongo. El optimizador (Adam sobre log θ, gradiente por el teorema de la función implícita) busca θ que las produzca; `latente` arranca desde la propuesta del VAE, `aleatorio` es el multi-start del artículo. Línea discontinua = objetivo; triángulo naranja = bifurcación encontrada.")
        with gr.Row(): nt = gr.Radio([2, 3, 4], value=2, label="Nº de bifurcaciones"); t1 = gr.Number(100, label="ε₁"); t2 = gr.Number(400, label="ε₂"); t3 = gr.Number(700, label="ε₃"); t4 = gr.Number(900, label="ε₄")
        with gr.Row(): ini = gr.Radio(["aleatorio", "latente (propuesta p(z|D))", "sliders del explorador"], value="aleatorio", label="Inicio"); st_ = gr.Slider(1, 12, 4, step=1, label="inicios en paralelo"); it_ = gr.Slider(10, 300, 120, step=5, label="iteraciones"); lr_ = gr.Slider(0.01, 0.5, 0.05, step=0.01, label="lr"); tp = gr.Slider(0, 2, 1, step=0.1, label="temperatura (latente)"); sd2 = gr.Number(0, label="semilla", precision=0)
        with gr.Row(): bd = gr.Button("▶ Diseñar", variant="primary"); bl = gr.Button("↩ Cargar el mejor θ en el explorador")
        pd = gr.Plot(); md = gr.Markdown(); best = gr.State(None)
        bd.click(design_run, [nt, t1, t2, t3, t4, ini, st_, it_, lr_, tp, sd2]+sl, [pd, md, best]); bl.click(load_to_explorer, best, sl)
    with gr.Tab("3 · Navegador del espacio latente"):
        gr.Markdown("Mueve las 6 primeras componentes principales de z (o salta al centroide de una zona): se decodifica θ̂ y el clasificador dibuja su diagrama; la estrella muestra dónde estás en el atlas.")
        with gr.Row(): zb = [gr.Button(f"→ {NAMES[z]}") for z in ZONES]
        p6 = [gr.Slider(-6, 6, 0, step=0.05, label=f"PC{i+1}") for i in range(6)]; p4 = gr.Plot(); m4 = gr.Markdown()
        for s_ in p6: s_.change(navigate, p6, [p4, m4], show_progress="hidden", trigger_mode="always_last")
        for b_, z in zip(zb, ZONES): b_.click(lambda z=z: goto_zone(z), None, p6)
    with gr.Tab("4 · Generar por zona"):
        gr.Markdown("Muestreo en el latente (GMM por zona). **Temperatura** = diversidad; **holgura/cuello** = movimiento a lo largo de las direcciones lineales de ancho de Isola / cuello de Hongo.")
        with gr.Row(): zg = gr.Dropdown(ZCH, value="I", label="Zona"); tg = gr.Slider(0.2, 2, 1, step=0.1, label="Temperatura"); sg = gr.Number(0, label="Semilla", precision=0); ng = gr.Slider(1, 6, 3, step=1, label="N"); wg = gr.Slider(-3, 3, 0, step=0.25, label="Holgura (ancho Isola)"); nkg = gr.Slider(-3, 3, 0, step=0.25, label="Cuello (Hongo)")
        bg = gr.Button("Generar", variant="primary"); pg = gr.Plot(); mg = gr.Markdown(); bg.click(generate, [zg, tg, sg, ng, wg, nkg], [pg, mg])
    with gr.Tab("5 · Interpolar"):
        with gr.Row(): z0 = gr.Dropdown(ZCH, value="H", label="Inicio"); s0 = gr.Number(1, label="semilla", precision=0); z1 = gr.Dropdown(ZCH, value="I", label="Final"); s1 = gr.Number(2, label="semilla", precision=0); st = gr.Slider(11, 41, 21, step=2, label="Pasos"); cp = gr.Checkbox(True, label="Comparar con la recta en θ")
        bi = gr.Button("Interpolar", variant="primary"); pi = gr.Plot(); pm = gr.Plot(); mi = gr.Markdown(); bi.click(interp, [z0, s0, z1, s1, st, cp], [pi, pm, mi])
    with gr.Tab("6 · Aritmética latente"):
        with gr.Row(): sa = gr.Dropdown(ZCH, value="H", label="Base"); da = gr.Dropdown(ZCH, value="I", label="Destino"); aa = gr.Slider(0, 2, 1, step=0.1, label="α"); ea = gr.Number(0, label="semilla", precision=0); na = gr.Slider(3, 6, 3, step=3, label="N")
        ba = gr.Button("Aplicar", variant="primary"); pa = gr.Plot(); ma = gr.Markdown(); ba.click(arith, [sa, da, aa, ea, na], [pa, ma])
    with gr.Tab("7 · Diagrama → parámetros"):
        gr.Markdown("Toma un diagrama de validación, lo codifica a z y recupera θ de dos maneras: decodificando z y buscando el θ más cercano en el espacio **contrastivo**.")
        with gr.Row(): zn_ = gr.Dropdown(ZCH, value="H", label="Zona"); ix = gr.Slider(0, 200, 0, step=1, label="Índice (validación)")
        bn = gr.Button("Recuperar", variant="primary"); pn = gr.Plot(); tn = gr.Markdown(); bn.click(retrieve, [zn_, ix], [pn, tn])
if __name__ == "__main__": demo.launch(theme=gr.themes.Soft())
