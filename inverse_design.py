"""Diseno inverso a la Dalchau et al. (arXiv:2106.04243): dado D = ubicaciones de bifurcacion deseadas, encontrar theta cuyo
diagrama las tenga. Descenso por gradiente (Adam) sobre w, theta = exp(LOGLO + sigmoid(w) (LOGHI-LOGLO)) (dentro de la caja, espacio log como el articulo)
con el costo diferenciable de bifurcation_cost.py. El inicio puede ser: aleatorio (multi-start del articulo) o la PROPUESTA del espacio
latente (prior condicional p(z|D) del VAE) -> inicio amortizado."""
import numpy as np, torch
import sim
from sim import *
from bifurcation_cost import bif_cost, fold_locations
_LO, _HI = torch.tensor(LOGLO), torch.tensor(LOGHI)

def theta_from_w(w): return torch.exp(_LO+torch.sigmoid(w)*(_HI-_LO))
def w_from_unit(u): u = np.clip(u, 1e-3, 1-1e-3); return np.log(u/(1-u))
def random_starts(n, seed=0):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        u = rng.random(14)
        if valid_mask(to_theta(u))[0]: out.append(u)
    return np.array(out)
def match_error(P, D):
    """max |P_i - D_i| si |P|=|D| (ordenados); inf en otro caso."""
    D = np.sort(np.asarray(D, float)); P = np.sort(np.asarray(P, float)); return float(np.abs(P-D).max()) if len(P) == len(D) else float("inf")

def design_stream(D, init_unit, iters=120, lr=0.05, tol=15.0):
    """Generador: en cada iteracion produce dict(it, theta[B,14], zone[B], P (lista), err[B], loss[B], done[B], eq (lista)).
    Los inicios que ya cumplen (|P|=|D| y error <= tol) se congelan."""
    B = len(init_unit); w = torch.tensor(w_from_unit(np.asarray(init_unit, float)), requires_grad=True); opt = torch.optim.Adam([w], lr)
    done = np.zeros(B, bool); first = np.full(B, -1); best_err = np.full(B, np.inf); best_theta = None
    for it in range(iters+1):
        theta = theta_from_w(w); r = sim.analyze_batch(theta.detach().numpy()); tot = 0.0; P = []; err = np.zeros(B); loss = np.zeros(B)
        for b in range(B):
            l, info = bif_cost(theta[b], r["eq"][b], D); tot = tot+l*(0.0 if done[b] else 1.0); P.append(info["P"]); err[b] = match_error(info["P"], D); loss[b] = float(l)
            if err[b] <= tol and not done[b]: done[b] = True; first[b] = it
        th_np = theta.detach().numpy().copy()
        if best_theta is None: best_theta = th_np.copy()
        for b in range(B):
            if err[b] < best_err[b]: best_err[b] = err[b]; best_theta[b] = th_np[b]    # theta del mejor/primer exito (no se pierde si luego deriva)
        bt = np.where(np.isfinite(best_err)[:, None], best_theta, th_np)
        yield dict(it=it, best_theta=bt, theta=th_np, zone=r["zone"].copy(), P=P, err=err, loss=loss, done=done.copy(), first=first.copy(), eq=r["eq"])
        if it == iters or done.all(): break
        w_prev = w.detach().clone(); opt.zero_grad(); tot.backward(); w.grad = torch.nan_to_num(w.grad); opt.step()
        with torch.no_grad(): w[torch.tensor(done)] = w_prev[torch.tensor(done)]       # congelar: el momentum de Adam no mueve los que ya cumplen

def design(D, init_unit, **kw):
    last = None; hist = []
    for h in design_stream(D, init_unit, **kw): last = h; hist.append((h["loss"], h["err"]))
    return last, hist
