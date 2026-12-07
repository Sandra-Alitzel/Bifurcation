"""Costo diferenciable de Szep, Csikasz-Nagy y Dalchau (NeurIPS 2021, arXiv:2106.04243) para TU dinamica escalar.

Sistema:  dx/dt = F(x, eps; theta)  (dynamics.py), control p = eps, N = 1  =>  det J = dF/dx.
Bifurcaciones (saddle-node / folds): G(x, eps; theta) = (F, F_x) = 0.
Costo:  L = E(theta, D) - (|D| - |P|) log(Psi)  (+ penalizacion de regimen valido)
  E  = (1/|D|) sum_{p0 in D} [ prod_{p in P(theta)} |p - p0| ]^(1/|P|)       (media geometrica, como en el articulo)
  Psi= integral de la medida de bifurcacion phi = 1/(1+|det J / (d detJ/ds)|) sobre la curva de equilibrios F=0 (s = longitud de arco).
Gradiente de la ubicacion de cada fold por el TEOREMA DE LA FUNCION IMPLICITA (sin derivar a traves del solver):
  d(eps*)/d(theta) = -[ (dG/d(x,eps))^-1 dG/dtheta ]_eps ,  implementado con autograd evaluando G(z*, theta) con z* fija.
El solver (aqui: la malla de tu clasificador + Newton sobre G) solo se usa en el paso hacia delante.
Aproximacion respecto al articulo: Psi se evalua en los puntos de la curva muestreados por el clasificador (malla eps de paso 10) y
NO incluye el termino de deformacion del dominio (Leibniz); sirve como recocido heuristico hacia regimenes con bifurcaciones.
"""
import numpy as np, torch
from torch.func import grad, jacrev, vmap
from sim import EPS_MAX, X_CAP
_F64 = torch.float64      # float64 explicito (NO se cambia el dtype global: el VAE usa float32)
EPS_STEP = 10.0

def F_torch(x, e, th):
    """Misma funcion que dynamics.dinamica_vec, en el dominio logaritmico (estable y diferenciable). th = [sb,nsb,sa0,nsa,ga0,ga1,ka,ab,nab,gb0,gb1,kb,bb0,nbb]."""
    sb, nsb, sa0, nsa, ga0, ga1, ka, ab, nab, gb0, gb1, kb, bb0, nbb = [th[i] for i in range(14)]
    lx = torch.log(x.clamp_min(1e-12)); le = torch.log(e.clamp_min(1e-9))
    act_e = torch.sigmoid(nsb*(le-torch.log(sb))); act_x = torch.sigmoid(nbb*(lx-torch.log(bb0)))
    g_eff = (ga0+ga1*torch.sigmoid(nsa*(le-torch.log(sa0))))/ka
    inh = torch.sigmoid(-nab*(torch.log(g_eff)-torch.log(ab)))
    return gb0 + gb1*act_e*act_x*inh - kb*x

_Fx = grad(F_torch, argnums=0)
def _G(z, th):
    """G(z, theta) con z = (log x, log eps): filas escaladas, G = (F/(gb0+gb1), F_x/kb). Los ceros son los folds."""
    x, e = torch.exp(z[0]), torch.exp(z[1])
    return torch.stack([F_torch(x, e, th)/(th[9]+th[10]), _Fx(x, e, th)/th[11]])
_JGz = jacrev(_G, argnums=0)
_vG = vmap(_G); _vJ = vmap(_JGz)
_Fe = grad(F_torch, argnums=1); _Fxx = grad(_Fx, argnums=0); _Fxe = grad(_Fx, argnums=1)
def _phi_terms(x, e, th): return _Fx(x, e, th), _Fe(x, e, th), _Fxx(x, e, th), _Fxe(x, e, th)
_vphi = vmap(_phi_terms, in_dims=(0, 0, None))

# ---------------- guesses de folds: barrido fino propio en (eps, x) ----------------
_GRID = {}
def _grid(d_eps=2.0, nx=600):
    k = (d_eps, nx)
    if k not in _GRID: _GRID[k] = (torch.arange(0.0, EPS_MAX+d_eps, d_eps, dtype=_F64), torch.logspace(-3, np.log10(X_CAP*1.05), nx, dtype=_F64))
    return _GRID[k]

def _roots_at(Fv, d, xs, k):
    j = torch.nonzero(d[k] != 0).squeeze(1)
    if len(j) == 0: return np.zeros(0), np.zeros(0, bool)
    f0, f1 = Fv[k, j], Fv[k, j+1]; x0, x1 = xs[j], xs[j+1]
    return (x0-f0*(x1-x0)/(f1-f0)).numpy(), (d[k, j] < 0).numpy()

def fold_guesses(theta, d_eps=2.0, nx=600):
    """Barrido fino de F en (eps, x) (paso de eps como el de tu clasificador). Donde cambia el NUMERO TOTAL de raices
    (en 2) nace/muere un par (estable,inestable) = un fold. El par nuevo se identifica ALINEANDO las raices de ambos lados
    (el par que, al quitarlo, deja las raices restantes emparejadas con las del otro lado). Devuelve [(x0, eps0)]."""
    th = torch.as_tensor(theta, dtype=torch.float64).detach(); ev, xs = _grid(d_eps, nx)
    with torch.no_grad():
        Fv = F_torch(xs[None, :], ev[:, None], th); sg = torch.sign(Fv); d = sg[:, 1:]-sg[:, :-1]
    cnt = (d != 0).sum(1).numpy(); out = []
    for i in np.nonzero(np.diff(cnt))[0]:
        big, small = (i, i+1) if cnt[i] > cnt[i+1] else (i+1, i)
        if cnt[big]-cnt[small] != 2: continue
        rb, sb_ = _roots_at(Fv, d, xs, big); rs, _ = _roots_at(Fv, d, xs, small)
        best = None
        for k in range(len(rb)-1):
            if sb_[k] == sb_[k+1]: continue
            rest = np.delete(rb, [k, k+1]); cost = float(np.abs(np.log(np.maximum(rest, 1e-9))-np.log(np.maximum(rs, 1e-9))).sum()) if len(rs) else 0.0
            if best is None or cost < best[0]: best = (cost, k)
        if best is None: continue
        k = best[1]; out.append((float(0.5*(rb[k]+rb[k+1])), float(0.5*(ev[i]+ev[i+1]))))
    return out

def refine_folds(guesses, theta, iters=40):
    """Newton amortiguado (busqueda de linea) sobre G en coordenadas (log x, log eps). Devuelve (Z [K,2]=(x, eps) en unidades reales, mascara ok)."""
    if not len(guesses): return torch.zeros(0, 2, dtype=_F64), torch.zeros(0, dtype=torch.bool)
    th = torch.as_tensor(theta, dtype=torch.float64).detach(); g = torch.tensor(guesses, dtype=torch.float64)
    z = torch.log(g.clamp_min(1e-6)); TH = th.expand(len(z), 14); nrm = lambda zz: _vG(zz, TH).norm(dim=1)
    for _ in range(iters):
        Gv = _vG(z, TH)
        if torch.isfinite(Gv).all() and Gv.abs().max() < 1e-10: break
        try: dz = torch.linalg.solve(_vJ(z, TH), Gv.unsqueeze(-1)).squeeze(-1)
        except Exception: break
        dz = torch.nan_to_num(dz).clamp(-0.7, 0.7); n0 = Gv.norm(dim=1); best, bn = z, n0; pend = torch.ones(len(z), dtype=torch.bool)
        for al in (1.0, 0.5, 0.2, 0.05):              # busqueda de linea: solo se prueban pasos menores si el anterior no mejoro
            zc = z-al*dz; nc = torch.nan_to_num(nrm(zc), nan=1e30); better = (nc < bn) & pend
            best = torch.where(better[:, None], zc, best); bn = torch.where(better, nc, bn); pend = pend & ~better
            if not pend.any(): break
        z = best
    Gv = _vG(z, TH); ok = torch.isfinite(Gv).all(1) & (Gv.abs().max(1).values < 1e-7)
    Z = torch.exp(z); ok &= (Z[:, 1] > 1e-3) & (Z[:, 1] < EPS_MAX) & (Z[:, 0] > 1e-5)
    keep = torch.ones(len(Z), dtype=torch.bool)
    for a_ in range(len(Z)):
        for b_ in range(a_):
            if keep[b_] and ok[b_] and abs(Z[a_, 1]-Z[b_, 1]) < 0.2 and abs(Z[a_, 0]-Z[b_, 0]) < 1e-3*max(float(Z[a_, 0]), 1): keep[a_] = False
    return Z, ok & keep

def fold_locations(theta, eq=None):
    """P(theta): ubicaciones (eps) de los folds, ordenadas, sin gradiente. Devuelve np.array."""
    Z, ok = refine_folds(fold_guesses(theta), theta); return np.sort(Z[ok, 1].numpy())

# ---------------- medida de bifurcacion Psi y costo ----------------
def log_psi(theta, eq):
    """log Psi, Psi = media de phi = 1/(1+|det J / (d detJ/ds)|) sobre los puntos de la curva de equilibrios (diferenciable en theta).
    Se calcula en el dominio logaritmico (logsumexp): lejos de una bifurcacion Psi ~ 1e-11 y un clamp anularia el gradiente."""
    if len(eq) == 0: return None
    x = torch.as_tensor(eq[:, 1], dtype=_F64).clamp_min(1e-6); e = torch.as_tensor(eq[:, 0], dtype=_F64).clamp_min(1e-3)
    Fx, Fe, Fxx, Fxe = _vphi(x, e, theta); n = torch.sqrt(Fx**2+Fe**2)+1e-30
    dFx_ds = Fxx*(-Fe/n)+Fxe*(Fx/n); ratio = Fx.abs()/(dFx_ds.abs()+1e-30)
    return torch.logsumexp(-torch.log1p(ratio), 0)-np.log(len(x))

def regime_penalty(theta):
    cap = (theta[9]+theta[10])/theta[11]; return torch.relu(torch.log(cap/X_CAP))**2

def bif_cost(theta, eq, D, norm=EPS_MAX):
    """theta: tensor (14,) con grad. eq: nube de equilibrios (numpy). D: lista de ubicaciones objetivo (eps).
    Devuelve (loss, info)."""
    th_d = theta.detach(); Z, ok = refine_folds(fold_guesses(th_d), th_d); Zs = Z[ok]
    D_t = torch.as_tensor(np.asarray(D, float), dtype=torch.float64)
    if len(Zs):
        zs = torch.log(Zs); G_now = _vG(zs, theta.expand(len(zs), 14)); Jz = _vJ(zs, th_d.expand(len(zs), 14))
        corr = torch.linalg.solve(Jz, G_now.unsqueeze(-1)).squeeze(-1)
        P = torch.exp(zs[:, 1] - corr[:, 1])                           # IFT: valor = eps*, gradiente = d eps*/d theta
        logd = torch.log((P[None, :]-D_t[:, None]).abs()/norm + 1e-6)  # [|D|,|P|]
        E = torch.exp(logd.mean(1)).mean()
    else: P = torch.zeros(0, dtype=_F64); E = torch.zeros((), dtype=_F64)
    lp = log_psi(theta, eq); coef = len(D_t)-len(P)
    loss = E + (-coef*lp if (lp is not None and coef != 0) else 0.0) + 0.5*regime_penalty(theta)
    return loss, dict(P=np.sort(P.detach().numpy()), E=float(E), logpsi=None if lp is None else float(lp), nP=len(P))
