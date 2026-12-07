"""Entrena el VAE de diagramas con:  reconstruccion del diagrama + KL, cabezas (theta, zona, ancho de Isola, cuello de Hongo),
codificador de PARAMETROS alineado por aprendizaje CONTRASTIVO (InfoNCE simetrico, estilo CLIP) con el codificador del diagrama,
y un PRIOR CONDICIONAL p(z | D) donde D = ubicaciones de bifurcacion (especificacion de Dalchau et al.).
Uso: python train.py [epocas=60]"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from model import *
torch.manual_seed(0); np.random.seed(0)
D = np.load("dataset.npz"); dev = "cuda" if torch.cuda.is_available() else "cpu"; print("dispositivo", dev)
X = torch.tensor(D["diagram"], dtype=torch.float32); U = torch.tensor(D["u"]); Z = torch.tensor(D["zone"]).long(); W = torch.tensor(D["width"]); NK = torch.tensor(D["neck"]); SP = torch.tensor(D["spec"])
# resolucion: suavizado 3x3 de la imagen binaria (objetivo mas informativo que pixeles aislados)
k = torch.tensor([[1., 2, 1], [2, 4, 2], [1, 2, 1]])/16; k = k[None, None].repeat(2, 1, 1, 1)
X = torch.cat([torch.clamp(F.conv2d(X[i:i+2000], k, padding=1, groups=2)*4, 0, 1) for i in range(0, len(X), 2000)])
val = torch.tensor(D["val"]); vi, ti = torch.nonzero(val).squeeze(1).to(dev), torch.nonzero(~val).squeeze(1).to(dev)
X, U, Z, W, NK, SP = [v.to(dev) for v in (X, U, Z, W, NK, SP)]
m = Atlas().to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 60; BS = 128
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EP*((len(ti)+BS-1)//BS))
cw = (1/torch.bincount(Z[ti]).float()); cw = cw/cw.mean(); posw = torch.tensor(6.0, device=dev)
def bce(a, b): return F.binary_cross_entropy_with_logits(a, b, pos_weight=posw, reduction="none").sum((1, 2, 3)).mean()/100
def clip_loss(mu, e):
    lg = m.logit_scale.exp().clamp(max=100)*F.normalize(mu, dim=1)@F.normalize(e, dim=1).T; lab = torch.arange(len(mu), device=dev)
    return 0.5*(F.cross_entropy(lg, lab)+F.cross_entropy(lg.T, lab))
def losses(idx, beta):
    x, u, z, w, nk_, sp = X[idx], U[idx], Z[idx], W[idx], NK[idx], SP[idx]
    mu, lv, zz, xr, ur, zl, wr, nkr = m(x)
    rec = bce(xr, x); kl = (-0.5*(1+lv-mu**2-lv.exp()).sum(1)).mean()
    lth = F.mse_loss(ur, u)*20; lz = F.cross_entropy(zl, z, weight=cw); lw = F.mse_loss(wr, w)*10+F.mse_loss(nkr, nk_)*10
    e = m.eth(u); lclip = clip_loss(mu, e); lal = F.mse_loss(e, mu.detach())*0.3          # contrastivo + alineacion de escala
    lx2 = bce(m.decode_x(e), x)*0.5                                                      # theta -> diagrama
    ms, lvs = m.spec(spec_features(sp)).chunk(2, -1); lvs = lvs.clamp(-6, 3)
    lspec = (0.5*(lvs+(mu.detach()-ms)**2/lvs.exp())).sum(1).mean()*0.05                 # prior condicional p(z|D)
    tot = rec+beta*kl+lth+lz+lw+lclip+lal+lx2+lspec
    return tot, dict(rec=rec.item(), kl=kl.item(), th=lth.item()/20, zone=lz.item(), clip=lclip.item(), spec=lspec.item())
@torch.no_grad()
def retrieval(idx):
    mu, _ = m.encode(X[idx]); e = m.eth(U[idx]); S = F.normalize(e, dim=1)@F.normalize(mu, dim=1).T; r = S.argsort(1, descending=True)
    pos = torch.arange(len(idx), device=dev)[:, None]; return (r[:, :1] == pos).any(1).float().mean().item(), (r[:, :5] == pos).any(1).float().mean().item()
t0 = time.time()
for ep in range(EP):
    m.train(); beta = 0.05*min(1, (ep+1)/10); p = ti[torch.randperm(len(ti), device=dev)]; agg = {}
    for i in range(0, len(p), BS):
        if len(p[i:i+BS]) < 8: continue
        tot, d = losses(p[i:i+BS], beta); opt.zero_grad(); tot.backward(); opt.step(); sched.step()
        for k_, v in d.items(): agg[k_] = agg.get(k_, 0)+v
    nb = (len(p)+BS-1)//BS
    if ep % 4 == 3 or ep == EP-1:
        m.eval()
        with torch.no_grad():
            mu, _ = m.encode(X[vi]); acc = (m.zone(mu).argmax(1) == Z[vi]).float().mean().item(); r2 = 1-((m.dth(mu)-U[vi])**2).mean().item()/U[vi].var(0).mean().item()
        r1, r5 = retrieval(vi[:1000])
        print(ep+1, {k_: round(v/nb, 3) for k_, v in agg.items()}, "val: zona=%.3f R2(theta)=%.3f | retrieval diag->theta @1=%.2f @5=%.2f (de 1000)" % (acc, r2, r1, r5), "%.0fs" % (time.time()-t0), flush=True)
torch.save({k_: v.cpu() for k_, v in m.state_dict().items()}, "atlas.pt"); print("guardado atlas.pt")
