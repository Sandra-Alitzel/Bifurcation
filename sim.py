"""Constantes del problema + simulador/clasificador de REEMPLAZO (stand-in) + gancho a tu clasificador.

Contrato (lo implementa my_classifier.py con TU clasificador):
  classify_batch(theta[N,14]) -> dict(zone[N], width[N], neck[N], diagram[N,2,64,64])
  equilibria_batch(theta[N,14]) -> lista de N arreglos [M,3] = (eps, B, estable) sobre la malla eps = 0,10,...,1500
  analyze_batch(theta[N,14])   -> dict(zone,width,neck,spec[N,6],diagram,eq)   (todo en una pasada)
  spec = ubicaciones (eps/1500) donde cambia el nº de equilibrios ESTABLES (tus 'cambios'), ordenadas, relleno -1, hasta 6
Zonas (enteros): 0=E equilibrio, 1=I isola, 2=H hongo, 3=M multiestabilidad, 4=N otro.
width = ancho de la Isola en unidades de eps (0 si no es Isola); neck = cuello del Hongo en eps (0 si no es Hongo).
"""
import numpy as np, warnings

PARAM_NAMES = ["sb","nsb","sa0","nsa","ga0","ga1","ka","ab","nab","gb0","gb1","kb","bb0","nbb"]
BASE = np.array([50, 8, 200, 3, 3, 20, 0.01, 750, 8, 4, 70, 0.07, 116, 8], float)
IS_EXP = np.array([0,1,0,1,0,0,0,0,1,0,0,0,0,1], bool)   # exponentes de Hill
# caja de muestreo extendida (Tabla 3): 1/10x..10x (exponentes: 1/4x..4x)
LO = np.where(IS_EXP, BASE/4, BASE/10)
HI = np.where(IS_EXP, BASE*4, BASE*10)
LOGLO, LOGHI = np.log(LO), np.log(HI)

EPS_MAX, N_EPS = 1500.0, 151                 # malla comun de eps (paso 10)
EPS = np.linspace(0, EPS_MAX, N_EPS)
N_B = 256
ZONES = ["E","I","H","M","N"]
ZIDX = {z:i for i,z in enumerate(ZONES)}
IMG = 64                                      # diagrama como imagen: x=eps, y=log10(B+1)
LOGB_MAX = 3.5                                # log10(2001)=3.30 (X_MAX=2000 de tu clasificador)

def to_theta(u):  return np.exp(LOGLO + np.asarray(u)*(LOGHI-LOGLO))     # [0,1]^14 -> parametros
def to_unit(theta): return (np.log(theta)-LOGLO)/(LOGHI-LOGLO)

# ============================ STAND-IN (modelo de reemplazo) ============================
def hill_act(x, K, n):
    xn = x**n; return xn/(K**n + xn)

def rhs_B(B, eps, th):
    """Misma formula que dynamics.dinamica_vec (tu modelo): A reprime a B (incoherente), la senal activa a B, B se autoactiva."""
    sb,nsb,sa0,nsa,ga0,ga1,ka,ab,nab,gb0,gb1,kb,bb0,nbb = th
    g_eff = (ga0 + ga1*hill_act(eps, sa0, nsa))/ka
    inh = 1.0/(1.0 + (g_eff/ab)**nab)
    return gb0 + gb1*hill_act(eps, sb, nsb)*hill_act(B, bb0, nbb)*inh - kb*B

def _standin_chunk(th, want_eq=True):
    n=len(th); p=[th[:,i][:,None,None] for i in range(14)]
    bmax=(p[9]+p[10])/p[11]*1.05; t=np.linspace(0,1,N_B)[None,None,:]; B=1e-3+t**2*(bmax-1e-3)
    f=rhs_B(B,EPS[None,:,None],p); d=np.sign(f)[...,1:]-np.sign(f)[...,:-1]
    stable=d<0; unst=d>0; ns=stable.sum(-1); dE=EPS[1]-EPS[0]
    ch=(ns[:,1:]!=ns[:,:-1]).sum(1)
    zone=np.full(n,ZIDX["N"]); zone[ch==0]=0; zone[ch==2]=1; zone[ch==4]=2; zone[ch==3]=3
    width=np.zeros(n); neck=np.zeros(n)
    for k in np.nonzero((zone==1)|(zone==2))[0]:
        idx=np.nonzero(np.diff(ns[k]))[0]
        if zone[k]==1: width[k]=(idx[-1]-idx[0])*dE
        else: neck[k]=(idx[2]-idx[1])*dE
    Bm=np.broadcast_to(0.5*(B[...,1:]+B[...,:-1]),stable.shape); Bm1=np.broadcast_to(B[...,1:],stable.shape); Bm0=np.broadcast_to(B[...,:-1],stable.shape)
    diagram=np.zeros((n,2,IMG,IMG),np.float32); ebin=np.minimum((EPS/EPS_MAX*IMG).astype(int),IMG-1)
    yb=np.clip((np.log10(Bm+1)/LOGB_MAX*IMG).astype(int),0,IMG-1)
    for k in range(n):
        ii,jj=np.nonzero(stable[k]); diagram[k,0,yb[k][ii,jj],ebin[ii]]=1
        ii,jj=np.nonzero(unst[k]);   diagram[k,1,yb[k][ii,jj],ebin[ii]]=1
    spec=-np.ones((n,6))
    for k in range(n):
        idx=np.nonzero(np.diff(ns[k]))[0][:6]; spec[k,:len(idx)]=0.5*(EPS[idx]+EPS[idx+1])/EPS_MAX
    eq=[]
    if want_eq:
        nz=np.nonzero(d)   # (i,e,j)
        i,e,j=nz; f0=f[i,e,j]; f1=f[i,e,j+1]; B0=B[i,0,j]; B1=B[i,0,j+1]
        root=B0-f0*(B1-B0)/(f1-f0); st=(d[i,e,j]<0).astype(np.float32)
        cuts=np.searchsorted(i,np.arange(n+1))
        eq=[np.stack([EPS[e[cuts[k]:cuts[k+1]]],root[cuts[k]:cuts[k+1]],st[cuts[k]:cuts[k+1]]],1).astype(np.float32) for k in range(n)]
    return zone,width,neck,diagram,eq,spec

def analyze_batch_standin(theta, chunk=64):
    theta=np.asarray(theta,float); out=dict(zone=[],width=[],neck=[],diagram=[],eq=[],spec=[])
    for s in range(0,len(theta),chunk):
        z,w,nk,d,eq,sp=_standin_chunk(theta[s:s+chunk])
        out["spec"].append(sp); out["zone"].append(z); out["width"].append(w); out["neck"].append(nk); out["diagram"].append(d); out["eq"]+=eq
    return {k:(v if k=="eq" else np.concatenate(v)) for k,v in out.items()}
def classify_batch_standin(theta, chunk=64):
    r=analyze_batch_standin(theta,chunk); r.pop("eq"); return r
def equilibria_batch_standin(theta, chunk=64): return analyze_batch_standin(theta,chunk)["eq"]

# ---- regimen valido: B <= (gb0+gb1)/kb  =>  si ese tope <= X_CAP la malla en x de tu clasificador cubre TODOS los equilibrios ----
X_CAP = 2000.0
def valid_mask(theta):
    th=np.atleast_2d(theta); return (th[:,9]+th[:,10])/th[:,11] <= X_CAP

# ====================== GANCHO A TU CLASIFICADOR (my_classifier.py) ======================
classify_batch=classify_batch_standin; analyze_batch=analyze_batch_standin; equilibria_batch=equilibria_batch_standin
EXTERNAL=False; EXTERNAL_ERROR=None; _mc=None
try:
    import my_classifier as _mc
    classify_batch=_mc.classify_batch; analyze_batch=_mc.analyze_batch; equilibria_batch=_mc.equilibria_batch; EXTERNAL=True
except Exception as _e:
    _mc=None; EXTERNAL_ERROR=f"{type(_e).__name__}: {_e}"
    warnings.warn("No se pudo cargar my_classifier.py (%s). Se usa el STAND-IN. Coloca classifier.py y dynamics.py junto al proyecto."%EXTERNAL_ERROR)

if __name__=="__main__":
    import time; rng=np.random.default_rng(0); th=to_theta(rng.random((2000,14)))
    t=time.time(); r=analyze_batch(th); dt=time.time()-t
    print("clasificador:", "TUYO" if EXTERNAL else "stand-in", "| %.2f ms/muestra"%(1000*dt/len(th)))
    print({z:round(float((r['zone']==i).mean()),4) for i,z in enumerate(ZONES)}); print("puntos de equilibrio por theta:",np.mean([len(e) for e in r["eq"]]))
