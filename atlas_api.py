"""API de alto nivel: cargar modelo, generar por zona, interpolar, aritmetica latente, validar con simulador."""
import numpy as np, torch
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from model import *
from sim import *

class AtlasAPI:
    def __init__(s, ckpt="atlas.pt", data="dataset.npz"):
        s.m=Atlas(); s.m.load_state_dict(torch.load(ckpt,map_location="cpu")); s.m.eval()
        D=np.load(data); s.U=D["u"]; s.Z=D["zone"]; s.W=D["width"]; s.X=D["diagram"]
        s.NK=D["neck"]; s.SP=D["spec"]; val=D["val"].astype(bool); s.val=val
        with torch.no_grad():
            s.mu=np.concatenate([s.m.encode(torch.tensor(s.X[i:i+1000],dtype=torch.float32))[0].numpy() for i in range(0,len(s.X),1000)])
        s.gmm={}
        for k in range(5):
            tr=s.mu[(s.Z==k)&~val]
            s.gmm[k]=GaussianMixture(min(4,max(1,len(tr)//50)),covariance_type="full",reg_covar=1e-4,random_state=0).fit(tr)
        s.cent={k:s.mu[(s.Z==k)&~val].mean(0) for k in range(5)}
        # direccion lineal de 'holgura' (ancho de Isola) en el latente
        im=(s.Z==ZIDX["I"])&~val
        r=Ridge(1.0).fit(s.mu[im],s.W[im]); s.wdir=r.coef_/np.linalg.norm(r.coef_)
        hm=(s.Z==ZIDX["H"])&~val
        if hm.sum()>10: r2=Ridge(1.0).fit(s.mu[hm],s.NK[hm]); s.ndir=r2.coef_/np.linalg.norm(r2.coef_)
        else: s.ndir=np.zeros(ZD)
        s.pca=PCA(2).fit(s.mu); s.pmu=s.pca.transform(s.mu)
        s.pca6=PCA(6).fit(s.mu); s.p6=s.pca6.transform(s.mu)
    # --- especificacion de Dalchau: D = ubicaciones de bifurcacion (eps) -> propuestas de z / theta
    @torch.no_grad()
    def propose(s,D,n=8,temp=1.0,seed=0):
        """D: lista de ubicaciones objetivo (eps). Muestrea z ~ p(z|D) (prior condicional) y decodifica theta_hat (unitario)."""
        sp=-np.ones((1,6),np.float32); d=np.sort(np.asarray(D,float))[:6]/EPS_MAX; sp[0,:len(d)]=d
        ms,lv=s.m.spec(spec_features(torch.tensor(sp))).chunk(2,-1); sd=torch.exp(0.5*lv.clamp(-6,3))
        g=torch.Generator().manual_seed(int(seed)); z=ms+temp*sd*torch.randn(n,ZD,generator=g)
        return z.numpy(), s.m.dth(z).numpy()
    @torch.no_grad()
    def encode_theta(s,u): return s.m.eth(torch.tensor(np.atleast_2d(u),dtype=torch.float32)).numpy()
    # --- decodificacion
    @torch.no_grad()
    def theta_from_z(s,z):
        return s.m.dth(torch.tensor(np.atleast_2d(z),dtype=torch.float32)).numpy()   # espacio unitario
    @torch.no_grad()
    def diagram_from_z(s,z):
        return torch.sigmoid(s.m.decode_x(torch.tensor(np.atleast_2d(z),dtype=torch.float32))).numpy()
    @torch.no_grad()
    def predict_from_z(s,z):
        z=torch.tensor(np.atleast_2d(z),dtype=torch.float32)
        return s.m.zone(z).softmax(1).numpy(), s.m.wid(z).squeeze(-1).numpy()
    @torch.no_grad()
    def neck_from_z(s,z): return s.m.neck(torch.tensor(np.atleast_2d(z),dtype=torch.float32)).squeeze(-1).numpy()
    def z_from_p6(s,p): return s.pca6.inverse_transform(np.atleast_2d(p))
    def p6_centroid(s,zone): return s.pca6.transform(s.cent[ZIDX[zone]][None])[0]
    # --- control creativo
    def sample(s,zone,n=1,temp=1.0,seed=0):
        """muestreo condicional por zona: GMM sobre z de esa zona; temp escala la desviacion."""
        k=ZIDX[zone] if isinstance(zone,str) else zone
        g=s.gmm[k]; rng=np.random.default_rng(seed)
        comp=rng.choice(len(g.weights_),size=n,p=g.weights_); z=np.zeros((n,ZD))
        for c in range(len(g.weights_)):
            idx=np.nonzero(comp==c)[0]
            if len(idx): z[idx]=rng.multivariate_normal(g.means_[c],g.covariances_[c]*temp**2,len(idx))
        return z
    def interpolate(s,z0,z1,steps=21): 
        a=np.linspace(0,1,steps)[:,None]; return (1-a)*z0+a*z1
    def direction(s,src,dst): return s.cent[ZIDX[dst]]-s.cent[ZIDX[src]]
    # --- validacion con el simulador (verdad de referencia)
    def validate(s,theta_unit):
        r=classify_batch(to_theta(np.clip(theta_unit,0,1))); return r["zone"],r["width"],r["diagram"]
