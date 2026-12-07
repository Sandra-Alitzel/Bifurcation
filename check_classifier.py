"""Verifica que tu clasificador cumple el contrato. Uso: python check_classifier.py
(con el mock:  PYTHONPATH=tests/mock python check_classifier.py)"""
import numpy as np, time, sim
from sim import *
print("Clasificador en uso:", "my_classifier.py (tuyo)" if sim.EXTERNAL else "STAND-IN  <- %s"%sim.EXTERNAL_ERROR)
rng=np.random.default_rng(0); th=to_theta(rng.random((300,14)))
t=time.time(); r=sim.analyze_batch(th); dt=time.time()-t
assert r["zone"].shape==(300,) and r["width"].shape==(300,) and r["neck"].shape==(300,)
assert r["diagram"].shape==(300,2,IMG,IMG), r["diagram"].shape
assert 0<=r["zone"].min() and r["zone"].max()<=4
assert len(r["eq"])==300 and all(e.ndim==2 and e.shape[1]==3 for e in r["eq"]), "eq: lista de [M,3] (eps,B,estable)"
e=np.concatenate(r["eq"]); assert np.allclose(np.round(e[:,0]/10)*10, e[:,0]), "eps de eq debe estar en la malla de paso 10"
print("OK contrato. %.1f ms/muestra"%(1000*dt/300))
print("zonas (uniforme en la caja extendida):",{z:round(float((r['zone']==i).mean()),4) for i,z in enumerate(ZONES)})
print("equilibrios por theta (media):",round(float(np.mean([len(x) for x in r['eq']])),1),"| B max:",float(e[:,1].max()))
if (r["zone"]==1).any(): print("ancho Isola (eps): rango",r["width"][r["zone"]==1].min(),r["width"][r["zone"]==1].max())
if (r["zone"]==2).any(): print("cuello Hongo (eps): rango",r["neck"][r["zone"]==2].min(),r["neck"][r["zone"]==2].max())
print("Fraccion de la caja extendida en regimen valido (B<=X_MAX):",round(float(valid_mask(th).mean()),3))
print("Aviso: tu classifier usa malla en x hasta X_MAX=%s; build_dataset.py solo muestrea el regimen valido (gb0+gb1)/kb <= X_MAX."%getattr(getattr(sim._mc,'C',None),'X_MAX','?'))
