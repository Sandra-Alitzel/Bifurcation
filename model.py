import torch, torch.nn as nn, torch.nn.functional as F
ZD = 16   # dimension latente

class Atlas(nn.Module):
    """VAE multimodal: diagrama (2x64x64) <-> z <-> parametros(14) + zona + ancho."""
    def __init__(s, zd=ZD, nz=5):
        super().__init__()
        c=[2,16,32,64,128]
        s.enc = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i],c[i+1],4,2,1), nn.BatchNorm2d(c[i+1]), nn.LeakyReLU(0.2))],
                              nn.Flatten())
        s.mu = nn.Linear(128*16, zd); s.lv = nn.Linear(128*16, zd)
        s.fc = nn.Linear(zd, 128*16)
        d=[128,64,32,16]
        s.dec = nn.Sequential(*[m for i in range(3) for m in (nn.ConvTranspose2d(d[i],d[i+1],4,2,1), nn.BatchNorm2d(d[i+1]), nn.ReLU())],
                              nn.ConvTranspose2d(16,2,4,2,1))
        s.dth = nn.Sequential(nn.Linear(zd,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,14), nn.Sigmoid())
        s.zone = nn.Sequential(nn.Linear(zd,64), nn.ReLU(), nn.Linear(64,nz))
        s.wid = nn.Sequential(nn.Linear(zd,64), nn.ReLU(), nn.Linear(64,1))
        s.neck = nn.Sequential(nn.Linear(zd,64), nn.ReLU(), nn.Linear(64,1))
        s.spec = nn.Sequential(nn.Linear(12,128), nn.ReLU(), nn.Linear(128,128), nn.ReLU(), nn.Linear(128,2*zd))   # prior condicional p(z | D)
        s.logit_scale = nn.Parameter(torch.tensor(2.3))
        s.eth = nn.Sequential(nn.Linear(14,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,zd))  # theta -> z (alineado)
    def encode(s,x):
        h=s.enc(x); return s.mu(h), s.lv(h).clamp(-8,4)
    def decode_x(s,z): return s.dec(s.fc(z).view(-1,128,4,4))
    def forward(s,x):
        mu,lv=s.encode(x); z=mu+torch.randn_like(mu)*torch.exp(0.5*lv)
        return mu,lv,z,s.decode_x(z),s.dth(z),s.zone(z),s.wid(z).squeeze(-1),s.neck(z).squeeze(-1)

def spec_features(spec):
    """spec [B,6] (eps/1500, -1 = vacio) -> [B,12] = (valores, mascara)."""
    mask = (spec >= 0).float(); return torch.cat([spec.clamp_min(0)*mask, mask], 1)

_K = (torch.tensor([[1., 2, 1], [2, 4, 2], [1, 2, 1]])/16)[None, None].repeat(2, 1, 1, 1)
def smooth_diagram(x):
    """Preprocesado UNICO de diagramas (entrenamiento e inferencia): suavizado 3x3 de la imagen binaria. x: [N,2,64,64] float."""
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.cat([torch.clamp(F.conv2d(x[i:i+2000], _K, padding=1, groups=2)*4, 0, 1) for i in range(0, len(x), 2000)])
