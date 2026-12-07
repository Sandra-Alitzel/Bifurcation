import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sim
from sim import *
def equilibria(theta): return sim.equilibria_batch(np.atleast_2d(theta))[0]
def plot_diagram(ax, theta, title=None, eq=None, ms=4):
    """Diagrama de equilibrios (clasificador): azul = estable, rojo = inestable."""
    P = equilibria(theta) if eq is None else eq
    if len(P):
        st = P[:, 2] > 0.5
        ax.plot(P[st, 0], P[st, 1], ".", ms=ms, color="#1f4e79", label="estable"); ax.plot(P[~st, 0], P[~st, 1], ".", ms=ms-1, color="#c0504d", label="inestable")
    ax.set_xlabel(r"señal $\varepsilon$"); ax.set_ylabel("B"); ax.set_yscale("symlog", linthresh=10); ax.set_xlim(0, EPS_MAX)
    if title: ax.set_title(title, fontsize=9)
