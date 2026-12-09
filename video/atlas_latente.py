"""
Atlas latente de diagramas de bifurcación — animación vertical estilo 3Blue1Brown.

Render final:
    manim -pqh -r 1080,1920 atlas_latente.py AtlasLatente

Prueba rápida (baja resolución):
    manim -pql -r 540,960 atlas_latente.py AtlasLatente

Cada escena también puede renderizarse sola (Escena1 ... Escena7) para ajustar tiempos.
"""

from manim import *
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE FORMATO
# ═══════════════════════════════════════════════════════════════════════
# Vertical 9:16. Si no se pasa una resolución vertical por CLI, se fuerza 1080x1920.
if config.pixel_width >= config.pixel_height:
    config.pixel_width, config.pixel_height = 1080, 1920
config.frame_rate = 30
config.frame_height = 16.0
config.frame_width = 9.0
config.background_color = "#FFFFFF"

# ═══════════════════════════════════════════════════════════════════════
# CONSTANTES AJUSTABLES
# ═══════════════════════════════════════════════════════════════════════
# --- Colores (el mismo color significa lo mismo en todo el video) ---
INK = "#222222"          # texto y líneas
INK_SOFT = "#666666"     # texto secundario
GRID_C = "#C9C9C9"       # cuadrículas / marcos suaves
PANEL = "#F3F3F3"        # rellenos neutros
C_STABLE = "#1F5AA6"     # equilibrios ESTABLES
C_UNSTABLE = "#C0392B"   # equilibrios INESTABLES
C_Z = "#2E8B57"          # espacio latente z
C_Z_LIGHT = "#8CC7A1"
C_Z_BRIGHT = "#22C55E"   # candidato exitoso
C_THETA = "#E08A1E"      # parámetros θ
C_D = "#6A4C93"          # especificación D
# Zonas del mapa latente (colores neutros, fuera de la paleta semántica)
ZONE_COLORS = {
    "Equilibrio": "#8E9AA0",
    "Isola": "#0E9FB0",
    "Hongo": "#8D6E63",
    "Multiestabilidad": "#D63384",
}

# --- Tipografía ---
FONT = "Helvetica"
FS_SUB = 44      # subtítulos
FS_HEAD = 54     # encabezado de escena
FS_LABEL = 46    # etiquetas principales
FS_SMALL = 42    # etiquetas secundarias (mínimo legible en celular)
FS_TITLE = 70    # título final

# --- Tiempos (segundos) por escena: total 67 s (objetivo 60, máximo 75) ---
DUR = {1: 8.0, 2: 10.0, 3: 10.0, 4: 8.0, 5: 8.0, 6: 11.0, 7: 12.0}
FADE_T = 0.45    # fundido de salida al final de cada escena
SUB_Y = -6.75    # centro de la franja de subtítulos
SUB_BAND_TOP = -5.75

# --- Subtítulos por escena: (segundo dentro de la escena, texto) ---
SUBS = {
    1: [(0.0, "Un biólogo ajusta catorce\nparámetros de un circuito génico"),
        (3.0, "y quiere un comportamiento\nconcreto."),
        (5.0, "¿Hacia dónde girar las perillas?")],
    2: [(0.0, "El diagrama se convierte\nen un tensor:"),
        (3.4, "una capa para los equilibrios\nestables, otra para los inestables,"),
        (5.8, "en una malla de sesenta\ny cuatro por sesenta y cuatro.")],
    3: [(0.0, "El codificador comprime la imagen\ncapa por capa"),
        (3.8, "y, en lugar de un punto,\nproduce una distribución:"),
        (5.8, "una media y una dispersión.")],
    4: [(0.0, "Los diagramas parecidos\nquedan cerca."),
        (3.4, "Moverse en este mapa es transformar\nun comportamiento en otro.")],
    5: [(0.0, "Del mismo punto salen\ntres lecturas:"),
        (3.0, "el diagrama, los catorce\nparámetros y la zona.")],
    6: [(0.0, "Otras dos entradas se alinean\ncon el mismo espacio:"),
        (2.6, "los parámetros y las bifurcaciones\nque queremos."),
        (5.6, "Basta indicar dónde deben estar\npara obtener una región de candidatos.")],
    7: [(0.0, "El modelo propone dónde buscar\ny el refinamiento termina el trabajo:"),
        (5.3, "en diagramas con isola resolvió\nveintiocho de treinta tareas,"),
        (8.3, "contra nueve con inicios aleatorios.")],
}

# ═══════════════════════════════════════════════════════════════════════
# DIAGRAMAS DE BIFURCACIÓN (coordenadas normalizadas u = ε/1500, v = log B)
# Cada diagrama = 5 curvas de Bézier cúbicas: estable, inestable, estable,
# inestable, estable. Así se pueden interpolar de forma continua.
# ═══════════════════════════════════════════════════════════════════════
KINDS = ["s", "u", "s", "u", "s"]

HONGO = np.array([
    [(0.00, .15), (0.25, .15), (0.42, .17), (0.42, .20)],   # rama baja izq. (estable)
    [(0.42, .20), (0.42, .40), (0.30, .45), (0.30, .66)],   # pliegue izq. (inestable)
    [(0.30, .66), (0.30, .95), (0.70, .95), (0.70, .66)],   # sombrero (estable)
    [(0.70, .66), (0.70, .45), (0.58, .40), (0.58, .20)],   # pliegue der. (inestable)
    [(0.58, .20), (0.58, .17), (0.75, .15), (1.00, .15)],   # rama baja der. (estable)
])

MONO = np.array([   # un solo equilibrio (las ramas inestables casi desaparecen)
    [(0.00, .15), (0.15, .15), (0.22, .22), (0.30, .36)],
    [(0.30, .36), (0.303, .365), (0.306, .37), (0.31, .375)],
    [(0.31, .375), (0.40, .60), (0.55, .78), (0.70, .80)],
    [(0.70, .80), (0.703, .80), (0.706, .80), (0.71, .80)],
    [(0.71, .80), (0.80, .80), (0.90, .80), (1.00, .80)],
])


def isola_ctrl(uL, uR):
    """Isola: rama baja continua + lazo aislado con pliegues en uL y uR."""
    m = (uL + uR) / 2
    return np.array([
        [(0.00, .15), (0.20, .15), (0.35, .15), (0.50, .15)],
        [(m, .36), (uL + .25 * (m - uL), .36), (uL, .45), (uL, .60)],
        [(uL, .60), (uL, .90), (uR, .90), (uR, .60)],
        [(uR, .60), (uR, .45), (uR - .25 * (uR - m), .36), (m, .36)],
        [(0.50, .15), (0.65, .15), (0.80, .15), (1.00, .15)],
    ])


ISOLA = isola_ctrl(0.34, 0.66)


def bez_pts(ctrl, n=80):
    p = np.asarray(ctrl, float)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


def box_map(center, w, h):
    cx, cy = center[0], center[1]
    return lambda u, v: np.array([cx - w / 2 + u * w, cy - h / 2 + v * h, 0.0])


def diagram_curves(ctrl, to_xy, sw=6, u_op=1.0, dashed=False):
    """VGroup con las 5 ramas: azul = estable, rojo = inestable."""
    g = VGroup()
    for k, c in enumerate(ctrl):
        pts = [to_xy(*p) for p in c]
        stable = KINDS[k] == "s"
        m = CubicBezier(*pts, stroke_color=C_STABLE if stable else C_UNSTABLE,
                        stroke_width=sw if stable else sw * 0.85)
        if not stable:
            m.set_stroke(opacity=u_op)
            if dashed:
                m = DashedVMobject(m, num_dashes=12, dashed_ratio=0.6)
        g.add(m)
    return g


# ═══════════════════════════════════════════════════════════════════════
# UTILIDADES DE DIBUJO
# ═══════════════════════════════════════════════════════════════════════
def T(s, fs=FS_LABEL, color=INK, weight=NORMAL, **kw):
    return Text(s, font=FONT, font_size=fs, color=color, weight=weight, **kw)


def lines_text(lines, fs=FS_LABEL, color=INK, weight=NORMAL, buff=0.14, t2c=None):
    """Bloque de líneas centradas (sustituye a Paragraph, que desalinea algunos glifos)."""
    return VGroup(*[T(l, fs, color, weight, t2c=t2c or {}) for l in lines]).arrange(DOWN, buff=buff)


def dim(m, factor):
    """Atenúa trazos y rellenos de forma proporcional (sin rellenar arcos ni halos)."""
    for sm in m.family_members_with_points():
        sm.set_fill(opacity=sm.get_fill_opacity() * factor)
        sm.set_stroke(opacity=sm.get_stroke_opacity() * factor)
    return m


def M(s, fs=60, color=INK):
    return MathTex(s, font_size=fs, color=color)


def mini_axes(center, w, h, sw=3, labels=True, fs=FS_SMALL):
    """Ejes en L con etiquetas ε y log B; devuelve (VGroup, función u,v -> punto)."""
    cx, cy = center[0], center[1]
    o = np.array([cx - w / 2, cy - h / 2, 0])
    g = VGroup(Line(o, o + RIGHT * w, color=INK, stroke_width=sw),
               Line(o, o + UP * h, color=INK, stroke_width=sw))
    if labels:
        g.add(M(r"\varepsilon", fs + 4).next_to(o + RIGHT * w, DOWN, buff=0.12))
        g.add(M(r"\log B", fs).next_to(o + UP * h, UP, buff=0.1).align_to(o, LEFT))
    return g, box_map(center, w, h)


def eps_axis(center, length, ticks=(0, 500, 1000, 1500), fs=40, sw=3):
    """Eje ε horizontal de 0 a 1500 con marcas; devuelve (VGroup, ε -> punto)."""
    c = np.array(center, float)
    a = c + LEFT * length / 2
    f = lambda e: a + RIGHT * length * (e / 1500)
    g = VGroup(Line(a, a + RIGHT * length, color=INK, stroke_width=sw))
    for e in ticks:
        p = f(e)
        g.add(Line(p + DOWN * 0.08, p + UP * 0.08, color=INK, stroke_width=sw))
        g.add(T(str(e), fs, INK_SOFT).next_to(p, DOWN, buff=0.15))
    g.add(M(r"\varepsilon", 56).next_to(a + RIGHT * length, RIGHT, buff=0.15))
    return g, f


def prism(center, s, d, fill=PANEL):
    """Bloque convolucional: cara frontal s×s y grosor d (proyección oblicua)."""
    c = np.array(center, float)
    D = d * np.array([0.8, 0.6, 0])
    tl, tr = c + np.array([-s / 2, s / 2, 0]), c + np.array([s / 2, s / 2, 0])
    br = c + np.array([s / 2, -s / 2, 0])
    kw = dict(stroke_color=INK, stroke_width=2.5)
    top = Polygon(tl, tr, tr + D, tl + D, fill_color="#DCDCDC", fill_opacity=1, **kw)
    side = Polygon(tr, br, br + D, tr + D, fill_color="#C4C4C4", fill_opacity=1, **kw)
    front = Square(s, fill_color=fill, fill_opacity=1, **kw).move_to(c)
    return VGroup(top, side, front)


def bar_vector(heights, color, bw=0.12, gap=0.06):
    g = VGroup(*[Rectangle(width=bw, height=h, stroke_width=0, fill_color=color, fill_opacity=1)
                 for h in heights])
    g.arrange(RIGHT, buff=gap, aligned_edge=DOWN)
    return g


def arrow(a, b, color=INK, sw=5, buff=0.1, tip=0.22):
    return Arrow(a, b, color=color, stroke_width=sw, buff=buff, tip_length=tip,
                 max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=12)


def flag(base, h=0.85, color=C_D):
    top = base + UP * h
    pole = Line(base, top, color=color, stroke_width=5)
    tri = Polygon(top, top + RIGHT * 0.42 + DOWN * 0.16, top + DOWN * 0.32,
                  fill_color=color, fill_opacity=1, stroke_width=0)
    return VGroup(pole, tri)


def check_mark(center, s=1.0, color=C_Z_BRIGHT):
    pts = [np.array(p) * s + np.array(center) for p in [(-0.28, 0, 0), (-0.08, -0.22, 0), (0.32, 0.28, 0)]]
    return VMobject(stroke_color=color, stroke_width=12).set_points_as_corners(pts)


# ═══════════════════════════════════════════════════════════════════════
# TENSOR 2×64×64
# ═══════════════════════════════════════════════════════════════════════
N_PIX = 64
FLAT_C = np.array([0.35, 1.6, 0.0])   # centro del diagrama plano (escena 2)
FLAT_SIDE = 6.4
CELL = FLAT_SIDE / N_PIX
SHEAR = np.array([[1, 0.55, 0], [0, 0.42, 0], [0, 0, 1]])   # perspectiva ligera
STACK_S = 3.8 / FLAT_SIDE
STACK_SHIFT = {0: np.array([-1.5, -0.65, 0]), 1: np.array([-1.5, 0.65, 0])}
SIDE_S = 3.6 / FLAT_SIDE
SIDE_CENTERS = {0: np.array([-2.15, 1.6, 0]), 1: np.array([2.15, 1.6, 0])}


def raster(ctrl):
    raw = np.zeros((2, N_PIX, N_PIX))
    for k, c in enumerate(ctrl):
        pts = bez_pts(c, 700)
        ch = 0 if KINDS[k] == "s" else 1
        i = np.clip((pts[:, 0] * N_PIX).astype(int), 0, N_PIX - 1)
        j = np.clip((pts[:, 1] * N_PIX).astype(int), 0, N_PIX - 1)
        raw[ch, j, i] = 1.0
    return raw


def smooth3x3(raw):
    out = np.zeros_like(raw)
    for ch in range(2):
        p = np.pad(raw[ch], 1)
        s = sum(p[1 + dj:N_PIX + 1 + dj, 1 + di:N_PIX + 1 + di]
                for dj in (-1, 0, 1) for di in (-1, 0, 1)) / 9.0
        out[ch] = s / s.max()
    return out


def cell_center(i, j):
    return FLAT_C + np.array([-FLAT_SIDE / 2 + (i + .5) * CELL, -FLAT_SIDE / 2 + (j + .5) * CELL, 0])


def cells_group(vals, color, thr=0.04):
    js, is_ = np.nonzero(vals > thr)
    order = np.argsort(is_, kind="stable")          # de izquierda a derecha
    g = VGroup()
    for j, i in zip(js[order], is_[order]):
        sq = Square(CELL, stroke_width=0, fill_color=color,
                    fill_opacity=float(np.clip(vals[j, i], 0.18, 1.0)))
        g.add(sq.move_to(cell_center(i, j)))
    return g


def sheet_frame():
    return Square(FLAT_SIDE, stroke_color=INK, stroke_width=2.5,
                  fill_color=WHITE, fill_opacity=0.93).move_to(FLAT_C)


def to_stack(m, ch):
    m.scale(STACK_S, about_point=FLAT_C)
    m.apply_matrix(SHEAR, about_point=FLAT_C)
    m.shift(STACK_SHIFT[ch])
    return m


def stack_point(p, ch):
    p = np.asarray(p, float)
    return FLAT_C + STACK_S * (SHEAR @ (p - FLAT_C)) + STACK_SHIFT[ch]


def to_side(m, ch):
    m.scale(SIDE_S, about_point=FLAT_C)
    m.shift(SIDE_CENTERS[ch] - FLAT_C)
    return m


RAW = raster(HONGO)
SMOOTH = smooth3x3(RAW)
LAYER_COLORS = {0: C_STABLE, 1: C_UNSTABLE}


def build_layer(ch, smooth=True):
    vals = SMOOTH[ch] if smooth else RAW[ch]
    return VGroup(sheet_frame(), cells_group(vals, LAYER_COLORS[ch]))


def build_stack(smooth=True):
    """Tensor apilado en perspectiva (posición final de la escena 2)."""
    red = to_stack(build_layer(1, smooth), 1)
    blue = to_stack(build_layer(0, smooth), 0)
    return VGroup(red, blue)   # rojo detrás, azul delante


# ═══════════════════════════════════════════════════════════════════════
# MAPA LATENTE (proyección 2D)
# ═══════════════════════════════════════════════════════════════════════
ZONE_POS = {   # centros relativos (fracción del ancho / alto del mapa)
    "Equilibrio": (-0.27, 0.24),
    "Isola": (0.24, 0.26),
    "Hongo": (0.20, -0.20),
    "Multiestabilidad": (-0.21, -0.24),
}
ZONE_LABEL_DY = {"Equilibrio": 0.19, "Isola": 0.19, "Hongo": -0.19, "Multiestabilidad": -0.19}


def build_latent_map(center, w, h, n=60, seed=7, fs=FS_SMALL):
    rng = np.random.default_rng(seed)
    c = np.array(center, float)
    frame = RoundedRectangle(corner_radius=0.25, width=w, height=h,
                             stroke_color=INK_SOFT, stroke_width=3).move_to(c)
    clusters, labels, centers = {}, {}, {}
    for name, (fx, fy) in ZONE_POS.items():
        p = c + np.array([fx * w, fy * h, 0])
        centers[name] = p
        col = ZONE_COLORS[name]
        halo = Ellipse(width=0.42 * w, height=0.30 * h, stroke_width=0,
                       fill_color=col, fill_opacity=0.10).move_to(p)
        xy = rng.normal(size=(n, 2)) * np.array([0.075 * w, 0.06 * h])
        dots = VGroup(*[Dot(p + np.array([x, y, 0]), radius=0.045, color=col, fill_opacity=0.75)
                        for x, y in xy])
        clusters[name] = VGroup(halo, dots)
        lab = T(name, fs, col, weight=BOLD).move_to(p + UP * ZONE_LABEL_DY[name] * h)
        if lab.width > 0.46 * w:
            lab.scale_to_fit_width(0.46 * w)
        labels[name] = lab
    return frame, clusters, labels, centers


# ═══════════════════════════════════════════════════════════════════════
# ESCENA PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════
class AtlasLatente(Scene):
    ESCENAS = (1, 2, 3, 4, 5, 6, 7)

    def construct(self):
        self.carry = {}
        self.sub_mob = None
        self.sub_band = Rectangle(width=9.2, height=2.4, stroke_width=0, fill_color="#F5F5F5",
                                  fill_opacity=1).move_to([0, SUB_BAND_TOP - 1.2, 0])
        self.sub_band.set_z_index(20)
        self.add(self.sub_band)
        for n in self.ESCENAS:
            getattr(self, f"escena{n}")()

    # ---------- control de tiempo y subtítulos ----------
    def begin(self, n):
        self.n = n
        self.t0 = self.renderer.time
        self.pending_subs = list(SUBS[n])
        self.tick()

    def elapsed(self):
        return self.renderer.time - self.t0

    def tick(self):
        """Muestra los subtítulos cuyo tiempo ya llegó."""
        while self.pending_subs and self.pending_subs[0][0] <= self.elapsed() + 1e-3:
            self.sub(self.pending_subs.pop(0)[1])

    def at(self, t):
        """Espera hasta el segundo t de la escena (y actualiza subtítulos)."""
        while True:
            nxt = self.pending_subs[0][0] if self.pending_subs else None
            target = t if nxt is None else min(t, nxt)
            r = target - self.elapsed()
            if r > 0.02:
                self.wait(r)
            self.tick()
            if nxt is None or nxt > t:
                break

    def P(self, *anims, **kw):
        """play() que mantiene sincronizados los subtítulos."""
        self.play(*anims, **kw)
        self.tick()

    def sub(self, text):
        lines = text.split("\n")
        p = lines_text(lines, FS_SUB, INK, buff=0.16)
        if p.width > 8.5:
            p.scale_to_fit_width(8.5)
        p.move_to([0, SUB_Y, 0]).set_z_index(21)
        if self.sub_mob is not None:
            self.remove(self.sub_mob)
        self.add(p)
        self.sub_mob = p

    def header(self, text):
        h = T(text, FS_HEAD, INK, weight=BOLD).move_to([0, 7.2, 0])
        if h.width > 8.4:
            h.scale_to_fit_width(8.4)
        return h

    def end(self, keep=(), fade=True):
        self.at(DUR[self.n] - (FADE_T if fade else 0))
        rest = [m for m in self.mobjects
                if m not in keep and m is not self.sub_mob and m is not self.sub_band]
        for m in rest:
            m.clear_updaters()
        if fade and rest:
            self.P(*[FadeOut(m) for m in rest], run_time=FADE_T)
        else:
            self.remove(*rest)
        self.at(DUR[self.n])
        real = self.elapsed()
        logger.info(f"ESCENA {self.n}: {real:.2f} s (objetivo {DUR[self.n]:.1f} s)")

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 1 · CONTEXTO (0–8 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena1(self):
        self.begin(1)

        # --- Monitor con diagrama ---
        mon_c = np.array([0, 5.2, 0])
        monitor = VGroup(
            RoundedRectangle(corner_radius=0.2, width=7.6, height=4.0, stroke_color=INK,
                             stroke_width=4, fill_color="#ECECEC", fill_opacity=1),
            Rectangle(width=7.1, height=3.5, stroke_color=INK, stroke_width=2,
                      fill_color=WHITE, fill_opacity=1),
        ).move_to(mon_c)
        plot_c = mon_c + np.array([0.35, 0.05, 0])
        o = plot_c + np.array([-2.8, -1.25, 0])
        mon_axes = VGroup(Line(o, o + RIGHT * 5.6, color=INK, stroke_width=3),
                          Line(o, o + UP * 2.6, color=INK, stroke_width=3),
                          M(r"\log B", 40).next_to(o + UP * 2.6, LEFT, buff=0.12).shift(DOWN * 0.2),
                          T("señal ε", 40).next_to(o + RIGHT * 2.8, DOWN, buff=0.08))
        to_xy = box_map(plot_c, 5.6, 2.5)
        s = ValueTracker(0.0)   # 0 = un equilibrio, 1 = isola, 2 = hongo

        def spec_at(x):
            if x <= 1:
                return (1 - x) * MONO + x * ISOLA, float(np.clip(x * 3, 0, 1))
            y = x - 1
            return (1 - y) * ISOLA + y * HONGO, 1.0

        curve = always_redraw(lambda: diagram_curves(*spec_at(s.get_value())[:1], to_xy, sw=6,
                                                     u_op=spec_at(s.get_value())[1]))
        mon_label = T("diagrama de bifurcación", FS_SMALL, INK_SOFT).next_to(monitor, UP, buff=0.12)

        # --- Lámpara ---
        lamp_c = np.array([1.3, 2.15, 0])
        light = Polygon(lamp_c + np.array([-0.8, -0.1, 0]), lamp_c + np.array([0.8, -0.1, 0]),
                        np.array([3.4, -1.25, 0]), np.array([-0.8, -1.25, 0]),
                        stroke_width=0, fill_color="#FFF3B0", fill_opacity=0.75)
        lamp = VGroup(Line(lamp_c + UP * 0.25, lamp_c + UP * 0.75, color=INK, stroke_width=4),
                      Ellipse(width=1.9, height=0.55, stroke_color=INK, stroke_width=3,
                              fill_color="#CCCCCC", fill_opacity=1).move_to(lamp_c))

        # --- Circuito I1-FFL sobre la mesa ---
        R = 0.48
        pX, pY, pZ = np.array([-0.3, -0.4, 0]), np.array([1.3, 0.5, 0]), np.array([2.9, -0.4, 0])

        def node(p, name):
            return VGroup(Circle(R, stroke_color=INK, stroke_width=4, fill_color=WHITE,
                                 fill_opacity=1).move_to(p),
                          T(name, 50, weight=BOLD).move_to(p))

        nX, nY, nZ = node(pX, "X"), node(pY, "Y"), node(pZ, "Z")
        a_xy = arrow(pX, pY, buff=R + 0.04, sw=4)
        ang = lambda a: np.array([np.cos(a), np.sin(a), 0])
        a_xz = CurvedArrow(pX + R * ang(-0.75), pZ + R * ang(np.pi + 0.75), angle=PI / 3,
                           color=INK, stroke_width=4, tip_length=0.22)
        d = (pZ - pY) / np.linalg.norm(pZ - pY)
        perp = np.array([-d[1], d[0], 0])
        rep_end = pZ - (R + 0.05) * d
        rep = VGroup(Line(pY + R * d, rep_end, color=INK, stroke_width=4),
                     Line(rep_end + 0.2 * perp, rep_end - 0.2 * perp, color=INK, stroke_width=5))
        circuit = VGroup(a_xy, a_xz, rep, nX, nY, nZ)

        # --- Mesa y perillas θ ---
        table = VGroup(
            Rectangle(width=4.9, height=0.3, stroke_color=INK, stroke_width=3,
                      fill_color="#DDDDDD", fill_opacity=1).move_to([1.45, -1.4, 0]),
            Line([-0.6, -1.55, 0], [-0.6, -3.95, 0], color=INK, stroke_width=4),
            Line([3.5, -1.55, 0], [3.5, -3.95, 0], color=INK, stroke_width=4),
            Line([-0.95, -3.95, 0], [-0.25, -3.95, 0], color=INK, stroke_width=4),
            Line([3.15, -3.95, 0], [3.85, -3.95, 0], color=INK, stroke_width=4),
        )
        knob_c = [np.array([x, -2.6, 0]) for x in (0.25, 1.25, 2.25)]
        knobs = VGroup(*[Circle(0.38, stroke_color=C_THETA, stroke_width=5, fill_color=WHITE,
                                fill_opacity=1).move_to(c) for c in knob_c])
        start_ang = [0.5, -1.2, 0.3]
        pointers = [Line(c, c + 0.32 * ang(PI / 2 + a), color=INK, stroke_width=5)
                    for c, a in zip(knob_c, start_ang)]
        theta_lbl = M(r"\boldsymbol{\theta}", 64, C_THETA).move_to([3.0, -2.6, 0])

        # --- Biólogo (bata, gorro, mascarilla) ---
        hc = np.array([-3.1, 0.7, 0])
        face = Circle(0.55, stroke_color=INK, stroke_width=3, fill_color="#CFCDF5",
                      fill_opacity=1).move_to(hc)
        hat = AnnularSector(inner_radius=0, outer_radius=0.55, angle=PI, start_angle=0,
                            fill_color="#4CAF50", fill_opacity=1, stroke_color=INK,
                            stroke_width=3).move_arc_center_to(hc + UP * 0.02)
        eyes = VGroup(Dot(hc + np.array([-0.17, -0.02, 0]), radius=0.05, color=INK),
                      Dot(hc + np.array([0.17, -0.02, 0]), radius=0.05, color=INK))
        mask = Rectangle(width=0.72, height=0.22, stroke_color=INK, stroke_width=2,
                         fill_color="#A9DCEA", fill_opacity=1).move_to(hc + DOWN * 0.24)
        coat = Polygon([-3.7, -0.05, 0], [-2.5, -0.05, 0], [-2.2, -3.4, 0], [-4.0, -3.4, 0],
                       stroke_color=INK, stroke_width=3, fill_color=WHITE, fill_opacity=1)
        seam = Line([-3.1, -0.05, 0], [-3.1, -3.4, 0], color=INK, stroke_width=3)
        legs = VGroup(Line([-3.65, -3.4, 0], [-3.85, -4.6, 0], color=INK, stroke_width=4),
                      Line([-2.55, -3.4, 0], [-2.4, -4.6, 0], color=INK, stroke_width=4))
        arm = VMobject(stroke_color=INK, stroke_width=4).set_points_as_corners(
            [[-2.6, -0.5, 0], [-1.65, -1.0, 0], [-1.0, -0.95, 0]])
        pipette = Line([-1.0, -0.95, 0], [-0.68, -0.72, 0], color="#9A9A9A", stroke_width=8)
        biologist = VGroup(legs, coat, seam, arm, pipette, face, hat, eyes, mask)

        # --- Globo de diálogo ---
        btxt = lines_text(["¿Qué parámetros θ", "dan este diagrama?"], 38, INK, buff=0.1,
                          t2c={"θ": C_THETA})
        btxt.move_to([-4.3 + btxt.width / 2 + 0.25, 2.05, 0])
        bbox = RoundedRectangle(corner_radius=0.25, width=btxt.width + 0.5, height=btxt.height + 0.4,
                                stroke_color=INK, stroke_width=3, fill_color=WHITE,
                                fill_opacity=1).move_to(btxt)
        tail = Polygon(bbox.get_bottom() + LEFT * 0.75, bbox.get_bottom() + LEFT * 0.35,
                       hc + UP * 0.6 + RIGHT * 0.05, stroke_color=INK, stroke_width=3,
                       fill_color=WHITE, fill_opacity=1)
        bubble = VGroup(tail, bbox, btxt)

        # ---- Animación ----
        self.P(LaggedStart(FadeIn(monitor), FadeIn(mon_axes), FadeIn(mon_label), FadeIn(light),
                           FadeIn(lamp), FadeIn(table), FadeIn(biologist, shift=RIGHT * 0.3),
                           FadeIn(circuit), FadeIn(knobs), *[FadeIn(p) for p in pointers],
                           FadeIn(theta_lbl), lag_ratio=0.08), run_time=1.3)
        self.add(curve)
        self.P(*[Rotate(p, a, about_point=c) for p, a, c in zip(pointers, (-1.6, 1.2, -0.9), knob_c)],
               s.animate.set_value(1.0), Circumscribe(VGroup(knobs, theta_lbl), color=C_THETA, buff=0.12),
               run_time=1.6)
        self.at(3.0)
        self.P(*[Rotate(p, a, about_point=c) for p, a, c in zip(pointers, (1.1, -1.7, 1.4), knob_c)],
               s.animate.set_value(2.0), run_time=1.7)
        self.at(5.0)
        self.P(GrowFromPoint(bubble, hc + UP * 0.6), run_time=0.6)
        self.P(Indicate(curve, color=None, scale_factor=1.05), run_time=0.6)

        # Zoom al monitor
        curve.clear_updaters()
        zoom_grp = VGroup(monitor, mon_axes, curve)
        others = [m for m in self.mobjects if m not in (self.sub_band, self.sub_mob, monitor, mon_axes, curve)]
        self.at(6.3)
        self.P(zoom_grp.animate.scale(1.5, about_point=plot_c).shift(np.array([0, 1.6, 0]) - plot_c),
               *[FadeOut(m) for m in others], run_time=1.2)
        self.end()

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 2 · DEL DIAGRAMA AL TENSOR (8–18 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena2(self):
        self.begin(2)
        head = self.header("Del diagrama al tensor")
        to_xy = box_map(FLAT_C, FLAT_SIDE, FLAT_SIDE)
        o = FLAT_C + np.array([-FLAT_SIDE / 2, -FLAT_SIDE / 2, 0])
        axes = VGroup(Line(o, o + RIGHT * FLAT_SIDE, color=INK, stroke_width=4),
                      Line(o, o + UP * FLAT_SIDE, color=INK, stroke_width=4),
                      M(r"\log B", 52).next_to(o + UP * FLAT_SIDE, UP, buff=0.15).align_to(o, LEFT),
                      M(r"\varepsilon", 60).next_to(o + RIGHT * FLAT_SIDE, RIGHT, buff=0.12))
        for e in (0, 500, 1000, 1500):
            p = o + RIGHT * FLAT_SIDE * e / 1500
            axes.add(Line(p, p + DOWN * 0.12, color=INK, stroke_width=3),
                     T(str(e), FS_SMALL, INK_SOFT).next_to(p, DOWN, buff=0.18))
        curves = diagram_curves(HONGO, to_xy, sw=8, dashed=True)

        self.P(FadeIn(head), FadeIn(axes), run_time=0.7)
        self.P(Create(curves), run_time=1.3, rate_func=linear)

        # Cuadrícula 64×64 que se dibuja gradualmente
        grid = VGroup()
        for k in range(N_PIX + 1):
            x = o[0] + k * CELL
            y = o[1] + k * CELL
            grid.add(Line([x, o[1], 0], [x, o[1] + FLAT_SIDE, 0], stroke_width=0.8, color=GRID_C))
            grid.add(Line([o[0], y, 0], [o[0] + FLAT_SIDE, y, 0], stroke_width=0.8, color=GRID_C))
        self.P(LaggedStart(*[Create(l) for l in grid], lag_ratio=0.02), run_time=0.9)

        # Los puntos rellenan celdas: capa azul y capa roja
        raw0 = cells_group(RAW[0], C_STABLE)
        raw1 = cells_group(RAW[1], C_UNSTABLE)
        self.P(LaggedStart(*[FadeIn(c) for c in raw0], lag_ratio=0.01),
               LaggedStart(*[FadeIn(c) for c in raw1], lag_ratio=0.01),
               curves.animate.set_stroke(opacity=0.2), run_time=0.7)

        # Separar las dos capas (lado a lado, con nombre)
        self.at(3.4)
        L0 = VGroup(sheet_frame(), raw0)
        L1 = VGroup(sheet_frame(), raw1)
        self.remove(raw0, raw1)
        self.add(L0, L1)
        L0[0].set_opacity(0)
        L1[0].set_opacity(0)
        t0 = to_side(VGroup(sheet_frame(), raw0.copy()), 0)
        t1 = to_side(VGroup(sheet_frame(), raw1.copy()), 1)
        lab0 = T("estables", FS_LABEL, C_STABLE, weight=BOLD).next_to(t0, UP, buff=0.25)
        lab1 = T("inestables", FS_LABEL, C_UNSTABLE, weight=BOLD).next_to(t1, UP, buff=0.25)
        self.P(FadeOut(grid), FadeOut(axes), FadeOut(curves),
               Transform(L0, t0), Transform(L1, t1), run_time=0.8)
        self.P(FadeIn(lab0, shift=DOWN * 0.2), FadeIn(lab1, shift=DOWN * 0.2), run_time=0.4)

        # Apilar en perspectiva 3D ligera
        s0 = to_stack(VGroup(sheet_frame(), raw0.copy()), 0)
        s1 = to_stack(VGroup(sheet_frame(), raw1.copy()), 1)
        self.remove(L0)
        self.add(L0)    # azul encima del rojo
        self.P(Transform(L0, s0), Transform(L1, s1), FadeOut(lab0), FadeOut(lab1), run_time=0.9)

        # Cotas: 2 canales, 64, 64
        self.at(5.8)
        BL0 = stack_point(FLAT_C + np.array([-FLAT_SIDE / 2, -FLAT_SIDE / 2, 0]), 0)
        BR0 = stack_point(FLAT_C + np.array([FLAT_SIDE / 2, -FLAT_SIDE / 2, 0]), 0)
        TL0 = stack_point(FLAT_C + np.array([-FLAT_SIDE / 2, FLAT_SIDE / 2, 0]), 0)
        TR0 = stack_point(FLAT_C + np.array([FLAT_SIDE / 2, FLAT_SIDE / 2, 0]), 0)
        TR1 = stack_point(FLAT_C + np.array([FLAT_SIDE / 2, FLAT_SIDE / 2, 0]), 1)
        b_w = BraceBetweenPoints(BL0, BR0, color=INK)
        b_h = BraceBetweenPoints(TL0, BL0, color=INK)
        b_c = BraceBetweenPoints(TR0, TR1, color=INK)
        l_w = T("64", FS_LABEL, weight=BOLD)
        b_w.put_at_tip(l_w)
        l_h = T("64", FS_LABEL, weight=BOLD)
        b_h.put_at_tip(l_h)
        l_c = T("2 canales", FS_SMALL, INK, weight=BOLD).next_to(b_c, UP, buff=0.15)
        if l_c.get_right()[0] > 4.35:
            l_c.shift(LEFT * (l_c.get_right()[0] - 4.35))
        self.P(LaggedStart(AnimationGroup(GrowFromCenter(b_c), FadeIn(l_c)),
                           AnimationGroup(GrowFromCenter(b_w), FadeIn(l_w)),
                           AnimationGroup(GrowFromCenter(b_h), FadeIn(l_h)), lag_ratio=0.35),
               run_time=0.8)

        # Filtro 3×3 que recorre la imagen (sobre la capa azul)
        box = Square(3 * CELL, stroke_color=INK, stroke_width=4)
        flat_path = [bez_pts(HONGO[2], 5)[k] for k in range(5)]
        path = [stack_point(to_xy(u, v), 0) for u, v in flat_path]
        box = to_stack(box.move_to(FLAT_C), 0).move_to(path[0])
        box.set_z_index(5)
        f_lbl = T("filtro 3×3", FS_SMALL, INK, weight=BOLD).move_to([0, -1.55, 0])
        self.P(FadeIn(box), FadeIn(f_lbl), run_time=0.3)
        for p in path[1:]:
            self.P(box.animate.move_to(p), run_time=0.2, rate_func=linear)
        sm0 = to_stack(cells_group(SMOOTH[0], C_STABLE), 0)
        sm1 = to_stack(cells_group(SMOOTH[1], C_UNSTABLE), 1)
        self.P(FadeOut(L0[1]), FadeIn(sm0), FadeOut(L1[1]), FadeIn(sm1), FadeOut(box), run_time=0.5)
        L0.remove(L0[1])
        L0.add(sm0)
        L1.remove(L1[1])
        L1.add(sm1)
        self.remove(sm0, sm1)
        self.add(L1, L0)

        x_lbl = M(r"x \in [0,1]^{2\times 64\times 64}", 72).move_to([0, -3.0, 0])
        self.P(Write(x_lbl), run_time=0.6)

        stack = VGroup(L1, L0)
        self.carry["stack"] = stack
        self.end(keep=(L0, L1))

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 3 · EL CODIFICADOR (18–28 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena3(self):
        self.begin(3)
        head = self.header("El codificador")
        stack = self.carry.pop("stack", None)
        if stack is None:
            stack = build_stack()
            self.add(stack)
        self.P(FadeIn(head), stack.animate.scale(0.48).move_to([0, 5.75, 0]), run_time=0.8)

        # Pila de 4 convoluciones: más pequeñas en alto/ancho, más gruesas en canales
        faces = [1.5, 1.1, 0.8, 0.55]
        depths = [0.2, 0.35, 0.55, 0.8]
        ys = [3.9, 2.15, 0.7, -0.65]
        chans = [16, 32, 64, 128]
        sizes = ["32×32", "16×16", "8×8", "4×4"]
        bx = -1.2
        blocks, labels, arrows_ = [], [], []
        prev_bottom = stack.get_bottom()
        for f, d, y, ch, sz in zip(faces, depths, ys, chans, sizes):
            b = prism([bx, y, 0], f, d)
            lab = VGroup(T(f"{ch} canales", FS_LABEL, weight=BOLD),
                         T(sz, FS_SMALL, INK_SOFT)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
            lab.move_to([2.4, y, 0]).align_to(np.array([0.55, 0, 0]), LEFT)
            top = np.array([bx, y + f / 2 + 0.6 * d, 0])
            a = arrow(prev_bottom + DOWN * 0.02, top + UP * 0.04, sw=4, buff=0.04, tip=0.16)
            if np.linalg.norm(prev_bottom - top) < 0.25:
                a = VGroup()
            blocks.append(b)
            labels.append(lab)
            arrows_.append(a)
            prev_bottom = np.array([bx, y - f / 2, 0])
        for b, lab, a in zip(blocks, labels, arrows_):
            self.P(GrowArrow(a) if isinstance(a, Arrow) else Wait(0.01),
                   FadeIn(b, shift=DOWN * 0.25), FadeIn(lab, shift=LEFT * 0.2), run_time=0.6)

        # μ y σ: vectores de 16 valores
        self.at(3.8)
        rng = np.random.default_rng(3)
        mu = bar_vector(rng.uniform(0.15, 0.75, 16), C_Z).move_to([-2.1, -2.1, 0])
        sg = bar_vector(rng.uniform(0.1, 0.45, 16), C_Z_LIGHT).move_to([2.25, -2.1, 0])
        sg.align_to(mu, DOWN)
        mu_l = M(r"\mu", 64, C_Z).next_to(mu, LEFT, buff=0.2)
        sg_l = M(r"\sigma", 64, C_Z).next_to(sg, LEFT, buff=0.2)
        b4b = np.array([bx, ys[-1] - faces[-1] / 2, 0])
        a_mu = arrow(b4b, mu.get_top() + UP * 0.05, sw=4, buff=0.08, tip=0.18)
        a_sg = arrow(b4b, sg.get_top() + UP * 0.05, sw=4, buff=0.08, tip=0.18)
        dim = T("16", FS_SMALL, INK_SOFT).next_to(mu, DOWN, buff=0.12)
        dim2 = T("16", FS_SMALL, INK_SOFT).next_to(sg, DOWN, buff=0.12)
        self.P(GrowArrow(a_mu), GrowArrow(a_sg), run_time=0.5)
        self.P(LaggedStart(*[GrowFromEdge(b, DOWN) for b in mu], lag_ratio=0.05),
               LaggedStart(*[GrowFromEdge(b, DOWN) for b in sg], lag_ratio=0.05),
               FadeIn(mu_l), FadeIn(sg_l), FadeIn(dim), FadeIn(dim2), run_time=1.0)
        self.at(5.8)
        self.P(Indicate(VGroup(mu_l, mu), color=C_Z), Indicate(VGroup(sg_l, sg), color=C_Z),
               run_time=0.8)

        # Reparametrización: z = μ + σ ⊙ ε, con un dado
        formula = MathTex("z", "=", r"\mu", "+", r"\sigma", r"\odot", r"\epsilon", font_size=76,
                          color=INK).move_to([-0.9, -3.5, 0])
        for k in (0, 2, 4):
            formula[k].set_color(C_Z)
        dice = VGroup(RoundedRectangle(corner_radius=0.1, width=0.7, height=0.7, stroke_color=INK,
                                       stroke_width=4, fill_color=WHITE, fill_opacity=1))
        for dx, dy in [(-.18, .18), (.18, .18), (0, 0), (-.18, -.18), (.18, -.18)]:
            dice.add(Dot([dx, dy, 0], radius=0.055, color=INK))
        dice.move_to([1.9, -3.45, 0])
        noise = T("ruido gaussiano", 40, INK_SOFT).next_to(dice, RIGHT, buff=0.2)
        if noise.get_right()[0] > 4.4:
            noise.next_to(dice, DOWN, buff=0.1)
        self.P(Write(formula), run_time=0.7)
        self.P(FadeIn(dice), Rotate(dice, TAU), FadeIn(noise), run_time=0.5)

        # Nube y nace el punto z
        cloud_c = np.array([0, -4.85, 0])
        cloud = Ellipse(width=3.4, height=1.3, stroke_color=C_Z, stroke_width=3,
                        fill_color=C_Z, fill_opacity=0.12).move_to(cloud_c)
        rr = np.random.default_rng(5).normal(size=(40, 2)) * np.array([0.55, 0.2])
        cdots = VGroup(*[Dot(cloud_c + np.array([x, y, 0]), radius=0.035, color=C_Z,
                             fill_opacity=0.35) for x, y in rr])
        zdot = Dot(cloud_c + np.array([0.3, 0.1, 0]), radius=0.13, color=C_Z)
        zlab = M("z", 56, C_Z).next_to(zdot, UR, buff=0.05)
        self.P(GrowFromCenter(cloud), FadeIn(cdots), run_time=0.6)
        self.P(TransformFromCopy(formula[0], zdot), FadeIn(zlab), run_time=0.7)
        self.P(Flash(zdot, color=C_Z, line_length=0.18, flash_radius=0.25), run_time=0.3)

        self.carry["cloud"] = VGroup(cloud, cdots)
        self.carry["z"] = VGroup(zdot, zlab)
        self.end(keep=(cloud, cdots, zdot, zlab))

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 4 · EL ESPACIO LATENTE (28–36 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena4(self):
        self.begin(4)
        head = self.header("El espacio latente")
        cloud = self.carry.pop("cloud", None)
        zg = self.carry.pop("z", None)
        if cloud is None:
            cloud = VGroup(Ellipse(width=3.4, height=1.3, stroke_color=C_Z, stroke_width=3,
                                   fill_color=C_Z, fill_opacity=0.12).move_to([0, -4.75, 0]),
                           VGroup())
            zg = VGroup(Dot([0.3, -4.65, 0], radius=0.13, color=C_Z),
                        M("z", 56, C_Z).move_to([0.6, -4.4, 0]))
            self.add(cloud, zg)
        zdot, zlab = zg[0], zg[1]

        map_c, map_w, map_h = np.array([0, 2.85, 0]), 8.2, 6.4
        frame, clusters, labels, centers = build_latent_map(map_c, map_w, map_h)
        dim_lbl = T("16 dimensiones, proyectadas a 2D (PCA)", FS_SMALL, C_Z).next_to(frame, DOWN, 0.2)
        if dim_lbl.width > 8.6:
            dim_lbl.scale_to_fit_width(8.6)

        # Posiciones de z dentro de Hongo e Isola
        p_h = centers["Hongo"] + np.array([0.1, 0.05, 0])
        p_i = centers["Isola"] + np.array([-0.1, 0.0, 0])
        frame_fill = frame.copy().set_fill(C_Z, opacity=0.03)
        self.P(FadeIn(head), ReplacementTransform(cloud[0], frame_fill), FadeOut(cloud[1]),
               zdot.animate.move_to(p_h), FadeOut(zlab), run_time=1.1)
        self.P(LaggedStart(*[FadeIn(clusters[n], scale=0.8) for n in ZONE_POS], lag_ratio=0.2),
               LaggedStart(*[FadeIn(labels[n]) for n in ZONE_POS], lag_ratio=0.2), run_time=1.2)
        self.P(Write(dim_lbl), run_time=0.6)

        # Recuadro: diagrama de z (cambia de forma con continuidad)
        s = ValueTracker(1.0)   # 1 = hongo, 0 = isola
        inset_c = np.array([0, -3.55, 0])
        inset_box = RoundedRectangle(corner_radius=0.2, width=5.6, height=3.3, stroke_color=C_Z,
                                     stroke_width=3, fill_color=WHITE, fill_opacity=1).move_to(inset_c)
        ax, to_xy = mini_axes(inset_c + np.array([0.25, -0.25, 0]), 4.4, 2.2, fs=40)
        diag = always_redraw(lambda: diagram_curves(
            (1 - s.get_value()) * ISOLA + s.get_value() * HONGO, to_xy, sw=6))
        zdot.add_updater(lambda m: m.move_to(p_i + s.get_value() * (p_h - p_i)))
        link = always_redraw(lambda: DashedLine(zdot.get_center(), inset_box.get_top(),
                                                color=C_Z, stroke_width=2.5, dash_length=0.12))
        zdot.set_z_index(6)
        self.P(FadeIn(inset_box), FadeIn(ax), FadeIn(diag), Create(link), run_time=0.6)
        self.add(zdot)

        self.at(3.4)
        self.P(s.animate.set_value(0.0), run_time=1.6)
        self.P(Indicate(labels["Isola"], color=ZONE_COLORS["Isola"]), run_time=0.5)
        self.P(s.animate.set_value(1.0), run_time=1.6)
        self.P(Indicate(labels["Hongo"], color=ZONE_COLORS["Hongo"]), run_time=0.4)
        zdot.clear_updaters()
        self.carry["z"] = zdot
        self.end(keep=(zdot,))

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 5 · DECODIFICADOR Y SALIDAS (36–44 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena5(self):
        self.begin(5)
        head = self.header("Decodificador y salidas")
        zdot = self.carry.pop("z", None)
        if zdot is None:
            zdot = Dot([0, 6.2, 0], radius=0.13, color=C_Z)
            self.add(zdot)
        zc = np.array([0, 6.15, 0])
        zlab = M("z", 56, C_Z).next_to(zc, RIGHT, buff=0.2)
        self.P(FadeIn(head), zdot.animate.move_to(zc).scale(1.2), FadeIn(zlab), run_time=0.6)

        # (1) Decodificador: la pila de bloques invertida
        bx = -2.3
        faces = [0.45, 0.7, 1.0, 1.35]
        depths = [0.8, 0.55, 0.35, 0.2]
        ys = [4.35, 3.4, 2.3, 0.95]
        dec = VGroup(*[prism([bx, y, 0], f, d) for f, d, y in zip(faces, depths, ys)])
        dec_lbl = T("decodificador", 40, INK, weight=BOLD)
        dec_lbl.move_to([-4.3 + dec_lbl.width / 2, 6.0, 0])
        a1 = arrow(zc + np.array([-0.2, -0.12, 0]), np.array([bx + 0.15, ys[0] + 0.75, 0]),
                   color=C_Z, sw=5)
        small_stack = build_stack().scale(0.42).move_to([bx, -0.55, 0])
        rc = np.array([0.0, -3.95, 0])
        rec_ax, rec_xy = mini_axes(rc + np.array([0.3, -0.15, 0]), 5.4, 2.2, fs=40)
        rec = diagram_curves(HONGO, rec_xy, sw=6, dashed=True)
        a_stack = arrow(np.array([bx, ys[-1] - faces[-1] / 2, 0]), small_stack.get_top(), sw=4, buff=0.08,
                        tip=0.16)
        a_rec = arrow(small_stack.get_bottom(), np.array([-1.2, -2.55, 0]), sw=4, buff=0.08, tip=0.16)
        self.P(GrowArrow(a1), FadeIn(dec_lbl), run_time=0.5)
        self.P(LaggedStart(*[FadeIn(b, shift=DOWN * 0.2) for b in dec], lag_ratio=0.3), run_time=0.9)
        self.P(GrowArrow(a_stack), FadeIn(small_stack, shift=DOWN * 0.2), run_time=0.5)
        self.P(GrowArrow(a_rec), FadeIn(rec_ax), Create(rec), run_time=0.7)

        # (2) θ̂: 14 barras naranjas
        self.at(3.0)
        rng = np.random.default_rng(11)
        th = bar_vector(rng.uniform(0.2, 1.0, 14), C_THETA, bw=0.16, gap=0.07)
        th.move_to([2.15, 3.95, 0])
        th_lbl = VGroup(M(r"\hat{\boldsymbol{\theta}}", 60, C_THETA),
                        T("14 parámetros", 40, C_THETA)).arrange(RIGHT, buff=0.2)
        th_lbl.next_to(th, UP, buff=0.25)
        a2 = arrow(zc + np.array([0.2, -0.12, 0]), th_lbl.get_left() + LEFT * 0.05, color=C_Z, sw=5)
        self.P(GrowArrow(a2), FadeIn(th_lbl), run_time=0.4)
        self.P(LaggedStart(*[GrowFromEdge(b, DOWN) for b in th], lag_ratio=0.06), run_time=0.8)

        # (3) Zona (5 clases) + indicadores
        zone_lbl = T("zona (5 clases)", 40, INK, weight=BOLD).move_to([2.2, 2.25, 0])
        probs = [0.15, 0.22, 0.85, 0.12, 0.10]
        zb = VGroup(*[Rectangle(width=0.32, height=p, stroke_width=0, fill_opacity=1,
                                fill_color=ZONE_COLORS["Hongo"] if k == 2 else GRID_C)
                      for k, p in enumerate(probs)]).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
        zb.move_to([1.2, 1.2, 0]).align_to(np.array([0, 0.8, 0]), DOWN)
        zwin = T("Hongo", FS_LABEL, ZONE_COLORS["Hongo"], weight=BOLD).next_to(zb, RIGHT, buff=0.3)

        def gauge(label, frac, y):
            lab = T(label, 40, INK).move_to([2.2, y, 0])
            track = Line([0.9, y - 0.45, 0], [3.5, y - 0.45, 0], color=GRID_C, stroke_width=10)
            mk = Triangle(fill_color=INK, fill_opacity=1, stroke_width=0).scale(0.11).rotate(PI)
            mk.move_to(track.point_from_proportion(frac) + UP * 0.16)
            return VGroup(lab, track, mk)

        g1 = gauge("ancho de la isola", 0.25, 0.15)
        g2 = gauge("cuello del hongo", 0.6, -1.1)
        a3 = CurvedArrow(zc + np.array([0.12, -0.2, 0]), zone_lbl.get_left() + LEFT * 0.1,
                         angle=PI / 6, color=C_Z, stroke_width=5, tip_length=0.22)
        self.P(Create(a3), FadeIn(zone_lbl), run_time=0.5)
        self.P(LaggedStart(*[GrowFromEdge(b, DOWN) for b in zb], lag_ratio=0.1),
               FadeIn(zwin), run_time=0.6)
        self.P(FadeIn(g1, shift=UP * 0.1), FadeIn(g2, shift=UP * 0.1), run_time=0.5)
        self.P(Indicate(rec, color=None, scale_factor=1.04), Indicate(th, color=C_THETA),
               Indicate(zwin, color=ZONE_COLORS["Hongo"]), run_time=0.7)
        self.end()

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 6 · PEDIR UN DIAGRAMA POR SUS BIFURCACIONES (44–55 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena6(self):
        self.begin(6)
        head = self.header("Pedir bifurcaciones")
        map_c, map_w, map_h = np.array([0, -1.4, 0]), 8.2, 5.0
        frame, clusters, labels, centers = build_latent_map(map_c, map_w, map_h, fs=40)
        latent = VGroup(frame, *clusters.values(), *labels.values())
        mu_p = centers["Isola"] + np.array([0.15, -0.05, 0])
        mu_dot = Dot(mu_p, radius=0.13, color=C_Z).set_z_index(6)
        mu_lbl = M(r"\mu", 52, C_Z).next_to(mu_dot, DOWN, buff=0.08).set_z_index(6)

        t_txt = T("codificador de θ", 38, C_THETA, weight=BOLD)
        enc_t = VGroup(RoundedRectangle(corner_radius=0.18, width=t_txt.width + 0.4, height=0.95,
                                        stroke_color=C_THETA, stroke_width=4, fill_color=WHITE,
                                        fill_opacity=1), t_txt)
        enc_t.move_to([-4.35 + enc_t.width / 2, 3.3, 0])
        enc_d = VGroup(RoundedRectangle(corner_radius=0.18, width=2.9, height=0.95, stroke_color=C_D,
                                        stroke_width=4, fill_color=WHITE, fill_opacity=1),
                       M(r"p(z\mid D)", 54, C_D)).move_to([2.75, 3.3, 0])
        self.P(FadeIn(head), FadeIn(frame), *[FadeIn(c) for c in clusters.values()],
               *[FadeIn(l) for l in labels.values()], run_time=0.7)
        self.P(ApplyFunction(lambda m: dim(m, 0.4), latent), FadeIn(mu_dot, scale=0.5), FadeIn(mu_lbl),
               run_time=0.5)
        self.P(FadeIn(enc_t, shift=DOWN * 0.2), FadeIn(enc_d, shift=DOWN * 0.2), run_time=0.6)

        # Alineación contrastiva: θ y D caen cerca de μ del diagrama
        self.at(2.6)
        end_t = mu_p + np.array([-0.32, 0.22, 0])
        end_d = mu_p + np.array([0.34, 0.24, 0])
        path_t = ArcBetweenPoints(enc_t.get_bottom(), end_t, angle=PI / 3)
        path_d = ArcBetweenPoints(enc_d.get_bottom(), end_d, angle=-PI / 4)
        t_dot = Dot(enc_t.get_bottom(), radius=0.11, color=C_THETA).set_z_index(6)
        d_dot = Dot(enc_d.get_bottom(), radius=0.11, color=C_D).set_z_index(6)
        tr_t = CurvedArrow(enc_t.get_bottom(), end_t, angle=PI / 3, color=C_THETA, stroke_width=4,
                           tip_length=0.2)
        tr_d = CurvedArrow(enc_d.get_bottom(), end_d, angle=-PI / 4, color=C_D, stroke_width=4,
                           tip_length=0.2)
        self.P(MoveAlongPath(t_dot, path_t), MoveAlongPath(d_dot, path_d), Create(tr_t), Create(tr_d),
               run_time=1.4)
        al1 = T("alineación contrastiva", FS_LABEL, INK, weight=BOLD).move_to([0, -4.35, 0])
        al2 = T("InfoNCE + verosimilitud", 40, INK_SOFT).next_to(al1, DOWN, buff=0.15)
        self.P(Write(al1), FadeIn(al2), Circumscribe(VGroup(mu_dot, t_dot, d_dot), color=C_Z,
                                                    shape=Circle, buff=0.15), run_time=1.0)

        # Fondo atenuado y aparece la especificación D
        self.at(5.6)
        bg = VGroup(enc_t, tr_t, tr_d, t_dot, d_dot, mu_dot, mu_lbl, al1, al2)
        ax, f = eps_axis([-0.25, 5.25, 0], 7.0)
        flags = VGroup(flag(f(400)), flag(f(900)))
        d_lbl = M("D", 60, C_D).next_to(flags[1], RIGHT, buff=0.45).shift(UP * 0.35)
        self.P(ApplyFunction(lambda m: dim(m, 0.18), bg), FadeIn(ax), run_time=0.5)
        self.P(LaggedStart(*[GrowFromEdge(fl, DOWN) for fl in flags], lag_ratio=0.4),
               FadeIn(d_lbl), run_time=0.8)
        a_fd = arrow(np.array([1.9, 4.55, 0]), enc_d.get_top(), color=C_D, sw=5, buff=0.08)
        self.P(GrowArrow(a_fd), Indicate(enc_d, color=C_D, scale_factor=1.06), run_time=0.7)

        # p(z|D) -> región de candidatos (elipse verde) sobre el mapa
        ell = Ellipse(width=2.3, height=1.25, stroke_color=C_Z, stroke_width=5, fill_color=C_Z,
                      fill_opacity=0.18).move_to(centers["Isola"]).set_z_index(5)
        a_ell = CurvedArrow(enc_d.get_bottom() + DOWN * 0.05, ell.get_top() + UP * 0.05 + RIGHT * 0.3,
                            angle=-PI / 5, color=C_D, stroke_width=5, tip_length=0.22)
        self.P(Create(a_ell), labels["Isola"].animate.set_opacity(1).set_stroke(opacity=0), run_time=0.6)
        self.P(GrowFromCenter(ell), run_time=0.7)
        self.P(Indicate(ell, color=C_Z, scale_factor=1.08), run_time=0.6)

        self.carry["map"] = (frame, clusters, labels, centers, ell)
        self.end(keep=(frame, *clusters.values(), *labels.values(), ell))

    # ═══════════════════════════════════════════════════════════════════
    # ESCENA 7 · DISEÑO INVERSO Y CIERRE (55–67 s)
    # ═══════════════════════════════════════════════════════════════════
    def escena7(self):
        self.begin(7)
        head = self.header("Diseño inverso")
        carried = self.carry.pop("map", None)
        if carried is None:
            frame, clusters, labels, centers = build_latent_map([0, -1.4, 0], 8.2, 5.0, fs=40)
            ell = Ellipse(width=2.3, height=1.25, stroke_color=C_Z, stroke_width=5, fill_color=C_Z,
                          fill_opacity=0.18).move_to(centers["Isola"])
            self.add(frame, *clusters.values(), *labels.values(), ell)
        else:
            frame, clusters, labels, centers, ell = carried
        latent = VGroup(frame, *clusters.values(), *labels.values(), ell)
        self.P(FadeIn(head), latent.animate.scale(0.52).move_to([0, 4.55, 0]), run_time=0.7)

        # Seis candidatos caen dentro de la elipse
        ec, ew, eh = ell.get_center(), ell.width, ell.height
        offs = [(-0.28, 0.15), (0.0, 0.25), (0.28, 0.12), (-0.22, -0.18), (0.05, -0.08), (0.27, -0.2)]
        cands = VGroup(*[Dot(ec + np.array([ox * ew, oy * eh, 0]), radius=0.08, color=C_Z).set_z_index(7)
                         for ox, oy in offs])
        self.P(LaggedStart(*[FadeIn(c, shift=DOWN * 0.8) for c in cands], lag_ratio=0.15), run_time=0.8)

        # Cada uno se decodifica a θ y a un mini-diagrama
        F1, F2 = 400 / 1500, 900 / 1500
        init = [(0.20, 0.52), (0.33, 0.70), (0.22, 0.66), (0.31, 0.55), (0.18, 0.63), (0.35, 0.68)]
        resid = [(0.02, -0.015), (0.0, 0.0), (-0.015, 0.02), (0.012, 0.01), (-0.02, -0.012), (0.015, 0.018)]
        best = 1
        prog = ValueTracker(0.0)
        cols = [-2.9, 0.0, 2.9]
        rows = [1.35, -1.45]
        panels, parts = VGroup(), []
        rng = np.random.default_rng(21)
        for k in range(6):
            pc = np.array([cols[k % 3], rows[k // 3], 0])
            fr = RoundedRectangle(corner_radius=0.15, width=2.78, height=2.65, stroke_color=GRID_C,
                                  stroke_width=3).move_to(pc)
            th = bar_vector(rng.uniform(0.08, 0.42, 14), C_THETA, bw=0.1, gap=0.055)
            th.move_to(pc + UP * 0.92)
            dc = pc + np.array([0.05, -0.4, 0])
            o = dc + np.array([-1.15, -0.72, 0])
            axs = VGroup(Line(o, o + RIGHT * 2.3, color=INK, stroke_width=2.5),
                         Line(o, o + UP * 1.5, color=INK, stroke_width=2.5))
            xy = box_map(dc, 2.3, 1.45)
            marks = VGroup()
            for fu in (F1, F2):
                marks.add(DashedLine(xy(fu, 0), xy(fu, 1.0), color=C_D, stroke_width=2.5,
                                     dash_length=0.08))
                marks.add(Polygon(xy(fu, 1.0), xy(fu, 1.0) + np.array([0.18, -0.07, 0]),
                                  xy(fu, 1.0) + np.array([0, -0.14, 0]), fill_color=C_D,
                                  fill_opacity=1, stroke_width=0))

            def make_diag(k=k, xy=xy):
                t = prog.get_value()
                uL = init[k][0] + t * (F1 + resid[k][0] - init[k][0])
                uR = init[k][1] + t * (F2 + resid[k][1] - init[k][1])
                return diagram_curves(isola_ctrl(uL, uR), xy, sw=3.5)

            def make_grads(k=k, xy=xy):
                t = prog.get_value()
                g = VGroup()
                for idx, ftar in ((0, F1), (1, F2)):
                    u0 = init[k][idx] + t * (ftar + resid[k][idx] - init[k][idx])
                    du = ftar - u0
                    if abs(du) > 0.02 and t < 0.98:
                        a = xy(u0, 0.6)
                        b = xy(u0 + du * 0.9, 0.6)
                        g.add(Arrow(a, b, buff=0, color=INK, stroke_width=4, tip_length=0.12,
                                    max_tip_length_to_length_ratio=0.6))
                return g

            diag = always_redraw(make_diag)
            panels.add(VGroup(fr, th, axs, marks))
            parts.append((fr, th, axs, marks, diag, make_grads))

        self.P(LaggedStart(*[AnimationGroup(TransformFromCopy(cands[k], parts[k][1]),
                                            FadeIn(VGroup(parts[k][0], parts[k][2], parts[k][3])),
                                            FadeIn(parts[k][4]))
                             for k in range(6)], lag_ratio=0.12), run_time=1.3)

        # Refinamiento de Dalchau: gradientes mueven las bifurcaciones a las banderas
        ref1 = T("refinamiento de Dalchau", FS_LABEL, INK, weight=BOLD).move_to([0, -3.4, 0])
        ref2 = T("gradientes por el teorema de la función implícita", 40, INK_SOFT)
        if ref2.width > 8.6:
            ref2.scale_to_fit_width(8.6)
        ref2.next_to(ref1, DOWN, buff=0.15)
        grads = [always_redraw(p[5]) for p in parts]
        self.P(FadeIn(ref1), FadeIn(ref2), *[FadeIn(g) for g in grads], run_time=0.5)
        self.P(prog.animate.set_value(1.0), run_time=1.5, rate_func=smooth)

        # Un candidato exitoso en verde brillante
        fr_b = parts[best][0]
        ok = check_mark(fr_b.get_corner(UR) + np.array([-0.35, -0.35, 0]), s=0.9)
        self.P(fr_b.animate.set_stroke(C_Z_BRIGHT, width=8), cands[best].animate.set_color(C_Z_BRIGHT).scale(1.6),
               Create(ok), run_time=0.6)

        # Barra comparativa final
        self.at(4.9)
        for g in grads:
            g.clear_updaters()
        for p in parts:
            p[4].clear_updaters()
        rest = [m for m in self.mobjects if m not in (self.sub_band, self.sub_mob, head)]
        self.P(*[FadeOut(m) for m in rest], run_time=0.4)

        cap = T("Diagramas con isola", 52, INK, weight=BOLD).move_to([0, 4.5, 0])
        L = 6.0
        x0 = -4.0

        def hbar(y, frac, color, label, val):
            lab = T(label, FS_SMALL, INK).move_to([0, y + 0.62, 0]).align_to(np.array([x0, 0, 0]), LEFT)
            track = Rectangle(width=L, height=0.55, stroke_width=0, fill_color=PANEL,
                              fill_opacity=1).move_to([x0 + L / 2, y, 0])
            bar = Rectangle(width=L * frac, height=0.55, stroke_width=0, fill_color=color,
                            fill_opacity=1).move_to([x0 + L * frac / 2, y, 0])
            v = T(val, 50, color, weight=BOLD).next_to(track, RIGHT, buff=0.2)
            return lab, track, bar, v

        b1 = hbar(2.6, 28 / 30, C_Z, "Propuesta latente + refinamiento", "28/30")
        b2 = hbar(0.8, 9 / 30, INK_SOFT, "Inicios aleatorios", "9/30")
        self.P(FadeIn(cap), FadeIn(b1[0]), FadeIn(b1[1]), run_time=0.5)
        self.P(GrowFromEdge(b1[2], LEFT), FadeIn(b1[3]), run_time=0.9)
        self.at(8.3)
        self.P(FadeIn(b2[0]), FadeIn(b2[1]), run_time=0.4)
        self.P(GrowFromEdge(b2[2], LEFT), FadeIn(b2[3]), run_time=0.8)

        title = lines_text(["Atlas latente de", "diagramas de bifurcación"], FS_TITLE, INK, BOLD, buff=0.2)
        if title.width > 8.5:
            title.scale_to_fit_width(8.5)
        title.move_to([0, -2.4, 0])
        underline = Line([-3.2, -3.55, 0], [3.2, -3.55, 0], color=C_Z, stroke_width=6)
        self.P(Write(title), run_time=1.1)
        self.P(Create(underline), run_time=0.5)
        self.end(fade=False)


# ═══════════════════════════════════════════════════════════════════════
# Escenas sueltas (útiles para ajustar tiempos una por una)
# ═══════════════════════════════════════════════════════════════════════
class Escena1(AtlasLatente):
    ESCENAS = (1,)


class Escena2(AtlasLatente):
    ESCENAS = (2,)


class Escena3(AtlasLatente):
    ESCENAS = (3,)


class Escena4(AtlasLatente):
    ESCENAS = (4,)


class Escena5(AtlasLatente):
    ESCENAS = (5,)


class Escena6(AtlasLatente):
    ESCENAS = (6,)


class Escena7(AtlasLatente):
    ESCENAS = (7,)
