"""ACTSNet architecture figure — vector SVG, rendered to PDF/PNG with cairosvg.

Every tensor shape in the figure is taken from actsnet/model.py with the defaults used
in run_loso.py (n_groups=3, group_conv_filters=128, conv_filters=[128,256,128],
kernel_sizes=[8,5,3], prototype_dim=128, latent_dim_u=64). Input is the (C*S, T) view of
the cache: 19 channels x 5 sub-bands = 95 rows.

    python make_arch.py            -> arch.svg, arch.pdf, arch.png (300 dpi @ 180 mm)
"""
import subprocess
import sys
from pathlib import Path

W, H = 1840, 1036
FONT = "'Nimbus Sans', FreeSans, Helvetica, Arial, sans-serif"
MONO = "'Nimbus Mono PS', 'DejaVu Sans Mono', Menlo, monospace"

# Okabe-Ito, colour-blind safe. One hue per functional block, light tints for fills.
C = dict(
    ink="#1f1f1f", muted="#5c5c5c", faint="#8a8a8a", line="#3a3a3a", rule="#c9c9c9",
    b1="#0072B2", b1f="#E3EEF8", b1m="#9DC3E4",       # branch 1 — multi-scale (blue)
    b2="#D55E00", b2f="#FBE9DD", b2m="#F0B48C",       # branch 2 — attentional conv (vermilion)
    fu="#4d4d4d", fuf="#EFEFEF",                      # fusion (grey)
    hd="#009E73", hdf="#E0F3EC", hdm="#8ED4BC",       # prototypical head (green)
    sw="#7a7a7a", swf="#F7F7F7",                      # swappable-component strip
    k0="#0072B2", k1="#D55E00", k2="#CC79A7", k3="#009E73",  # class colours in the sketch
)

out = []
def emit(s): out.append(s)

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def text(x, y, s, size=15, fill=None, anchor="middle", weight="normal", style="normal",
         family=FONT, dy=0, opacity=1.0):
    fill = fill or C["ink"]
    emit(f'<text x="{x}" y="{y + dy}" font-family="{family}" font-size="{size}" '
         f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}" '
         f'opacity="{opacity}">{s}</text>')

def lines(x, y, items, size=15, lh=None, **kw):
    """Multi-line text; items may contain inline <tspan> markup already escaped."""
    lh = lh or size * 1.28
    for i, s in enumerate(items):
        text(x, y + i * lh, s, size=size, **kw)

def box(x, y, w, h, fill, stroke, r=8, sw=1.6, dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    emit(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" ry="{r}" fill="{fill}" '
         f'stroke="{stroke}" stroke-width="{sw}"{d} opacity="{opacity}"/>')

def arrow(x1, y1, x2, y2, color=None, sw=1.8, head=True, dash=None):
    color = color or C["line"]
    m = ' marker-end="url(#ah)"' if head else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    emit(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
         f'stroke-width="{sw}"{m}{d} stroke-linecap="round"/>')

def path(d, color=None, sw=1.8, head=True, dash=None, fill="none"):
    color = color or C["line"]
    m = ' marker-end="url(#ah)"' if head else ""
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    emit(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}"{m}{dd} '
         f'stroke-linecap="round" stroke-linejoin="round"/>')

def shape(x, y, s, size=12):
    """Tensor-shape annotation in monospace, muted."""
    text(x, y, s, size=size, fill=C["muted"], family=MONO)

def stage(x, y, w, h, title, sub=None, fill=None, stroke=None, tsize=15, ssize=12, r=8):
    box(x, y, w, h, fill, stroke, r=r)
    cy = y + h / 2
    if sub:
        text(x + w / 2, cy - 4, title, size=tsize, weight="600")
        text(x + w / 2, cy + 15, sub, size=ssize, fill=C["muted"])
    else:
        text(x + w / 2, cy + 5, title, size=tsize, weight="600")

GLYPH = "'DejaVu Sans', sans-serif"   # has ℝ ‖ ⊙ ⊤ ★ ◎ that FreeSans lacks

def R(n):
    """Run = (text, opts). opts: b(bold) i(italic) g(glyph font) sup sub mono size."""
    return n

def mtext(cx, y, runs, size=13, anchor="middle", fill=None, weight="normal"):
    """Mixed-style text laid out as tspans with an explicit width estimate for centring
    (cairosvg mis-centres <text> that contains tspans with dy/font-size changes)."""
    fill = fill or C["ink"]
    est = 0.0
    parts = []
    for t, o in runs:
        sz = o.get("size", size)
        if o.get("sup") or o.get("sub"):
            sz = round(size * 0.72, 1)
        fam = GLYPH if o.get("g") else (MONO if o.get("mono") else FONT)
        w = o.get("b") and "bold" or weight
        st = o.get("i") and "italic" or "normal"
        dy = -size * 0.38 if o.get("sup") else (size * 0.28 if o.get("sub") else 0)
        # width estimate: FreeSans ≈ 0.55 em per char, bold slightly wider, mono 0.6
        k = 0.6 if o.get("mono") else (0.58 if w == "bold" else 0.54)
        est += len(t) * sz * k
        dyattr = f' dy="{dy}"' if dy else ""
        parts.append(f'<tspan font-family="{fam}" font-size="{sz}" font-weight="{w}" '
                     f'font-style="{st}"{dyattr}>{t}</tspan>')
        if dy:   # reset the baseline for whatever follows
            parts.append(f'<tspan dy="{-dy}" font-size="{sz}"> </tspan>'); est += sz * 0.3
    x = cx - est / 2 if anchor == "middle" else (cx - est if anchor == "end" else cx)
    emit(f'<text x="{x:.1f}" y="{y}" fill="{fill}" text-anchor="start" font-family="{FONT}" '
         f'font-size="{size}">{"".join(parts)}</text>')

def star(cx, cy, r, fill):
    pts = []
    import math
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = -math.pi / 2 + i * math.pi / 5
        pts.append(f"{cx + rr * math.cos(a):.1f},{cy + rr * math.sin(a):.1f}")
    emit(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="white" stroke-width="1"/>')

def ring(cx, cy, col, r=3.2):
    emit(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{col}" opacity="0.6"/>')
    emit(f'<circle cx="{cx}" cy="{cy}" r="{r + 2.8}" fill="none" stroke="{col}" stroke-width="1.2" opacity="0.85"/>')

def bf(s):
    return f'<tspan font-weight="bold">{s}</tspan>'

# ───────────────────────────────────────────────────────────────── header
emit(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
emit('<defs>'
     '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
     'orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#3a3a3a"/></marker>'
     '<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
     f'orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="{C["hd"]}"/></marker>'
     '</defs>')
emit(f'<rect width="{W}" height="{H}" fill="white"/>')

# ═══════════════════════════════════════════════════════ panel frames
PA = (30, 30, 1160, 690)      # encoder
PB = (1210, 30, 600, 690)     # head
PC = (30, 745, 1780, 261)     # swappable components

for (x, y, w, h), label, letter in [(PA, "Encoder", "A"),
                                    (PB, "Attentional prototypical head", "B"),
                                    (PC, "Controlled comparisons: encoder × head factorial and single-component ablations", "C")]:
    box(x, y, w, h, "white", C["rule"], r=10, sw=1.2)
    text(x + 16, y + 26, letter, size=18, weight="bold", anchor="start")
    text(x + 40, y + 26, label, size=15, anchor="start", fill=C["muted"])
    if letter == "A":
        mtext(x + 104, y + 26, [("f", {"i": 1}), ("(·)", {})], size=15, anchor="start", fill=C["muted"])

# ═══════════════════════════════════════════════════════ A · input tensor
IX, IY, IW, IH = 60, 300, 120, 150
for b in range(5):
    y0 = IY + b * IH / 5
    box(IX, y0, IW, IH / 5, ["#f4f4f4", "#e9e9e9"][b % 2], "none", r=0, sw=0)
    for i in range(1, 19, 3):
        arrow(IX + 6, y0 + i * (IH / 5) / 19, IX + IW - 6, y0 + i * (IH / 5) / 19,
              color="#bdbdbd", sw=0.8, head=False)
box(IX, IY, IW, IH, "none", C["ink"], r=4, sw=1.4)
mtext(IX + IW / 2, IY - 18, [("X", {"b": 1})], size=17)
arrow(IX + 30, IY + IH + 12, IX + IW - 30, IY + IH + 12, color=C["faint"], sw=1.0)
text(IX + IW / 2, IY + IH + 30, "t", size=11, fill=C["faint"], style="italic")
lines(IX + IW / 2, IY + IH + 52, ["19 channels × 5 sub-bands", "= 95 rows × T samples"],
      size=12, fill=C["muted"])
arrow(IX + IW, IY + 30, 262, 190, sw=1.8)
arrow(IX + IW, IY + IH - 30, 262, 585, sw=1.8)

# ═══════════════════════════════════════════════════════ A · branch 1
LX0, LX1 = 250, 1150
box(LX0, 100, LX1 - LX0, 200, C["b1f"], "none", r=12)
text(LX0 + 16, 124, "Branch 1 · multi-scale encoder", size=14, weight="600", fill=C["b1"], anchor="start")
text(LX0 + 16, 142, "inherited unchanged from TapNet", size=11, fill=C["muted"], anchor="start")

gx, gy = 262, 163
for i, (col, n) in enumerate([(C["b1"], 31), ("#2E86C1", 31), ("#5A9FD0", 33)]):
    box(gx, gy + i * 36, 124, 30, col, "none", r=3)
    text(gx + 62, gy + i * 36 + 20, f"group {i + 1} · {n} rows", size=11, fill="white", weight="600")
text(gx + 62, gy + 3 * 36 + 10, "random row permutation · fixed per seed", size=10.5, fill=C["muted"])
arrow(gx + 124, gy + 52, 430, gy + 52, sw=1.6)

sx, sy = 430, 160
for off in (14, 7, 0):
    box(sx + off, sy + off, 210, 96, "white", C["b1"], r=8, sw=1.4)
lines(sx + 105, sy + 30, ["Conv1D  k=8, 128", "BatchNorm · ReLU", "global avg-pool over t"],
      size=13, weight="600")
text(sx + 112, sy + 124, "shared weights, applied to each group", size=11, fill=C["muted"])
arrow(sx + 224, sy + 55, 722, sy + 55, sw=1.6)
shape(688, sy + 44, "3 × 128", size=11)

mx, my = 722, 185
box(mx, my, 138, 60, "white", C["b1"], r=8, sw=1.4)
text(mx + 69, my + 24, "concat", size=13, weight="600")
mtext(mx + 69, my + 46, [("m", {"b": 1}), (" ∈ ", {}), ("ℝ", {"g": 1}), ("384", {"sup": 1})], size=13)

# ═══════════════════════════════════════════════════════ A · branch 2
box(LX0, 470, LX1 - LX0, 236, C["b2f"], "none", r=12)
text(LX0 + 16, 494, "Branch 2 · Attentional Convolution (AC) encoder", size=14, weight="600",
     fill=C["b2"], anchor="start")
text(LX0 + 16, 512, "replaces TapNet's LSTM branch · contributes nothing to f(X) (see note)", size=11, fill=C["muted"], anchor="start")

ly = 590
emit('<g opacity="0.5">')
stage(262, ly - 28, 88, 56, "1×1 Conv", "95 → 128", "white", C["b2"], tsize=13, ssize=11)
arrow(350, ly, 372, ly, sw=1.6)
specs = [("Conv1D k=8", "128"), ("Conv1D k=5", "256"), ("Conv1D k=3", "128")]
bx = 372
for i, (t, ch) in enumerate(specs):
    box(bx, ly - 40, 104, 80, "white", C["b2"], r=8, sw=1.4)
    lines(bx + 52, ly - 16, [t, "IN · PReLU"], size=12, weight="600", lh=17)
    shape(bx + 52, ly + 28, f"{ch} × T")
    arrow(bx + 104, ly, bx + 124, ly, sw=1.6)
    bx += 124
ax_ = bx
box(ax_, ly - 40, 116, 80, "white", C["b2"], r=8, sw=2.2)
text(ax_ + 58, ly - 18, "AC gate", size=13, weight="700", fill=C["b2"])
mtext(ax_ + 58, ly + 3, [("softmax", {}), ("feat", {"sub": 1}), ("(", {}), ("H", {"b": 1}),
                         (") ", {}), ("⊙", {"g": 1}), (" ", {}), ("H", {"b": 1})], size=12)
text(ax_ + 58, ly + 24, "self-gating · no query", size=10.5, fill=C["muted"])
fx = ax_ + 138
arrow(ax_ + 116, ly, fx, ly, sw=1.6)
box(fx, ly - 40, 116, 80, "white", C["b2"], r=8, sw=1.4)
lines(fx + 58, ly - 18, ["FC 128 → 128 · σ", "InstanceNorm", "global avg-pool"], size=11.5,
      weight="600", lh=16)
emit('</g>')
mtext(fx + 58, ly + 62, [("a", {"b": 1}), (" ≡ 0", {"g": 1}), (" at inference", {})], size=13, fill=C["b2"])
# 修訂時發現:InstanceNorm(無 affine)沿時間零均值化後再沿時間取平均 → a 在推論時恆為 0
box(fx - 142, ly + 72, 400, 46, "#FFF4F2", C["b2"], r=6, sw=1.2, dash="4,3")
mtext(fx + 58, ly + 89, [("branch shown as designed; as implemented it is inert:", {})], size=10.5, fill=C["b2"])
text(fx + 58, ly + 107, "InstanceNorm (no affine) → mean over the same time axis = 0 — see Methods", size=9.5, fill=C["b2"])

# ═══════════════════════════════════════════════════════ A · fusion
FX, FY, FW, FH = 1035, 330, 135, 110
box(FX, FY, FW, FH, C["fuf"], C["fu"], r=10, sw=1.6)
mtext(FX + FW / 2, FY + 30, [("concat [", {}), ("m", {"b": 1}), ("; ", {}), ("a", {"b": 1}), ("]", {})], size=13, weight="600")
text(FX + FW / 2, FY + 52, "512 → FC → 128", size=13, weight="600")
mtext(FX + FW / 2, FY + 82, [("f", {"i": 1}), ("(", {}), ("X", {"b": 1}), (") = ", {}), ("W", {"b": 1}), ("f", {"sub": 1}), ("[", {}), ("m", {"b": 1}), ("; ", {}), ("a", {"b": 1}), ("]", {})], size=12.5)
mtext(FX + FW / 2, FY + 100, [("∈ ", {}), ("ℝ", {"g": 1}), ("128", {"sup": 1})], size=12)
path(f"M {mx + 138} {my + 30} C 960 {my + 30}, 930 {FY + 36}, {FX} {FY + 36}", sw=1.8)
path(f"M {fx + 116} {ly} C 1030 {ly}, 990 {FY + 76}, {FX} {FY + 76}", sw=1.4, color=C["faint"], dash="5,4")
# z → panel B (orthogonal route that avoids the sketch)
ZY = FY + 55
path(f"M {FX + FW} {ZY} L 1238 {ZY} Q 1246 {ZY} 1246 {ZY + 8} L 1246 512 Q 1246 520 1254 520 L 1288 520", sw=2.2)
mtext(1205, ZY - 10, [("f", {"i": 1}), ("(", {}), ("X", {"b": 1}), (")", {})], size=13)

# ═══════════════════════════════════════════════════════ B · support side
SX = 1232
text(SX, 90, "support set", size=14, weight="600", anchor="start")
text(SX, 108, "labelled training windows only", size=11, fill=C["muted"], anchor="start")
for i, col in enumerate([C["k0"], C["k1"], C["k2"]]):
    box(SX + i * 10, 122 + i * 8, 54, 40, "white", col, r=3, sw=1.4)
arrow(SX + 82, 150, SX + 122, 150, sw=1.6)
box(SX + 124, 132, 40, 36, C["fuf"], C["fu"], r=6)
text(SX + 144, 156, "f", size=15, style="italic", weight="600")
arrow(SX + 166, 150, SX + 205, 150, sw=1.6)
mtext(SX + 210, 154, [("{", {}), ("f", {"b": 1}), ("i", {"sub": 1}), (" : ", {}), ("y", {"i": 1}), ("i", {"sub": 1}),
                      (" = ", {}), ("k", {"i": 1}), ("} · support embeddings of class ", {}), ("k", {"i": 1})],
      size=12.5, anchor="start")

EX, EY, EW, EH = 1300, 185, 265, 245
box(EX, EY, EW, EH, "#fbfbfb", C["rule"], r=8, sw=1.0)
mtext(EX + 8, EY + EH - 8, [("embedding space ", {}), ("ℝ", {"g": 1}), ("128", {"sup": 1}), (" · sketch", {})],
      size=10.5, fill=C["faint"], anchor="start")
import random
random.seed(3)
clusters = [((EX + 70, EY + 78), C["k0"]), ((EX + 195, EY + 65), C["k1"]),
            ((EX + 95, EY + 178), C["k2"]), ((EX + 205, EY + 170), C["k3"])]
protos = []
for (cx, cy), col in clusters:
    pts = [(cx + random.gauss(0, 20), cy + random.gauss(0, 15)) for _ in range(9)]
    for px, py in pts[3:]:
        emit(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}" opacity="0.55"/>')
    for px, py in pts[:3]:
        ring(px, py, col)
    hx = sum(p[0] for p in pts) / 9; hy = sum(p[1] for p in pts) / 9
    protos.append((hx, hy, col))
qx, qy = EX + 140, EY + 118
for hx, hy, col in protos:
    arrow(qx, qy, hx, hy, color=C["faint"], sw=1.0, head=False, dash="3,3")
for hx, hy, col in protos:
    star(hx, hy, 9, col)
emit(f'<circle cx="{qx}" cy="{qy}" r="5.5" fill="white" stroke="{C["ink"]}" stroke-width="2"/>')
mtext(qx + 9, qy - 7, [("f", {"i": 1}), ("(", {}), ("X", {"b": 1}), (")", {})], size=13, anchor="start")

QX = 1585
mtext(QX, 212, [("p", {"b": 1}), ("k", {"sub": 1}), (" = Σ", {}), ("i", {"sub": 1}), (" α", {}),
                ("k,i", {"sub": 1}), (" ", {}), ("f", {"b": 1}), ("i", {"sub": 1})], size=13, anchor="start")
mtext(QX, 240, [("α", {}), ("k,i", {"sub": 1}), (" = softmax", {}), ("i", {"sub": 1}), ("(", {}), ("w", {"b": 1}), ("k", {"sub": 1}),
                ("⊤", {"g": 1, "sup": 1}), (" tanh(", {}), ("V", {"b": 1}), ("k", {"sub": 1}), (" ", {}),
                ("f", {"b": 1}), ("i", {"sub": 1}), ("))", {})], size=13, anchor="start")
mtext(QX, 270, [("V", {"b": 1}), ("k", {"sub": 1}), (" ∈ ", {}), ("ℝ", {"g": 1}), ("64×128", {"sup": 1}),
                (",  ", {}), ("w", {"b": 1}), ("k", {"sub": 1}), (" ∈ ", {}), ("ℝ", {"g": 1}), ("64", {"sup": 1})],
      size=11.5, fill=C["muted"], anchor="start")
lines(QX, 290, ["learned per class; the weights depend on", "the support set only, not on the query"],
      size=11.5, fill=C["muted"], anchor="start", lh=16)
star(QX + 6, 342, 7, C["faint"]); text(QX + 20, 346, "prototype", size=12, anchor="start", fill=C["muted"])
ring(QX + 6, 364, C["faint"]); text(QX + 20, 368, "higher attention weight", size=12, anchor="start", fill=C["muted"])

# ═══════════════════════════════════════════════════════ B · query / classify
text(1262, 480, "query", size=13, weight="600", anchor="start")
box(1288, 490, 200, 60, C["hdf"], C["hd"], r=8, sw=1.6)
mtext(1388, 514, [("d", {"i": 1}), ("k", {"sub": 1}), (" = ", {}), ("‖", {"g": 1}), (" ", {}), ("f", {"i": 1}), ("(", {}),
                  ("X", {"b": 1}), (") − ", {}), ("p", {"b": 1}), ("k", {"sub": 1}), (" ", {}), ("‖", {"g": 1}), ("2", {"sup": 1})], size=13)
text(1388, 538, "squared Euclidean, k = 1 … K", size=11, fill=C["muted"])
arrow(1488, 520, 1526, 520, sw=1.6)
box(1526, 490, 264, 60, C["hdf"], C["hd"], r=8, sw=1.6)
mtext(1658, 514, [("P(y = k | ", {}), ("X", {"b": 1}), (") = softmax", {}), ("k", {"sub": 1}), ("(−d", {}),
                  ("k", {"sub": 1}), (")", {})], size=13, weight="600")
text(1658, 538, "trained with negative log-likelihood on the query", size=11, fill=C["muted"])

box(1232, 578, 558, 118, "white", C["hd"], r=8, sw=1.2, dash="5,4")
text(1246, 600, "what serves as the support set", size=12.5, weight="600", anchor="start", fill=C["hd"])
lines(1246, 621, ["training   the mini-batch itself — or, in the disjoint variant, a class-stratified",
                  "                 half of it that is disjoint from the query half",
                  "inference  a class-stratified sample of ≤ 5000 training embeddings, every class",
                  "                 guaranteed present; the test fold never contributes"],
      size=11.3, anchor="start", lh=17, fill=C["ink"])

# ═══════════════════════════════════════════════════════ C · encoder × head factorial
GX, GY = 45, 785            # grid origin
RW, CW, RH = 250, 300, 62   # row-label width, cell width, cell height
HDR = 34
# column headers (head)
text(GX + RW + CW * 0.5, GY + 22, "prototypical head", size=13, weight="700", fill=C["hd"])
text(GX + RW + CW * 1.5, GY + 22, "linear + softmax head", size=13, weight="700", fill=C["fu"])
# row labels (encoder)
rows = [("ACTSNet encoder", "multi-scale branch (+ inert AC branch)", C["b1"]),
        ("BigCNN encoder", "plain CNN, size-matched (543k)", C["fu"])]
cells = [[("ACTSNet", "released implementation", C["b1"], C["b1f"]),
          ("ACTSNet + softmax", "prototypical head → linear softmax layer", C["fu"], "#F3F3F3")],
         [("BigCNN + prototypical head", "BigCNN encoder, ACTSNet's head unchanged", C["hd"], C["hdf"]),
          ("BigCNN", "size-matched baseline", C["fu"], "#F3F3F3")]]
for r, (lab, sublab, col) in enumerate(rows):
    y = GY + HDR + r * (RH + 10)
    text(GX + 8, y + 26, lab, size=13, weight="700", fill=col, anchor="start")
    text(GX + 8, y + 44, sublab, size=10.5, fill=C["muted"], anchor="start")
    for c in range(2):
        t, st, stroke, fill = cells[r][c]
        x = GX + RW + c * CW
        box(x + 6, y, CW - 12, RH, fill, stroke, r=8, sw=1.6 if (r, c) in ((0, 0), (1, 0)) else 1.2)
        text(x + CW / 2, y + 26, t, size=13, weight="700", fill=C["ink"])
        text(x + CW / 2, y + 45, st, size=10.5, fill=C["muted"])
# bracket note: the factorial separates architecture from objective
text(GX + RW + CW, GY + HDR + 2 * (RH + 10) + 8, "rows vary the architecture, columns the objective — each is isolated with the other held fixed",
     size=10.5, fill=C["muted"])

# extra single-component ablations (right of the grid)
EX0 = GX + RW + 2 * CW + 40
text(EX0, GY + 22, "additional variants, each changing one component", size=13, weight="700", fill=C["ink"], anchor="start")
extras = [("TapNet · recurrent branch in place of the AC branch", "single-layer LSTM over the projected input (the original TapNet branch)", C["b2"]),
          ("ACTSNet-c · corrected AC branch", "average over time, then normalise, so the AC output is not zero", C["b2"]),
          ("multi-scale branch removed", "final projection resized to the AC branch alone", C["b1"]),
          ("disjoint support / query", "class-stratified, disjoint support and query halves in every training batch", C["hd"])]
for k, (t, st, col) in enumerate(extras):
    y = GY + HDR + k * 42
    box(EX0, y, 560, 37, "white", col, r=6, sw=1.2, dash="4,3")
    text(EX0 + 12, y + 16, t, size=12.5, weight="700", fill=col, anchor="start")
    text(EX0 + 12, y + 30, st, size=10, fill=C["muted"], anchor="start")
text(EX0 + 560, GY + HDR + 4 * 42 + 8,
     "every variant: same folds, seeds, support-set construction, training loop, selection rule, batch size",
     size=10.5, fill=C["faint"], anchor="end")

emit('</svg>')

here = Path(__file__).resolve().parent
svg = here / "arch.svg"
svg.write_text("\n".join(out), encoding="utf-8")
print(f"wrote {svg}")

try:
    import cairosvg
except ImportError:
    sys.exit("cairosvg not available in this interpreter; run with the system python3")
figdir = here.parent
cairosvg.svg2pdf(url=str(svg), write_to=str(figdir / "arch.pdf"))
# 180 mm at 300 dpi = 2126 px
cairosvg.svg2png(url=str(svg), write_to=str(figdir / "arch.png"), output_width=2126)
print(f"wrote {figdir/'arch.pdf'}  {figdir/'arch.png'}")
