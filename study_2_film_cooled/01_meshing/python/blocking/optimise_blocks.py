#!/usr/bin/env python3
"""
Automatic blocking optimiser for the 7-7-7 film-cooling plate-plane mesh.

Replaces hand-tuned sliders. The eight free parameters of the blocking

    x1, x2          streamwise position of the outer vertical cuts
    xe_up, xe_dn    where the corner rays meet the spanwise boundary
    ye_up, ye_dn    where the laterals meet the outer cuts
    kl0, kl1        lateral end-tangent magnitudes (collar end, cut end)
    kr0, kr1        ray end-tangent magnitudes (collar end, wall end)

The two ends of each curve carry INDEPENDENT tangent magnitudes.  A single
shared magnitude couples them: holding the radial direction at the collar
necessarily bulges the far end too, so the optimiser can only buy one
condition by paying for the other, and drives both to zero.  Split apart,
it consistently pins the arrival magnitude to its ceiling and the departure
magnitude to its floor - the perpendicular arrival is worth enforcing, the
radial departure is not.  That is a property of the node valence: the
arrival lands on a 3-edge T-node where perpendicular genuinely splits 180
into two 90s, while the collar corner is 5-valent and cannot reach 90
whatever direction the curve leaves on.

are chosen by minimising a mesh-quality objective evaluated on a coarse
transfinite-interpolation mesh of the eight blocks whose shape those
parameters control (4 petals + 4 corner blocks). The inlet and outlet
blocks are rectangles and are ignored.

Objective follows the criteria used in optimisation-based block-structured
meshing: near-orthogonal cell angles, moderate aspect ratio, and smooth
expansion. Concretely

    J = w_max * max_skew + w_mean * mean_skew + w_ar * penalty(aspect)

with equiangle skew in [0, 1], 0 = perfect.

Input : layout.txt   (from dump_layout.glf)
Output: blocks.txt   (for build_blocks.glf)
        blocks_opt.png
"""

import os
import numpy as np
from scipy.optimize import minimize

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

D = 0.00775

NQ = 26                  # TFI resolution per direction during optimisation
NQ_FINAL = 40            # resolution for the final reported quality

W_MAX, W_MEAN, W_AR, W_BAL = 1.0, 0.5, 0.15, 0.30
AR_TARGET = 4.0          # aspect ratios beyond this start to cost
BAL_TARGET = 1.6         # opposite-edge length ratios beyond this start to cost

MARGIN = 0.4 * D         # keep cuts clear of the collar by this much

# Data files live in the meshing directory (the parent of python/), located
# from this script's own path so the run does not depend on the cwd.
BASEDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFILE = os.path.join(BASEDIR, "artifacts", "layout.txt")
OUTFILE = os.path.join(BASEDIR, "artifacts", "blocks.txt")
PNGFILE = os.path.join(BASEDIR, "blocks_opt.png")

# ----------------------------------------------------------------------
# Geometry loading
# ----------------------------------------------------------------------


def load_layout(path):
    groups, label, cur = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                if label and cur:
                    groups.setdefault(label, []).append(np.array(cur))
                    cur = []
                label = line[1:].strip()
            elif not line:
                if cur:
                    groups.setdefault(label, []).append(np.array(cur))
                    cur = []
            else:
                cur.append([float(v) for v in line.split()])
    if label and cur:
        groups.setdefault(label, []).append(np.array(cur))
    return groups


g = load_layout(INFILE)
dom = [p[:, :2] for p in g["domain"]]
collar = [p[:, :2] for p in g["collar"]]
radials = [p[:, :2] for p in g["radials"]]
ZPLANE = float(g["footprint"][0][0, 2])

alld = np.vstack(dom)
XMIN, XMAX = alld[:, 0].min(), alld[:, 0].max()
YMIN, YMAX = alld[:, 1].min(), alld[:, 1].max()

cpts = np.vstack(collar)
cc = cpts.mean(axis=0)

# collar corners and the outward radial direction at each
corners, rdir = [], []
for r in radials:
    a, b = (r[0], r[-1]) if np.linalg.norm(r[-1] - cc) > np.linalg.norm(r[0] - cc) \
        else (r[-1], r[0])
    corners.append(b)
    v = b - a
    rdir.append(v / np.linalg.norm(v))
corners = np.array(corners)
rdir = np.array(rdir)

# label them: upstream/downstream x upper/lower
xmid = corners[:, 0].mean()
IDX = {}
for i, c in enumerate(corners):
    IDX[("up" if c[0] < xmid else "dn", "hi" if c[1] >= 0 else "lo")] = i

C = {k: corners[i] for k, i in IDX.items()}
T = {k: rdir[i] for k, i in IDX.items()}

XIN_UP = 0.5 * (C[("up", "hi")][0] + C[("up", "lo")][0])
XIN_DN = 0.5 * (C[("dn", "hi")][0] + C[("dn", "lo")][0])
YIN_UP = 0.5 * (abs(C[("up", "hi")][1]) + abs(C[("up", "lo")][1]))
YIN_DN = 0.5 * (abs(C[("dn", "hi")][1]) + abs(C[("dn", "lo")][1]))


def collar_segment(p, q):
    """The collar polyline joining corners p and q, oriented p -> q."""
    best, bestd = None, 1e30
    for s in collar:
        d1 = np.linalg.norm(s[0] - p) + np.linalg.norm(s[-1] - q)
        d2 = np.linalg.norm(s[-1] - p) + np.linalg.norm(s[0] - q)
        if d1 < bestd:
            best, bestd = s, d1
        if d2 < bestd:
            best, bestd = s[::-1], d2
    return best


# ----------------------------------------------------------------------
# Curve helpers
# ----------------------------------------------------------------------


def hermite(p0, t0, p1, t1, k0, k1=None, n=60):
    """Cubic Hermite with independent end-tangent magnitudes.

    k1 defaults to k0 for the symmetric case.  Magnitudes are fractions of
    the chord length; much above ~0.5 at the arrival end the curve
    overshoots the endpoint and doubles back into a hook.
    """
    ch = np.linalg.norm(p1 - p0)
    L0 = ch * k0
    L1 = ch * (k0 if k1 is None else k1)
    u = np.linspace(0.0, 1.0, n)[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * p0
            + (u**3 - 2 * u**2 + u) * (t0 * L0)
            + (-2 * u**3 + 3 * u**2) * p1
            + (u**3 - u**2) * (t1 * L1))


def line(p0, p1, n=2):
    u = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - u) * np.asarray(p0) + u * np.asarray(p1)


def resample(c, n):
    """Uniform arc-length resample of a polyline to n points."""
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(c[:1], n, axis=0)
    sn = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(sn, s, c[:, 0]),
                            np.interp(sn, s, c[:, 1])])


def arclen(c):
    c = np.asarray(c)
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def edge_imbalance(edges):
    """Worst opposite-edge length ratio of a four-edge loop, >= 1.

    Edges arrive in loop order, so 0 faces 2 and 1 faces 3.  Skew alone does
    not see a block whose two opposite edges differ wildly in length: the TFI
    cells simply fan, staying near-orthogonal while collapsing at one end.
    That fan is what put a 5.5:1 mismatch into the upstream corner blocks, so
    the ratio has to be scored explicitly.
    """
    L = [max(arclen(e), 1e-12) for e in edges]
    return max(max(L[0], L[2]) / min(L[0], L[2]),
               max(L[1], L[3]) / min(L[1], L[3]))


# ----------------------------------------------------------------------
# Blocking from a parameter vector
# ----------------------------------------------------------------------


def unpack(p):
    return dict(x1=p[0], x2=p[1], xe_up=p[2], xe_dn=p[3],
                ye_up=p[4], ye_dn=p[5],
                kl0=p[6], kl1=p[7], kr0=p[8], kr1=p[9])


def curves(p):
    """All construction curves for a parameter set, in metres."""
    q = unpack(p)
    out = {}

    # laterals: collar corner -> (x_cut, +/- ye), leaving along the radial
    for side, xc, ye in (("up", q["x1"], q["ye_up"]),
                         ("dn", q["x2"], q["ye_dn"])):
        tx = np.array([-1.0, 0.0]) if side == "up" else np.array([1.0, 0.0])
        for lv, sgn in (("hi", 1.0), ("lo", -1.0)):
            c = C[(side, lv)]
            p1 = np.array([xc, sgn * ye])
            # no straight-line fallback: a chord drops BOTH tangency
            # conditions, and the arrival one is the one that pays
            out[("lat", side, lv)] = hermite(c, T[(side, lv)], p1, tx,
                                             q["kl0"], q["kl1"])

    # rays: collar corner -> (xe, +/- span), arriving vertical
    for side, xe in (("up", q["xe_up"]), ("dn", q["xe_dn"])):
        for lv, yb in (("hi", YMAX), ("lo", YMIN)):
            c = C[(side, lv)]
            p1 = np.array([xe, yb])
            t1 = np.array([0.0, 1.0 if lv == "hi" else -1.0])
            out[("ray", side, lv)] = hermite(c, T[(side, lv)], p1, t1,
                                             q["kr0"], q["kr1"])

    return out


def blocks(p):
    """The eight shape-sensitive blocks, each as four edges forming a loop.

    Edge order is around the loop; orientation is fixed up in tfi().
    """
    q = unpack(p)
    cv = curves(p)
    B = []

    # --- upstream petal: collar LE + two laterals + the x1 cut
    B.append([collar_segment(C[("up", "hi")], C[("up", "lo")]),
              cv[("lat", "up", "lo")],
              line([q["x1"], -q["ye_up"]], [q["x1"], q["ye_up"]], 40),
              cv[("lat", "up", "hi")][::-1]])

    # --- downstream petal
    B.append([collar_segment(C[("dn", "hi")], C[("dn", "lo")]),
              cv[("lat", "dn", "lo")],
              line([q["x2"], -q["ye_dn"]], [q["x2"], q["ye_dn"]], 40),
              cv[("lat", "dn", "hi")][::-1]])

    # --- top petal: collar upper flank + two rays + the top boundary
    B.append([collar_segment(C[("up", "hi")], C[("dn", "hi")]),
              cv[("ray", "dn", "hi")],
              line([q["xe_dn"], YMAX], [q["xe_up"], YMAX], 40),
              cv[("ray", "up", "hi")][::-1]])

    # --- bottom petal
    B.append([collar_segment(C[("up", "lo")], C[("dn", "lo")]),
              cv[("ray", "dn", "lo")],
              line([q["xe_dn"], YMIN], [q["xe_up"], YMIN], 40),
              cv[("ray", "up", "lo")][::-1]])

    # --- four corner blocks, between a lateral and a ray
    for side, xc, ye, xe in (("up", q["x1"], q["ye_up"], q["xe_up"]),
                             ("dn", q["x2"], q["ye_dn"], q["xe_dn"])):
        for lv, yb, sgn in (("hi", YMAX, 1.0), ("lo", YMIN, -1.0)):
            B.append([cv[("lat", side, lv)],
                      line([xc, sgn * ye], [xc, yb], 40),
                      line([xc, yb], [xe, yb], 40),
                      cv[("ray", side, lv)][::-1]])
    return B


# ----------------------------------------------------------------------
# Transfinite interpolation and quality
# ----------------------------------------------------------------------


def tfi(edges, n):
    """Bilinear TFI on a loop of four edges. Returns an (n, n, 2) grid."""
    e = [resample(np.asarray(x), n) for x in edges]

    # orient the loop so consecutive edges share endpoints
    for i in range(1, 4):
        if np.linalg.norm(e[i][0] - e[i - 1][-1]) > \
           np.linalg.norm(e[i][-1] - e[i - 1][-1]):
            e[i] = e[i][::-1]

    bottom, right, top, left = e[0], e[1], e[2][::-1], e[3][::-1]
    u = np.linspace(0, 1, n)[:, None, None]
    v = np.linspace(0, 1, n)[None, :, None]

    B = bottom[:, None, :]
    Tp = top[:, None, :]
    L = left[None, :, :]
    R = right[None, :, :]

    p00, p10 = bottom[0], bottom[-1]
    p01, p11 = top[0], top[-1]

    return ((1 - v) * B + v * Tp + (1 - u) * L + u * R
            - ((1 - u) * (1 - v) * p00 + u * (1 - v) * p10
               + (1 - u) * v * p01 + u * v * p11))


def skew_and_ar(grid):
    """Equiangle skew (0 best, 1 worst) and aspect ratio over all cells."""
    p00 = grid[:-1, :-1]
    p10 = grid[1:, :-1]
    p11 = grid[1:, 1:]
    p01 = grid[:-1, 1:]
    quad = [p00, p10, p11, p01]

    angs = []
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        na = np.linalg.norm(a, axis=-1)
        nb = np.linalg.norm(b, axis=-1)
        cos = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-30)
        angs.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    angs = np.stack(angs)

    amax, amin = angs.max(axis=0), angs.min(axis=0)
    skew = np.maximum((amax - 90.0) / 90.0, (90.0 - amin) / 90.0)

    d1 = np.linalg.norm(p10 - p00, axis=-1)
    d2 = np.linalg.norm(p01 - p00, axis=-1)
    ar = np.maximum(d1, d2) / np.maximum(np.minimum(d1, d2), 1e-30)

    # signed area: a sign change anywhere means the block has folded.
    # Return a graded measure, not a flag, so the optimiser has a gradient
    # to follow out of a folded configuration.
    cross = ((p10 - p00)[..., 0] * (p01 - p00)[..., 1]
             - (p10 - p00)[..., 1] * (p01 - p00)[..., 0])
    mean_abs = np.abs(cross).mean() + 1e-30
    sgn = np.sign(cross.mean())
    worst = (sgn * cross).min() / mean_abs      # >0 healthy, <0 folded
    return skew, ar, worst


def evaluate(p, n=NQ):
    smax, armax, worst = 0.0, 0.0, 1e30
    balmax, balpen = 1.0, 0.0
    allsk = []
    for edges in blocks(p):
        grid = tfi(edges, n)
        skew, ar, w = skew_and_ar(grid)
        smax = max(smax, float(skew.max()))
        allsk.append(skew.ravel())
        armax = max(armax, float(np.percentile(ar, 99)))
        worst = min(worst, w)
        r = edge_imbalance(edges)
        balmax = max(balmax, r)
        # summed excess, not the max: a hard max over blocks is
        # piecewise-constant in most directions and Powell stalls on it
        balpen += max(0.0, r - BAL_TARGET) / BAL_TARGET
    sk = np.concatenate(allsk)
    # power mean as a smooth surrogate for the max, which Powell follows
    # far better than the hard max
    soft = float((np.mean(sk ** 8)) ** 0.125)
    return smax, float(sk.mean()), armax, worst, soft, balpen, balmax


def objective(p):
    q = unpack(p)
    # hard constraints as penalties, so any optimiser can be used
    pen = 0.0
    pen += max(0.0, q["x1"] * D - (XIN_UP - MARGIN)) * 1e3
    pen += max(0.0, (XIN_DN + MARGIN) - q["x2"] * D) * 1e3
    pen += max(0.0, abs(q["ye_up"]) * D - YMAX * 0.95) * 1e3
    pen += max(0.0, abs(q["ye_dn"]) * D - YMAX * 0.95) * 1e3

    pp = np.array([q["x1"] * D, q["x2"] * D, q["xe_up"] * D, q["xe_dn"] * D,
                   q["ye_up"] * D, q["ye_dn"] * D,
                   q["kl0"], q["kl1"], q["kr0"], q["kr1"]])
    smax, smean, armax, worst, soft, balpen, _ = evaluate(pp)

    ar_pen = max(0.0, armax - AR_TARGET) / AR_TARGET
    fold_pen = 20.0 * max(0.0, 0.05 - worst)     # graded, bites before folding
    return (W_MAX * soft + W_MEAN * smean + W_AR * ar_pen
            + W_BAL * balpen + fold_pen + pen)


# ----------------------------------------------------------------------
# Optimise
# ----------------------------------------------------------------------

def main():
    # parameters carried in units of D so the optimiser sees O(1) numbers
    p0 = np.array([XMIN / D * 0.35, XMAX / D * 0.25,
                   XIN_UP / D, XIN_DN / D,
                   YIN_UP / D, YIN_DN / D,
                   0.20, 0.45, 0.20, 0.45])

    bounds = [(XMIN / D * 0.9, (XIN_UP - MARGIN) / D),
              ((XIN_DN + MARGIN) / D, XMAX / D * 0.9),
              (XMIN / D * 0.5, XMAX / D * 0.5),
              (XMIN / D * 0.5, XMAX / D * 0.5),
              (0.2, YMAX / D * 0.95),
              (0.2, YMAX / D * 0.95),
              (0.05, 0.30),        # departure magnitudes: small
              (0.12, 0.45),        # arrival magnitudes: the ceiling is the
              (0.05, 0.30),        # hook limit, not a quality limit
              (0.12, 0.45)]

    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])

    def report(pv, n, tag):
        pm_ = np.array([pv[0]*D, pv[1]*D, pv[2]*D, pv[3]*D, pv[4]*D,
                        pv[5]*D, pv[6], pv[7], pv[8], pv[9]])
        a, b, c, w, _, _, r = evaluate(pm_, n)
        print(f"{tag}: max skew {a:.4f}   mean {b:.4f}   ar99 {c:.2f}"
              f"   worst edge ratio {r:.2f}"
              f"   fold margin {w:.3f}{'   FOLDED' if w <= 0 else ''}")
        return a, b, c, w

    report(p0, NQ_FINAL, "start")

    # Powell is markedly basin-sensitive on this objective - seeds that
    # differ only in the tangency magnitudes have landed between 0.437 and
    # 0.479 max skew.  Sweep a few FIXED seeds and keep the best, so the
    # run stays deterministic and reproducible while not being at the mercy
    # of which basin the single default guess happens to sit in.
    SEEDS = [(0.20, 0.45, 0.20, 0.45),
             (0.10, 0.35, 0.10, 0.35),
             (0.15, 0.25, 0.15, 0.25),
             (0.05, 0.45, 0.05, 0.45)]
    best, p = None, None
    for seed in SEEDS:
        ps = np.clip(np.concatenate([p0[:6], seed]),
                     [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(objective, ps, method="Powell", bounds=bounds,
                       options={"maxiter": 4000, "xtol": 1e-4, "ftol": 1e-5})
        pmv = np.array([res.x[i] * (D if i < 6 else 1.0) for i in range(10)])
        smax_i, _, _, worst_i, _, _, _ = evaluate(pmv, NQ_FINAL)
        ok = worst_i > 0.0
        print(f"  seed {seed[0]:.2f}/{seed[1]:.2f}: max skew {smax_i:.4f}"
              f"{'' if ok else '   FOLDED, rejected'}")
        if ok and (best is None or smax_i < best):
            best, p = smax_i, res.x
    if p is None:
        raise SystemExit("every seed folded")

    pm = np.array([p[0]*D, p[1]*D, p[2]*D, p[3]*D, p[4]*D, p[5]*D,
                   p[6], p[7], p[8], p[9]])
    smax, smean, armax, worst = report(p, NQ_FINAL, "final")
    print(f"        x1 {p[0]:.2f}D   x2 {p[1]:.2f}D")
    print(f"        ray ends {p[2]:.2f}D, {p[3]:.2f}D")
    print(f"        lat ends {p[4]:.2f}D, {p[5]:.2f}D")
    print(f"        lateral k {p[6]:.3f} -> {p[7]:.3f}"
          f"   ray k {p[8]:.3f} -> {p[9]:.3f}")

    write_blocks(pm)
    plot(pm, smax, smean)


def write_blocks(pm):
    q = unpack(pm)
    cv = curves(pm)
    path = os.path.abspath(OUTFILE)
    with open(path, "w") as f:
        f.write("# x1 x2 xin_up xin_dn yin_up yin_dn (metres)\n")
        f.write(f"{q['x1']:.12e} {q['x2']:.12e} {XIN_UP:.12e} "
                f"{XIN_DN:.12e} {YIN_UP:.12e} {YIN_DN:.12e}\n\n")
        f.write("# plane z\n")
        f.write(f"{ZPLANE:.12e}\n\n")
        f.write("# laterals (one polyline each, blank-separated)\n")
        for key in (("lat", "up", "hi"), ("lat", "up", "lo"),
                    ("lat", "dn", "hi"), ("lat", "dn", "lo")):
            tail = np.array([[XMIN if key[1] == "up" else XMAX,
                              cv[key][-1, 1]]])
            for pt in np.vstack([cv[key], tail]):
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {ZPLANE:.12e}\n")
            f.write("\n")
        f.write("# rays (one polyline each, blank-separated)\n")
        for key in (("ray", "up", "hi"), ("ray", "up", "lo"),
                    ("ray", "dn", "hi"), ("ray", "dn", "lo")):
            for pt in cv[key]:
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {ZPLANE:.12e}\n")
            f.write("\n")
    print(f"wrote {path}")


def plot(pm, smax, smean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 5))
    for edges in blocks(pm):
        grid = tfi(edges, 24)
        for i in range(grid.shape[0]):
            ax.plot(grid[i, :, 0] * 1e3, grid[i, :, 1] * 1e3,
                    "-", color="0.75", lw=0.4)
        for j in range(grid.shape[1]):
            ax.plot(grid[:, j, 0] * 1e3, grid[:, j, 1] * 1e3,
                    "-", color="0.75", lw=0.4)
    for p in dom:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="0.3", lw=1.0)
    for p in g["footprint"]:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="tab:blue", lw=1.4)
    for p in collar:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="tab:red", lw=1.4)

    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title(f"optimised blocking   max skew {smax:.3f}   "
                 f"mean skew {smean:.3f}")
    fig.tight_layout()
    fig.savefig(PNGFILE, dpi=300)

    print(f"wrote {PNGFILE}")


if __name__ == "__main__":
    main()
