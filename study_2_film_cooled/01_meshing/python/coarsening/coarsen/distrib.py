"""1-D point distributions on [0, L] with N points.

Every function returns s (N,) with s[0] = 0 and s[-1] = L exactly. End
spacings are hit exactly (to root-finder tolerance), not only to the first
order that the closed-form Vinokur slopes give.
"""
import numpy as np
from scipy.optimize import brentq


def uniform(N, L):
    s = np.linspace(0.0, L, N)
    s[-1] = L
    return s


def _tanh1_unit(N, delta):
    x = np.linspace(0.0, 1.0, N)
    if delta < 1e-8:
        return x
    return 1.0 + np.tanh(delta * (x - 1.0)) / np.tanh(delta)


def tanh1(N, L, d0):
    """One-sided tanh, first spacing d0 at s = 0."""
    h = d0 / L
    if h >= 1.0 / (N - 1):
        raise ValueError(f"tanh1: d0={d0:g} not below the uniform spacing {L / (N - 1):g}")
    delta = brentq(lambda dl: _tanh1_unit(N, dl)[1] - h, 1e-8, 200.0, xtol=1e-14)
    s = _tanh1_unit(N, delta) * L
    s[0], s[-1] = 0.0, L
    return s


def _vinokur_unit(N, dl, A):
    x = np.linspace(0.0, 1.0, N)
    u = 0.5 * (1.0 + np.tanh(dl * (x - 0.5)) / np.tanh(0.5 * dl))
    return u / (A + (1.0 - A) * u)


def tanh2(N, L, d0, d1):
    """Two-sided Vinokur tanh, spacing d0 at s = 0 and d1 at s = L.

    Nested bracketed solves: for a given asymmetry A, the stretching delta
    that gives the first cell d0; then A so that the last cell is d1.
    """
    h0, h1 = d0 / L, d1 / L
    if np.sqrt(h0 * h1) >= 1.0 / (N - 1):
        raise ValueError("tanh2: sqrt(d0*d1) must be below the uniform spacing")

    def delta_for(A):
        def f(dl):
            with np.errstate(divide="ignore"):
                return np.log(_vinokur_unit(N, dl, A)[1] / h0)
        lo, hi = 1e-6, 700.0
        if f(lo) <= 0:                  # even uniform-in-u is fine enough
            return lo
        if f(hi) >= 0:
            return hi
        return brentq(f, lo, hi, xtol=1e-14)

    def last(lnA):
        A = np.exp(lnA)
        s = _vinokur_unit(N, delta_for(A), A)
        return np.log((s[-1] - s[-2]) / h1)

    a, b = -2.0, 2.0
    while last(a) > 0 and a > -40:
        a -= 2.0
    while last(b) < 0 and b < 40:
        b += 2.0
    if not (last(a) <= 0 <= last(b)):
        raise ValueError(f"tanh2: no solution for d0={d0:g}, d1={d1:g}, N={N}")
    lnA = brentq(last, a, b, xtol=1e-14)
    A = np.exp(lnA)
    s = _vinokur_unit(N, delta_for(A), A)
    if abs(s[1] / h0 - 1) > 1e-8 or abs((s[-1] - s[-2]) / h1 - 1) > 1e-8:
        raise ValueError(f"tanh2: end spacings not reached for d0={d0:g}, d1={d1:g}, N={N}")
    s = s * L
    s[0], s[-1] = 0.0, L
    return s


def geom(N, L, d0, ratio):
    """Geometric growth from d0 at s = 0 by `ratio` per cell, capped at a
    constant spacing chosen so the N - 1 cells fill L exactly."""
    n = N - 1
    g = d0 * ratio ** np.arange(n)
    if d0 * n > L:
        raise ValueError(f"geom: d0*(N-1) = {d0 * n:g} exceeds L = {L:g}")
    if g.sum() < L:
        raise ValueError(f"geom: ratio {ratio} too small to reach L with N={N} "
                         f"(max length {g.sum():g} < {L:g}); raise ratio or N")
    cap = brentq(lambda c: np.minimum(g, c).sum() - L, d0, g.max(), xtol=1e-16)
    ds = np.minimum(g, cap)
    ds *= L / ds.sum()
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s[-1] = L
    return s


def graded(N, L, d0, d1, g):
    """d0 at s = 0 and d1 at s = L, each end ramping geometrically (ratio g per
    cell, up or down) to a constant plateau spacing p, which is solved so the
    N - 1 cells fill L exactly. Adjacent cells never differ by more than g.
    Used where an end must match a neighbour block's spacing without changing
    the spacing in the rest of the line (meshing/patching)."""
    n = N - 1
    m = np.arange(n)

    def cells(p):
        a = np.clip(d0 * g ** np.where(d0 < p, m, -m), min(d0, p), max(d0, p))
        b = np.clip(d1 * g ** np.where(d1 < p, m, -m), min(d1, p), max(d1, p))[::-1]
        return np.where(np.abs(a - p) >= np.abs(b - p), a, b)

    lo, hi = min(d0, d1, L / n) * 1e-3, max(d0, d1, L / n) * 1e3
    if not cells(lo).sum() < L < cells(hi).sum():
        raise ValueError(f"graded: d0={d0:g}, d1={d1:g}, g={g} cannot fill L={L:g} with N={N}; "
                         "raise N or g")
    p = brentq(lambda p: cells(p).sum() - L, lo, hi, xtol=1e-16, rtol=1e-15)
    ds = cells(p)
    ds *= L / ds.sum()
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s[0], s[-1] = 0.0, L
    return s


def make(spec, N, L):
    """Distribution from a spec dict; `end: hi` mirrors one-sided kinds."""
    kind = spec["kind"]
    if kind == "uniform":
        return uniform(N, L)
    if kind == "tanh2":
        return tanh2(N, L, spec["d0"], spec["d1"])
    if kind == "graded":
        return graded(N, L, spec["d0"], spec["d1"], spec.get("g", 1.05))
    if kind == "tanh1":
        s = tanh1(N, L, spec["d0"])
    elif kind == "geom":
        s = geom(N, L, spec["d0"], spec["ratio"])
    else:
        raise ValueError(f"unknown distribution kind {kind!r}")
    if spec.get("end", "lo") == "hi":
        s = L - s[::-1]
        s[0], s[-1] = 0.0, L
    return s
