#!/usr/bin/env python3
"""CGNS mesh -> 4DNS case (grid files, input deck, tip topology, BC files, job script).

Everything is derived from the CGNS file: nothing about the stage9 layout is
hard-coded, so a rebuilt mesh (other point counts, another hole length, a
coarsened member of the family) goes through unchanged. Any mesh of the same
kind works: blocks extruded in k from the freestream top (k = 1) down to the
plate (tip blocks) or through the plate to the coolant reservoir (hole blocks),
joined by full-face 1-to-1 interfaces and periodic pairs on their i/j faces.
What 4DNS cannot take is refused with a message.

    python3 make_dns_case.py MESH.cgns CASE_DIR --ranks 380 [options]

Steps (each one checked; the script stops at the first failure):
  1. read zones, BCs, 1-to-1 interfaces; classify faces by family name
     (fs_top, plate*, hole_wall, reservoir/resivoir*, inlet, outlet, periodic*)
  2. pair the periodic faces geometrically (shift S in y)
  3. classify blocks: hole blocks (k max = reservoir), tip blocks (k max =
     plate); ktip = nk of the tip blocks
  4. choose a rotation of each block in its (i, j) plane (k unchanged, right
     handed) so that every interface pairs {ip, jm} with {im, jp} (4DNS maps
     the along-face index without reversal), inlets are im, exits ip, and a
     5-block O-H hole has the M2 layout setup_cool_blocks requires
  5. number the blocks (hole core 1, O-blocks 2-5, then the rest)
  6. index classes across interfaces; choose the rank split of each class and
     the k layers (ntip above the plate, the rest below) for the target ranks
  7. corners (block corners shared by 3+ blocks, periodic included)
  8. write grid_<n> (stream doubles, x y z per point, k j i order),
     input_cpu.txt (token count asserted on every line), tip_topology.txt,
     freestream.txt, inlet_bl.txt, probe.txt, slices.txt, case_info.json,
     submit script
  9. self-check: re-read every grid file and compare each interface in the
     order 4DNS pairs the points (periodic shift applied), every corner, the
     inlet/exit/top/plate positions and the cell orientation

case_info.json records the CGNS zone, rotation and size of every 4DNS block,
so the interpolation and post-processing tools can map between the two.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FACES = ('im', 'ip', 'jm', 'jp')
PATCH = {'im': 1, 'ip': 2, 'jm': 3, 'jp': 4}
P_TYPE = {'ip', 'jm'}           # along-face index = k x n; the other two are -k x n


def fail(msg):
    sys.exit('make_dns_case: ' + msg)


# ---------------------------------------------------------------- CGNS reading
def _lab(g):
    v = g.attrs.get('label')
    return v.decode().strip('\x00').strip() if isinstance(v, bytes) else str(v)


def _data(g):
    return g[' data'][()]


def _str(g):
    return bytes(_data(g)).decode().strip('\x00').strip()


def family_kind(name):
    n = name.lower()
    if 'fs_top' in n or n == 'top':
        return 'top'
    if 'plate' in n:
        return 'plate'
    if 'hole' in n and 'wall' in n:
        return 'hole_wall'
    if 'reservoir' in n or 'resivoir' in n:
        return 'reservoir'
    if 'periodic' in n:
        return 'periodic'
    if n == 'inlet':
        return 'inlet'
    if n == 'outlet':
        return 'outlet'
    fail(f'unknown boundary family "{name}"')


class Zone:
    def __init__(self, name, g):
        self.name = name
        self.g = g
        self.ni, self.nj, self.nk = (int(v) for v in _data(g)[0])
        self.segs = {f: [] for f in FACES + ('km', 'kp')}

    def xyz(self):
        """(nk, nj, ni, 3) coordinates in CGNS index order."""
        c = self.g['GridCoordinates']
        return np.stack([c[n][' data'][()] for n in ('CoordinateX', 'CoordinateY', 'CoordinateZ')], -1)


def face_of(pr, z):
    lo, hi = np.min(pr, 0), np.max(pr, 0)
    if lo[0] == hi[0] and lo[0] in (1, z.ni):
        return 'im' if lo[0] == 1 else 'ip'
    if lo[1] == hi[1] and lo[1] in (1, z.nj):
        return 'jm' if lo[1] == 1 else 'jp'
    if lo[2] == hi[2] and lo[2] in (1, z.nk):
        return 'km' if lo[2] == 1 else 'kp'
    fail(f'{z.name}: patch {pr.tolist()} is not on a block face')


def read_mesh(path):
    f = h5py.File(path, 'r')
    base = next(f[k] for k in f if isinstance(f[k], h5py.Group) and _lab(f[k]) == 'CGNSBase_t')
    zones = {}
    for zn in base:
        g = base[zn]
        if isinstance(g, h5py.Group) and _lab(g) == 'Zone_t':
            zones[zn] = Zone(zn, g)
    for z in zones.values():
        g = z.g
        if 'ZoneBC' in g:
            for bn in g['ZoneBC']:
                b = g['ZoneBC'][bn]
                if _lab(b) != 'BC_t':
                    continue
                pr = np.array(_data(b['PointRange'])).reshape(2, 3)
                fam = _str(b['FamilyName']) if 'FamilyName' in b else fail(f'{z.name}/{bn}: no family')
                fc = face_of(pr, z)
                z.segs[fc].append(dict(kind=family_kind(fam), k=(pr[:, 2].min(), pr[:, 2].max()), pr=pr))
        if 'ZoneGridConnectivity' in g:
            for cn in g['ZoneGridConnectivity']:
                c = g['ZoneGridConnectivity'][cn]
                if _lab(c) != 'GridConnectivity1to1_t':
                    continue
                pr = np.array(_data(c['PointRange'])).reshape(2, 3)
                prd = np.array(_data(c['PointRangeDonor'])).reshape(2, 3)
                tr = np.array(_data(c['Transform'])).ravel()
                donor = _str(c)
                if abs(tr[2]) != 3 or tr[2] < 0:
                    fail(f'{z.name}/{cn}: transform {tr.tolist()} does not keep k -> +k')
                fc = face_of(pr, z)
                fd = face_of(prd, zones[donor])
                if fc in ('km', 'kp') or fd in ('km', 'kp'):
                    fail(f'{z.name}/{cn}: k-face connectivity is not supported by 4DNS')
                z.segs[fc].append(dict(kind='1to1', donor=donor, dface=fd,
                                       k=(pr[:, 2].min(), pr[:, 2].max()), pr=pr))
    return f, zones


# ---------------------------------------------------------------- topology
def classify(zones, span):
    """Face roles, block types, ktip, interfaces (incl. periodic)."""
    hole, tip = [], []
    for z in zones.values():
        km = {s['kind'] for s in z.segs['km']}
        kp = {s['kind'] for s in z.segs['kp']}
        if km != {'top'}:
            fail(f'{z.name}: k = 1 face must be fs_top, found {km}')
        if kp == {'reservoir'}:
            hole.append(z.name)
        elif kp == {'plate'}:
            tip.append(z.name)
        else:
            fail(f'{z.name}: k = nk face must be plate or reservoir, found {kp}')
    if not hole or not tip:
        fail('need both hole blocks (reservoir at k max) and tip blocks (plate at k max)')
    ktips = {zones[n].nk for n in tip}
    nkh = {zones[n].nk for n in hole}
    if len(ktips) != 1 or len(nkh) != 1:
        fail(f'tip blocks must share nk ({ktips}) and hole blocks must share nk ({nkh})')
    ktip, nk_hole = ktips.pop(), nkh.pop()
    if nk_hole <= ktip:
        fail('hole blocks must be deeper than the tip blocks')

    role = {}          # (zone, face) -> dict(kind=..., ...)
    for z in zones.values():
        for fc in FACES:
            segs = z.segs[fc]
            kinds = {s['kind'] for s in segs}
            cover = sorted(s['k'] for s in segs)
            # the face must be covered from k = 1 to nk
            kk = 1
            for a, b in cover:
                if a > kk:
                    fail(f'{z.name} {fc}: k {kk}..{a} not covered')
                kk = max(kk, b)
            if kk != z.nk:
                fail(f'{z.name} {fc}: covered only to k = {kk}')
            if kinds == {'1to1'}:
                donors = {(s['donor'], s['dface']) for s in segs}
                if len(donors) != 1:
                    fail(f'{z.name} {fc}: face split between several donors {donors}')
                d, df = donors.pop()
                role[(z.name, fc)] = dict(kind='if', donor=d, dface=df, shift=0.0)
            elif kinds == {'1to1', 'hole_wall'}:
                if z.name not in hole:
                    fail(f'{z.name} {fc}: hole wall on a non-hole block')
                c = [s for s in segs if s['kind'] == '1to1']
                w = [s for s in segs if s['kind'] == 'hole_wall']
                if max(s['k'][1] for s in c) != ktip or min(s['k'][0] for s in w) != ktip:
                    fail(f'{z.name} {fc}: interface must end and wall start at ktip = {ktip}')
                donors = {(s['donor'], s['dface']) for s in c}
                if len(donors) != 1:
                    fail(f'{z.name} {fc}: face split between several donors')
                d, df = donors.pop()
                role[(z.name, fc)] = dict(kind='if', donor=d, dface=df, shift=0.0, wall_below=True)
            elif len(kinds) == 1 and kinds.pop() in ('inlet', 'outlet', 'periodic'):
                role[(z.name, fc)] = dict(kind=segs[0]['kind'])
            else:
                fail(f'{z.name} {fc}: unsupported face make-up {sorted({s["kind"] for s in segs})}')

    # periodic pairs, geometrically (along-face direction is checked later)
    per = [k for k, r in role.items() if r['kind'] == 'periodic']
    xyz_cache = {}

    def face_pts(zn, fc):
        if zn not in xyz_cache:
            xyz_cache[zn] = zones[zn].xyz()
        X = xyz_cache[zn]
        return {'im': X[:, :, 0], 'ip': X[:, :, -1], 'jm': X[:, 0, :], 'jp': X[:, -1, :]}[fc]

    used = set()
    for a in per:
        if a in used:
            continue
        pa = face_pts(*a)
        best = None
        for b in per:
            if b == a or b in used:
                continue
            pb = face_pts(*b)
            if pa.shape != pb.shape:
                continue
            for sh in (span, -span):
                for flip in (False, True):
                    q = pb[:, ::-1] if flip else pb
                    d = np.abs(pa - q - np.array([0.0, sh, 0.0])).max()
                    if best is None or d < best[0]:
                        best = (d, b, sh)
        if best is None or best[0] > 1e-8:
            fail(f'periodic face {a} has no partner (best mismatch {None if best is None else best[0]:.2e} m)')
        d, b, sh = best
        role[a] = dict(kind='if', donor=b[0], dface=b[1], shift=sh)      # a = b + sh e_y
        role[b] = dict(kind='if', donor=a[0], dface=a[1], shift=-sh)
        used |= {a, b}
    # symmetry of the interface table
    for (zn, fc), r in role.items():
        if r['kind'] == 'if':
            back = role.get((r['donor'], r['dface']))
            if back is None or back.get('donor') != zn or back.get('dface') != fc:
                fail(f'interface {zn} {fc} -> {r["donor"]} {r["dface"]} is not reciprocal')
    return dict(hole=sorted(hole), tip=sorted(tip), ktip=ktip, nk_hole=nk_hole, role=role)


# ---------------------------------------------------------------- orientation
def rot_dims(ni, nj, r):
    return (ni, nj) if r % 2 == 0 else (nj, ni)


def rot_ij(i, j, ni, nj, r):
    """old (i, j) -> new (i', j'), 1-based; right-handed rotations (k fixed)."""
    return [(i, j), (j, ni + 1 - i), (ni + 1 - i, nj + 1 - j), (nj + 1 - j, i)][r]


def rot_face(fc, ni, nj, r):
    i, j = {'im': (1, 2), 'ip': (ni, 2), 'jm': (2, 1), 'jp': (2, nj)}[fc]
    if ni < 3 or nj < 3:
        fail('blocks need at least 3 points in i and j')
    a, b = rot_ij(i, j, ni, nj, r)
    na, nb = rot_dims(ni, nj, r)
    if a == 1:
        return 'im'
    if a == na:
        return 'ip'
    if b == 1:
        return 'jm'
    return 'jp'


def rotate_xyz(X, r):
    """(nk, nj, ni, 3) in old order -> new order for rotation r."""
    if r == 0:
        return X
    if r == 1:
        return X.transpose(0, 2, 1, 3)[:, ::-1, :, :]
    if r == 2:
        return X[:, ::-1, ::-1, :]
    return X.transpose(0, 2, 1, 3)[:, :, ::-1, :]


def find_core(topo):
    """The hole block whose four sides all meet hole blocks (5-block O-H), else None."""
    if len(topo['hole']) != 5:
        return None
    hs = set(topo['hole'])
    cores = [h for h in topo['hole'] if all(topo['role'][(h, f)].get('donor') in hs for f in FACES)]
    if len(cores) != 1:
        fail(f'5 hole blocks but {len(cores)} core candidates')
    return cores[0]


def choose_rotations(zones, topo):
    role = topo['role']
    names = sorted(zones)
    core = find_core(topo)
    # constraint list
    pairs = [(a, fa, r['donor'], r['dface']) for (a, fa), r in role.items() if r['kind'] == 'if' and a < r['donor']
             or (r['kind'] == 'if' and a == r['donor'] and fa < r['dface'])]
    fixed = [(zn, fc, 'im') for (zn, fc), r in role.items() if r['kind'] == 'inlet']
    fixed += [(zn, fc, 'ip') for (zn, fc), r in role.items() if r['kind'] == 'outlet']
    m2 = []
    if core:
        for fc in FACES:
            ob = role[(core, fc)]['donor']
            obf = role[(core, fc)]['dface']          # O-block face on the core
            wall = [f for f in FACES if role[(ob, f)].get('wall_below')]
            if len(wall) != 1:
                fail(f'O-block {ob} needs exactly one hole-wall face, found {wall}')
            m2.append((fc, ob, obf, wall[0]))

    def nf(zn, fc, r):
        z = zones[zn]
        return rot_face(fc, z.ni, z.nj, r)

    def ok(assign):
        for a, fa, b, fb in pairs:
            if a in assign and b in assign:
                if (nf(a, fa, assign[a]) in P_TYPE) == (nf(b, fb, assign[b]) in P_TYPE):
                    return False
        for zn, fc, want in fixed:
            if zn in assign and nf(zn, fc, assign[zn]) != want:
                return False
        if core and core in assign:
            for cf, ob, obf, wf in m2:
                if ob in assign:
                    cnew = nf(core, cf, assign[core])
                    want = ('jp', 'jm') if cnew in ('jm', 'ip') else ('ip', 'im')
                    if (nf(ob, obf, assign[ob]), nf(ob, wf, assign[ob])) != want:
                        return False
        return True

    # order: breadth first from the core (or first hole block), so constraints bite early
    adj = {n: set() for n in names}
    for a, _, b, _ in pairs:
        adj[a].add(b)
        adj[b].add(a)
    start = core or topo['hole'][0]
    order, seen = [], set()
    for s in [start] + names:
        if s in seen:
            continue
        queue = [s]
        seen.add(s)
        while queue:
            n = queue.pop(0)
            order.append(n)
            for m in sorted(adj[n]):
                if m not in seen:
                    seen.add(m)
                    queue.append(m)
    sol = {}

    def bt(i):
        if i == len(order):
            return True
        for r in range(4):
            sol[order[i]] = r
            if ok(sol) and bt(i + 1):
                return True
            del sol[order[i]]
        return False

    if not bt(0):
        fail('no block rotation satisfies the 4DNS interface rule with these inlet/exit faces'
             + (' and the M2 hole layout' if core else ''))
    return sol, core


# ---------------------------------------------------------------- decomposition
def split_4dns(n, npr):
    """Points per rank of the 4DNS split: chunk = n // npr cells, last rank takes the rest."""
    g = n // npr
    if g < 1:
        return None
    pts = [g + 1] * (npr - 1) + [n - (npr - 1) * g]
    return pts if min(pts) >= 2 else None


def ksplit(nk_hole, ktip, ntip, nkh):
    """Layer point counts of the piecewise k split (S8 in solver/log.md)."""
    out = []
    for kp in range(1, nkh + 1):
        if kp <= ntip:
            ks, ke = 1 + ((kp - 1) * (ktip - 1)) // ntip, 1 + (kp * (ktip - 1)) // ntip
        else:
            nl = nkh - ntip
            ks = ktip + ((kp - ntip - 1) * (nk_hole - ktip)) // nl
            ke = ktip + ((kp - ntip) * (nk_hole - ktip)) // nl
        out.append(ke - ks + 1)
    return out


def classes(blocks, role4):
    """Union-find over (block, axis) through the interfaces (axis along the face)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    along = {'im': 'j', 'ip': 'j', 'jm': 'i', 'jp': 'i'}
    for b in blocks:
        find((b, 'i'))
        find((b, 'j'))
    for (b, fc), r in role4.items():
        if r['kind'] == 'if':
            parent[find((b, along[fc]))] = find((r['donor'], along[r['dface']]))
    cl = {}
    for x in parent:
        cl.setdefault(find(x), []).append(x)
    out = []
    for members in cl.values():
        ns = {blocks[b]['ni' if ax == 'i' else 'nj'] for b, ax in members}
        if len(ns) != 1:
            fail(f'index class {members} has different point counts {ns}')
        out.append(dict(members=sorted(members), n=ns.pop()))
    return out


def decompose(blocks, cls, ktip, nk_hole, ranks_lo, ranks_hi, min_pts, buf_pts, seed=1):
    """Choose nproc per class and the k layers; maximise load balance in the rank window."""
    import random
    rng = random.Random(seed)
    cidx = {}
    for c, cl in enumerate(cls):
        for m in cl['members']:
            cidx[m] = c
    # i classes of blocks with an inlet or exit need room for the buffer on the end ranks
    need_buf = {cidx[(b, 'i')] for b, d in blocks.items() if d['inlet'] or d['exit']}

    def evaluate(npc, ntip, nkh):
        kh = ksplit(nk_hole, ktip, ntip, nkh)
        if min(kh) < min_pts:
            return None
        kt = kh[:ntip]
        loads, nr = [], 0
        sp = []
        for c, cl in enumerate(cls):
            s = split_4dns(cl['n'], npc[c])
            # a class shorter than min_pts is fine on one rank
            if s is None or min(s) < min(min_pts, cl['n']) or \
                    (c in need_buf and (s[0] < min(buf_pts, cl['n']) or s[-1] < min(buf_pts, cl['n']))):
                return None
            sp.append(s)
        for b, d in blocks.items():
            si, sj = sp[cidx[(b, 'i')]], sp[cidx[(b, 'j')]]
            kk = kh if d['hole'] else kt
            for a in si:
                for c2 in sj:
                    for e in kk:
                        loads.append(a * c2 * e)
            nr += len(si) * len(sj) * len(kk)
        return nr, max(loads), sum(loads)

    total = sum(d['ni'] * d['nj'] * d['nk'] for d in blocks.values())
    best = None
    for ntip in range(1, 41):
        ck = (ktip - 1) / ntip
        if ck < min_pts - 1:
            break
        base_nkh = ntip + max(1, round((nk_hole - ktip) / ck))
        for nkh in range(max(ntip + 1, base_nkh - 1), base_nkh + 2):
            for L in np.linspace(max(ck * 0.5, min_pts), ck * 2.5, 12):
                npc = [max(1, round((cl['n'] - 1) / L)) for cl in cls]
                r = evaluate(npc, ntip, nkh)
                if r is None:
                    continue

                def score(rr):
                    nr, mx, _ = rr
                    pen = 0 if ranks_lo <= nr <= ranks_hi else 1e3 * min(abs(nr - ranks_lo), abs(nr - ranks_hi))
                    return nr * mx / total + pen
                s = score(r)
                for _ in range(400):               # local search
                    q = list(npc)
                    c = rng.randrange(len(cls))
                    q[c] = max(1, q[c] + rng.choice((-1, 1)))
                    rq = evaluate(q, ntip, nkh)
                    if rq is not None and score(rq) <= s:
                        npc, r, s = q, rq, score(rq)
                if best is None or s < best[0]:
                    best = (s, list(npc), ntip, nkh, r)
    if best is None:
        fail('no decomposition found (min points per rank too large?)')
    s, npc, ntip, nkh, (nr, mx, sm) = best
    if not ranks_lo <= nr <= ranks_hi:
        fail(f'best decomposition has {nr} ranks, outside {ranks_lo}..{ranks_hi}')
    return dict(npc=npc, ntip=ntip, nkh=nkh, ranks=nr, max_load=mx, mean_load=sm / nr,
                efficiency=sm / nr / mx, cidx=cidx)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh')
    ap.add_argument('out')
    ap.add_argument('--ranks', type=int, required=True, help='target number of MPI ranks')
    ap.add_argument('--ranks-tol', type=float, default=0.1, help='accept ranks in [ranks*(1-tol), ranks]')
    ap.add_argument('--min-pts', type=int, default=12, help='minimum points per rank in each direction')
    ap.add_argument('--span', type=float, default=0.0465, help='periodic pitch S in y (m)')
    ap.add_argument('--D', type=float, default=0.00775)
    ap.add_argument('--x-hole', type=float, default=0.0, help='x of the hole (Re_theta target position)')
    # flow and solver settings
    ap.add_argument('--toin', type=float, default=300.0)
    ap.add_argument('--poin', type=float, default=80000.0)
    ap.add_argument('--vref', type=float, default=86.2812)
    ap.add_argument('--mu-ref', type=float, default=2.5e-4)
    ap.add_argument('--mu-s', type=float, default=110.4)
    ap.add_argument('--prandtl', type=float, default=0.72)
    ap.add_argument('--p0-cool', type=float, default=80806.2, help='coolant stagnation pressure (Pa abs); STAR BR 1 value')
    ap.add_argument('--t0-cool', type=float, default=199.02)
    ap.add_argument('--aturb-cool', type=float, default=0.0)
    ap.add_argument('--nturb-cool', type=int, default=20)
    ap.add_argument('--nsmooth-cool', type=int, default=1)
    ap.add_argument('--aturb', type=float, default=0.0, help='inflow turbulence amplitude (0: off)')
    ap.add_argument('--lturb', type=float, default=0.004, help='inflow box plane spacing (m)')
    ap.add_argument('--ilength', type=int, default=2, help='planes in inflow_turb.dat')
    ap.add_argument('--axial-chord', type=float, default=0.1, help='Lref; exit relaxation length 0.1*Lref')
    ap.add_argument('--lwave-in', type=float, default=1.0e-5, help='inlet relaxation length (m), stiff inlet')
    ap.add_argument('--re-theta-hole', type=float, default=180.0)
    ap.add_argument('--cfl', type=float, default=1.0)
    ap.add_argument('--sf', type=float, default=0.05)
    ap.add_argument('--ifsplit', type=int, default=1)
    ap.add_argument('--ifsat', type=int, default=0)
    ap.add_argument('--nsteps', type=int, default=1000)
    ap.add_argument('--nwrite', type=int, default=10000)
    ap.add_argument('--ivisc', type=int, default=0)
    ap.add_argument('--irestart', type=int, default=0)
    ap.add_argument('--istats', type=int, default=0)
    ap.add_argument('--nstat', type=int, default=10)
    ap.add_argument('--slice-interval', type=int, default=0, help='plate-surface slices every N steps (0: none)')
    ap.add_argument('--machine', choices=('local', 'csd3', 'mn5', 'archer2'), default='local')
    ap.add_argument('--account', default='CHANGE_ME')
    ap.add_argument('--hours', type=float, default=12.0)
    ap.add_argument('--binary', default='./4dns', help='solver executable used by the job script')
    ap.add_argument('--no-grid', action='store_true', help='write the deck only, not the grid files')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    f, zones = read_mesh(a.mesh)
    topo = classify(zones, a.span)
    rot, core = choose_rotations(zones, topo)
    role = topo['role']
    ktip, nk_hole = topo['ktip'], topo['nk_hole']

    # ---- numbering: core first (block 1 must be a hole block), other hole blocks, then tip blocks
    hole_order = ([core] + sorted(h for h in topo['hole'] if h != core)) if core else topo['hole']
    order = hole_order + topo['tip']
    num = {zn: n + 1 for n, zn in enumerate(order)}

    # ---- per-block data in 4DNS orientation
    blocks = {}
    for zn in order:
        z = zones[zn]
        r = rot[zn]
        ni, nj = rot_dims(z.ni, z.nj, r)
        d = dict(zone=zn, rot=r, ni=ni, nj=nj, nk=z.nk, hole=zn in topo['hole'], inlet=False, exit=False,
                 faces={})
        for fc in FACES:
            rr = role[(zn, fc)]
            nfc = rot_face(fc, z.ni, z.nj, r)
            e = dict(kind=rr['kind'])
            if rr['kind'] == 'if':
                dz = zones[rr['donor']]
                e.update(block=rr['donor'], patch=rot_face(rr['dface'], dz.ni, dz.nj, rot[rr['donor']]),
                         shift=rr['shift'], wall_below=rr.get('wall_below', False))
            d['faces'][nfc] = e
            d['inlet'] |= rr['kind'] == 'inlet'
            d['exit'] |= rr['kind'] == 'outlet'
        blocks[zn] = d
    role4 = {(zn, fc): e for zn, d in blocks.items() for fc, e in d['faces'].items()}

    # ---- decomposition
    cls = classes(blocks, {k: (dict(kind='if', donor=e['block'], dface=e['patch']) if e['kind'] == 'if' else e)
                           for k, e in role4.items()})
    dec = decompose(blocks, cls, ktip, nk_hole, int(a.ranks * (1 - a.ranks_tol)), a.ranks, a.min_pts, 28)
    for zn, d in blocks.items():
        d['niproc'] = dec['npc'][dec['cidx'][(zn, 'i')]]
        d['njproc'] = dec['npc'][dec['cidx'][(zn, 'j')]]
        d['nkproc'] = dec['nkh'] if d['hole'] else dec['ntip']

    # ---- corners: block corners shared by 3+ blocks (periodic in y)
    xyz = {}

    def X4(zn):
        if zn not in xyz:
            xyz[zn] = np.ascontiguousarray(rotate_xyz(zones[zn].xyz(), rot[zn]))
        return xyz[zn]

    ymin = min(float(X4(zn)[..., 1].min()) for zn in order)
    pts = []
    for zn in order:
        d = blocks[zn]
        X = X4(zn)
        for ic, jc in itertools.product((1, d['ni']), (1, d['nj'])):
            p = X[0, jc - 1, ic - 1].copy()
            p[1] = (p[1] - ymin) % a.span
            if a.span - p[1] < 1e-9:
                p[1] = 0.0
            pts.append((zn, ic, jc, p))
    groups = []
    for item in pts:
        for g in groups:
            if np.abs(g[0][3] - item[3]).max() < 1e-9:
                g.append(item)
                break
        else:
            groups.append([item])
    corners = [g for g in groups if len(g) >= 3]
    for g in corners:
        if len(g) > 6:
            fail(f'corner with {len(g)} blocks; 4DNS allows 6')

    # ---- inlet group: chain the inlet blocks along the span (jp of one meets jm of the next)
    inl = [zn for zn in order if blocks[zn]['inlet']]
    nxt = {}
    for zn in inl:
        if blocks[zn]['faces']['im']['kind'] != 'inlet':
            fail(f'{zn}: inlet not on im after rotation')
        e = blocks[zn]['faces']['jp']
        if e['kind'] == 'if' and e['block'] in inl:
            if e['patch'] != 'jm':
                fail(f'inlet blocks {zn} -> {e["block"]}: span faces do not chain jp -> jm')
            nxt[zn] = e['block']
    chain = [inl[0]]
    while nxt.get(chain[-1]) not in (None, chain[0]):
        chain.append(nxt[chain[-1]])
    if len(chain) != len(inl):
        fail(f'inlet blocks do not form one chain along the span: {chain} of {inl}')
    njin = sum(blocks[zn]['nj'] for zn in chain) - (len(chain) - 1)

    # ---- tip lists (hole walls below ktip)
    tip_lists = {fc: [num[zn] for zn in order if blocks[zn]['hole'] and blocks[zn]['faces'][fc].get('wall_below')]
                 for fc in FACES}
    if tip_lists['ip'] or tip_lists['jp']:
        fail(f'hole walls on ip/jp faces {tip_lists}; the rotation should have put them on im/jm')

    # ---- inlet buffer length -> inlet profile Re_theta (virtual origin at the buffer end)
    buf_len, x_in = 0.0, None
    for zn in inl:
        X = X4(zn)
        nb = min(20, split_4dns(blocks[zn]['ni'], blocks[zn]['niproc'])[0] - 8)
        buf_len = max(buf_len, float(X[-1, :, nb - 1, 0].max() - X[-1, :, 0, 0].min()))
        x_in = float(X[..., 0].min()) if x_in is None else min(x_in, float(X[..., 0].min()))
    x_hole = a.x_hole
    cp, gam = 1005.0, 1.4
    rg = cp * (gam - 1) / gam
    tin = a.toin - a.vref ** 2 / (2 * cp)
    pexit = a.poin * (tin / a.toin) ** (gam / (gam - 1))

    # ================================================================ write
    if not a.no_grid:
        for zn in order:
            X4(zn).astype('<f8').tofile(os.path.join(a.out, f'grid_{num[zn]}'))

    lines = []

    def L(s, ntok):
        n = len(s.replace(',', ' ').split())
        assert n == ntok, f'token count {n} != {ntok}: {s}'
        lines.append(s)

    L(f'{len(order)}', 1)
    tcode = {'inlet': 1, 'outlet': 2, 'if': 0}
    for zn in order:
        d = blocks[zn]
        L(f'{d["ni"]} {d["nj"]} {d["nk"]}', 3)
        L(f'{d["niproc"]} {d["njproc"]} {d["nkproc"]}', 3)
        types = [tcode[d['faces'][fc]['kind']] for fc in FACES]
        L(' '.join(str(t) for t in types) + f' 6 {69 if d["hole"] else 3}', 6)
        for fc in FACES:
            e = d['faces'][fc]
            if e['kind'] == 'if':
                L(f'{num[e["block"]]} {PATCH[e["patch"]]}', 2)
    L(f'{len(corners)}', 1)
    for g in corners:
        L(f'{len(g)} 0', 2)
        for zn, ic, jc, _ in g:
            L(f'{num[zn]} {ic} {jc}', 3)
    L(f'{a.nsteps} {a.nwrite} 1000000000 0 {a.ivisc}', 5)
    L(f'{a.cfl} {a.sf} {a.ifsplit} {a.ifsat} 0 0 1', 7)
    L(f'{a.toin} {a.poin} {pexit:.10f} {a.vref} 0.0 {a.axial_chord} {a.aturb} {a.lturb} {a.ilength} 0 0.0 {a.lwave_in}', 12)
    L(f'{gam} {cp} {a.mu_ref} {tin:.6f} {a.mu_s} {a.prandtl}', 6)
    L(f'{a.span} 1.0', 2)
    L(f'{a.irestart} {a.istats} {a.nstat}', 3)
    L('1', 1)
    L(f'{len(chain)}', 1)
    for zn in chain:
        L(f'{num[zn]} 0', 2)
    L('0 0 0 0.0 0.0', 5)
    L('1 0.0 -1.0', 3)
    L(f'{a.p0_cool} {a.t0_cool} {a.aturb_cool} {a.nturb_cool} {a.nsmooth_cool}', 5)
    open(os.path.join(a.out, 'input_cpu.txt'), 'w').write('\n'.join(lines) + '\n')

    tl = ['0.0', str(len(topo['tip']))] + [str(num[zn]) for zn in topo['tip']]
    for fc in FACES:
        tl += [str(len(tip_lists[fc]))] + [str(n) for n in tip_lists[fc]]
    open(os.path.join(a.out, 'tip_topology.txt'), 'w').write('\n'.join(tl) + '\n')

    xs = [float(X4(zn)[..., 0].min()) for zn in order] + [float(X4(zn)[..., 0].max()) for zn in order]
    open(os.path.join(a.out, 'freestream.txt'), 'w').write(
        f'2\n{min(xs) - 1.0} {a.vref} {pexit}\n{max(xs) + 1.0} {a.vref} {pexit}\n')
    open(os.path.join(a.out, 'probe.txt'), 'w').write('0 1\n')
    sl = []
    if a.slice_interval > 0:
        sl = [f'{num[zn]} k {ktip} {a.slice_interval} wall_{num[zn]:02d}' for zn in topo['tip']]
    open(os.path.join(a.out, 'slices.txt'), 'w').write(f'{len(sl)}\n' + ''.join(s + '\n' for s in sl))

    # inlet profile: Blasius with the virtual origin at the inlet-buffer end, Re_theta at the hole = target
    nu = a.mu_ref / (pexit / (rg * tin))
    rex_hole = (a.re_theta_hole / 0.664) ** 2
    rex_in = rex_hole - a.vref * (x_hole - x_in - buf_len) / nu
    if rex_in <= 0:
        fail('Re_theta target at the hole is too low for the inlet distance')
    re_th_in = 0.664 * np.sqrt(rex_in)
    zmax = max(float(X4(zn)[..., 2].max()) for zn in order)
    subprocess.run([sys.executable, os.path.join(HERE, 'make_inlet_bl.py'), os.path.join(a.out, 'inlet_bl.txt'),
                    '--re-theta', f'{re_th_in:.4f}', '--vref', str(a.vref), '--toin', str(a.toin),
                    '--poin', str(a.poin), '--mu-ref', str(a.mu_ref), '--t-ref', f'{tin:.6f}',
                    '--mu-s', str(a.mu_s), '--z-top', f'{zmax * 1.05}',
                    '--dx-hole', f'{x_hole - x_in - buf_len}'], check=True, stdout=subprocess.DEVNULL)

    # ---- job script
    cores = {'local': 32, 'csd3': 76, 'mn5': 112, 'archer2': 128}[a.machine]
    nodes = -(-dec['ranks'] // cores)
    wall_s = int(a.hours * 3600)
    margin = max(600, int(0.04 * wall_s))
    hh, mm = divmod(int(a.hours * 60), 60)
    if a.machine == 'local':
        job = (f'#!/bin/bash\n# local run, {dec["ranks"]} ranks (workstation: NVIDIA HPC SDK 24.1 OpenMPI)\n'
               'export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/24.1/comm_libs/openmpi4/bin:$PATH\n'
               'ulimit -s unlimited\n'
               f'mpirun -np {dec["ranks"]} --oversubscribe {a.binary} > out.txt 2>&1\n')
    else:
        hdr = {'csd3': f'#SBATCH -A {a.account}\n#SBATCH -p icelake\n',
               'mn5': f'#SBATCH --account={a.account}\n#SBATCH --qos=gp_ehpc\n',
               'archer2': f'#SBATCH --account={a.account}\n#SBATCH --partition=standard\n#SBATCH --qos=standard\n'
                          '#SBATCH --exclusive\n#SBATCH --no-requeue\n'}[a.machine]
        env = {'csd3': 'module purge\nmodule load rhel8/default-icl\n',
               'mn5': 'module purge\nmodule load compenv-gpp/gnu12.3.0-ompi\nexport UCX_TLS=self,sm,dc_mlx5\n'
                      'export OMPI_MCA_io=romio321\nexport OMPI_MCA_pml=ucx\n',
               'archer2': 'module load PrgEnv-gnu\nexport OMP_NUM_THREADS=1\nexport SRUN_CPUS_PER_TASK=1\n'
                          # /work: a new file gets 1 stripe; the 1-13 GB per-block stat3 files then wrote at
                          # ~6 MB/s (C193b smoke 1, 2026-10-19); over all OSTs: ~2 s per file
                          '# new files over all OSTs (1-stripe stat3 files wrote at ~6 MB/s); a file keeps its layout\n'
                          'lfs setstripe -c -1 . || echo "lfs setstripe failed: files stay on 1 stripe" >&2\n'
                          '# MPI-IO per-file statistics and timers on stderr\n'
                          'export MPICH_MPIIO_STATS=1\nexport MPICH_MPIIO_TIMERS=1\n'}[a.machine]
        job = ('#!/bin/bash\n#SBATCH -J 4dns\n' + hdr +
               f'#SBATCH --nodes={nodes}\n#SBATCH --ntasks={dec["ranks"]}\n#SBATCH --ntasks-per-node={cores}\n'
               f'#SBATCH --time={hh:02d}:{mm:02d}:00\n#SBATCH -o 4dns_%j.out\n#SBATCH -e 4dns_%j.err\n\n'
               + env + 'ulimit -s unlimited\n'
               f'# stop cleanly {margin} s before the limit (final restart + statistics)\n'
               f'export DNS_WALLTIME={wall_s - margin}\n'
               + ('srun --distribution=block:block --hint=nomultithread --unbuffered ' if a.machine == 'archer2'
                  else 'srun ') + f'{a.binary}\n')
    open(os.path.join(a.out, 'submit.sh'), 'w').write(job)
    os.chmod(os.path.join(a.out, 'submit.sh'), 0o755)

    # ---- case_info.json
    info = dict(mesh=os.path.abspath(a.mesh), ktip=ktip, nk_hole=nk_hole, span=a.span, ranks=dec['ranks'],
                nodes=nodes, machine=a.machine, efficiency=dec['efficiency'], ntip=dec['ntip'],
                nkproc_hole=dec['nkh'], njin=njin, inlet_chain=[num[z] for z in chain],
                inlet_buffer_m=buf_len, re_theta_inlet=re_th_in, pexit=pexit, core=num[core] if core else None,
                blocks=[dict(n=num[zn], zone=zn, rot=blocks[zn]['rot'], ni=blocks[zn]['ni'], nj=blocks[zn]['nj'],
                             nk=blocks[zn]['nk'], nproc=[blocks[zn]['niproc'], blocks[zn]['njproc'],
                                                         blocks[zn]['nkproc']],
                             hole=blocks[zn]['hole'],
                             faces={fc: ({'block': num[e['block']], 'patch': e['patch'], 'shift': e['shift'],
                                          'wall_below': e['wall_below']} if e['kind'] == 'if' else e['kind'])
                                    for fc, e in blocks[zn]['faces'].items()})
                        for zn in order],
                corners=[[[num[zn], ic, jc] for zn, ic, jc, _ in g] for g in corners],
                tip_lists=tip_lists)
    json.dump(info, open(os.path.join(a.out, 'case_info.json'), 'w'), indent=1)

    # ================================================================ self-check
    nerr = 0

    def G(zn):
        if a.no_grid:
            return X4(zn)
        d = blocks[zn]
        return np.memmap(os.path.join(a.out, f'grid_{num[zn]}'), dtype='<f8', mode='r',
                         shape=(d['nk'], d['nj'], d['ni'], 3))

    def face(Xb, fc, kmax):
        s = {'im': Xb[:kmax, :, 0], 'ip': Xb[:kmax, :, -1], 'jm': Xb[:kmax, 0, :], 'jp': Xb[:kmax, -1, :]}[fc]
        return np.asarray(s)

    worst = 0.0
    for (zn, fc), e in role4.items():
        if e['kind'] != 'if':
            continue
        kmax = ktip if (e['wall_below'] or role4[(e['block'], e['patch'])].get('wall_below')) else blocks[zn]['nk']
        A = face(G(zn), fc, kmax)
        B = face(G(e['block']), e['patch'], kmax)
        if A.shape != B.shape:
            print(f'CHECK FAIL interface {zn} {fc} -> {e["block"]} {e["patch"]}: shapes {A.shape} {B.shape}')
            nerr += 1
            continue
        dev = np.abs(A - B - np.array([0.0, e['shift'], 0.0])).max()
        worst = max(worst, dev)
        if dev > 1e-9:
            print(f'CHECK FAIL interface {zn} {fc} -> {e["block"]} {e["patch"]}: mismatch {dev:.2e} m')
            nerr += 1
        # same rank split along the face and in k
        ax = 'j' if fc in ('im', 'ip') else 'i'
        bx = 'j' if e['patch'] in ('im', 'ip') else 'i'
        if blocks[zn]['n' + ax + 'proc'] != blocks[e['block']]['n' + bx + 'proc']:
            print(f'CHECK FAIL interface {zn} {fc}: rank split differs along the face')
            nerr += 1
    print(f'interfaces: {sum(1 for e in role4.values() if e["kind"] == "if")} faces, worst mismatch {worst:.2e} m')
    for g in corners:
        p = [np.asarray(G(zn)[:min(blocks[z]['nk'] for z, *_ in g), jc - 1, ic - 1]) for zn, ic, jc, _ in g]
        for q in p[1:]:
            dy = (q[:, 1] - p[0][:, 1]) / a.span
            if np.abs(q - p[0] - np.stack([0 * dy, np.round(dy) * a.span, 0 * dy], -1)).max() > 1e-9:
                print(f'CHECK FAIL corner {[(z, i, j) for z, i, j, _ in g]}')
                nerr += 1
                break
    for zn in order:
        Xb = G(zn)
        d = blocks[zn]
        c = np.asarray(Xb[:2, :2, :2])
        jac = np.linalg.det(np.stack([c[0, 0, 1] - c[0, 0, 0], c[0, 1, 0] - c[0, 0, 0], c[1, 0, 0] - c[0, 0, 0]]))
        if jac <= 0:
            print(f'CHECK FAIL {zn}: left-handed after rotation')
            nerr += 1
        if abs(float(np.asarray(Xb[0, :, :, 2]).min()) - zmax) > 1e-6 * zmax:
            print(f'CHECK FAIL {zn}: k = 1 is not the top')
            nerr += 1
        if not d['hole'] and np.abs(np.asarray(Xb[-1, :, :, 2])).max() > 1e-9:
            print(f'CHECK FAIL {zn}: k = nk is not the plate (z = 0)')
            nerr += 1
        # inlet/exit against the above-plate blocks (the inclined hole feed reaches further upstream)
        xlo = min(float(np.asarray(G(t)[..., 0]).min()) for t in topo['tip'])
        xhi = max(float(np.asarray(G(t)[..., 0]).max()) for t in topo['tip'])
        xtol = 1e-9 * (xhi - xlo) + 1e-12
        if d['inlet'] and abs(float(np.asarray(Xb[:, :, 0, 0]).max()) - xlo) > xtol:
            print(f'CHECK FAIL {zn}: inlet face not at x min')
            nerr += 1
        if d['exit'] and abs(float(np.asarray(Xb[:, :, -1, 0]).min()) - xhi) > xtol:
            print(f'CHECK FAIL {zn}: exit face not at x max')
            nerr += 1
    if core:      # what setup_cool_blocks checks
        cb = blocks[core]
        want = {'jm': 'jp', 'ip': 'jp', 'jp': 'ip', 'im': 'ip'}
        for fc in FACES:
            if cb['faces'][fc]['patch'] != want[fc]:
                print(f'CHECK FAIL M2: core {fc} meets O-block {cb["faces"][fc]["patch"]}')
                nerr += 1

    print(f'{a.mesh}: {len(order)} blocks ({len(topo["hole"])} hole, {len(topo["tip"])} tip), '
          f'ktip {ktip}, hole nk {nk_hole}, {sum(d["ni"] * d["nj"] * d["nk"] for d in blocks.values()):,} points')
    print(f'ranks {dec["ranks"]} ({nodes} x {cores}-core nodes), k layers {dec["ntip"]} above / '
          f'{dec["nkh"] - dec["ntip"]} below the plate, load balance {dec["efficiency"]:.3f}, '
          f'max {dec["max_load"]:,} points per rank')
    print(f'corners {len(corners)}, inlet chain {[num[z] for z in chain]} (njin {njin}), '
          f'tip wall lists im {tip_lists["im"]} jm {tip_lists["jm"]}')
    print(f'inlet buffer {buf_len * 1e3:.2f} mm -> inlet Re_theta {re_th_in:.1f} for {a.re_theta_hole} at the hole')
    if nerr:
        fail(f'{nerr} self-check failures')
    print('self-check: all passed')


if __name__ == '__main__':
    main()
