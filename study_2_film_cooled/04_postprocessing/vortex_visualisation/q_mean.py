#!/usr/bin/env python3
"""Time-averaged vortex fields of a case from a stat3 batch (default b006 = 6.00 FT): Q, cross-plane Q,
streamwise vorticity, lambda2 and cross-plane lambda2.

    python3 q_mean.py c50b [--batch 6] [--nw 4]    # 1. fields -> DIR/mean_c50b_b006.vtm (+ .vts per block, walls.npz)
    pvpython q_mean.py c50b [--batch 6]             # 2. interactive: first WHAT to show (isosurface or cross-planes,
                                                    #    field), then the level / planes, colour,
                                                    #    range, walls; a ParaView window (r reset, w walls, arrows pan);
                                                    #    re-preview. Saves q_mean_config_c50b.json and
                                                    #    results/mean_c50b_b006_view.png
    pvpython --force-offscreen-rendering q_mean.py c50b --sweep Q0 Q1 DQ
                                                    # 3. the saved isosurface view at levels Q0, Q0 + DQ, ..., Q1
                                                    #    -> results/mean_c50b_b006_sweep_<field>/<level>.png

Run with python3, it computes; with pvpython, it opens the window (or renders with --sweep).

Fields per point (arrays in the .vtm):
  Q      = -1/2 dU_a/dx_b dU_b/dx_a                      [1/s^2]  rotation minus strain, all 9 gradients
  Q2d    = -1/2 (V_y^2 + W_z^2 + 2 V_z W_y)              [1/s^2]  the same from the cross-plane velocity (V, W)
                                                                   only: the streamwise shear (dU/dy, dU/dz) drops out
  omx    = W_y - V_z                                     [1/s]    streamwise vorticity (CVP: a +/- pair)
  l2     middle eigenvalue of S^2 + W^2 (Jeong & Hussain) [1/s^2]  vortex where < 0; S, W the symmetric and
                                                                   antisymmetric parts of the gradient
  l2d    larger eigenvalue of the same 2x2 tensor from d(V, W)/d(y, z) [1/s^2]  vortex where < 0 (both
                                                                   eigenvalues negative); the u-shear drops out
  lci    swirling strength: imaginary part of the complex eigenvalue pair of grad U [1/s]  (0 in pure shear)
  R      Rortex / Liutex magnitude (Wang et al. 2019): w.r - sqrt((w.r)^2 - 4 lci^2) [1/s], r the real eigenvector
                                                                   of grad U; the rigid-rotation part of the vorticity
  Rx     R r_x, its streamwise component [1/s] (signed: the two CVP legs have opposite signs)
  Isosurfaces: Q, Q2d, lci, R at +level; l2, l2d at -level; omx, Rx at +-level.
  u      = U / U_inf,  theta = (T0_fs - T0)/(T0_fs - T0_cool), T0 = T~ + |U~|^2/(2 cp)
  U      Favre mean velocity [m/s]
U~ = <rho u>/<rho>, T~ = <rho T>/<rho>. Derivatives: the solver's operator per block (dns/python/fd_ops_f.py).
Walls: the block faces where the mean velocity is exactly 0 (no slip), as q_fields.wall_faces.
DIR = /mnt/Tank/DNS/analysis/q_video_c50b. The .vtm also opens directly in the ParaView GUI.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'dns', 'python'))

CASES = {'c50b': ('/mnt/Tank/DNS/film_cooling/C50b_BR15', 'C50b (50M LES), BR 1.5'),
         # N3/N4 (asme-2027 spec 2026-11-26): output on Elements; inflow blocks 13-15 (x/D < -4.6) skipped
         'c193b': ('/mnt/Elements/DNS/film_cooling/C193b_BR15', '193M 3DNS, BR 1.5'),
         # 20M LES counterparts of the RANS mean-flow files (asme-2027-ea 2026-11-28); vts to the local disk
         'c20bw': ('/mnt/Tank/DNS/film_cooling/C20bW_BR15', '20M LES, BR 1.5')}
DIRS = {'c50b': '/mnt/Tank/DNS/analysis/q_video_c50b', 'c193b': '/var/tmp/q_mean_c193b', 'c20bw': '/var/tmp/q_mean_c20bw'}
# c193b: the vts go to the local disk; vtk's appended zlib writes ran at ~80 kB/s on Elements (ntfs-3g), 26 Nov
SKIP = {'c193b': (13, 14, 15), 'c20bw': (13, 14, 15)}
DIR = DIRS['c50b']
U_INF, D, CP = 86.28, 0.00775, 1005.0
T0_FS, T0_COOL = 300.0, 199.02
COLS = ['rho', 'rhou', 'rhov', 'rhow', 'rhoT']
FIELDS = ['Q', 'Q2d', 'omx', 'l2', 'l2d', 'lci', 'R', 'Rx']
UNITS = {'Q': '1/s²', 'Q2d': '1/s²', 'omx': '1/s', 'l2': '1/s²', 'l2d': '1/s²', 'lci': '1/s', 'R': '1/s', 'Rx': '1/s'}
LABEL = {'Q': 'Q', 'Q2d': 'cross-plane Q', 'omx': 'streamwise vorticity omega_x',   # no ω / λ glyph in the font
         'l2': 'lambda2', 'l2d': 'cross-plane lambda2', 'lci': 'swirling strength lambda_ci',
         'R': 'Rortex (Liutex) R', 'Rx': 'streamwise Rortex R_x'}
NEG = ('l2', 'l2d')            # vortex where the field < 0: isosurface at -level
PM = ('omx', 'Rx')             # signed: isosurfaces at +level and -level
# defaults from C50b b006 (near-wall 99th percentiles: Q 3.5e7, film blocks 1.2e6-4.0e6)
LEVEL = {'Q': 2.0e6, 'Q2d': 2.0e6, 'omx': 2.0e3, 'l2': 2.0e6, 'l2d': 2.0e6, 'lci': 1.5e3, 'R': 3.0e3, 'Rx': 3.0e3}
RANGE = {'Q': 5.0e6, 'Q2d': 5.0e6, 'omx': 5.0e3, 'l2': 5.0e6, 'l2d': 5.0e6, 'lci': 3.0e3, 'R': 6.0e3, 'Rx': 6.0e3}


def iso_levels(field, level):
    return [-level, level] if field in PM else [-level] if field in NEG else [level]


def level_text(field, level):
    return ('±' if field in PM else '-' if field in NEG else '') + f'{level:.2e}'


def swirl_rortex(G, chunk=1 << 20):
    """Swirling strength lambda_ci and Rortex (Liutex) from the velocity gradient G (..., a, b) = du_a/dx_b.
    lambda_ci: imaginary part of the complex eigenvalue pair of G (0 where all three are real).
    Rortex (Wang et al. 2019, explicit form): R = w.r - sqrt((w.r)^2 - 4 lambda_ci^2), r the real eigenvector of G
    (unit, oriented so that w.r > 0), w the vorticity; R = 0 where lambda_ci = 0. Returns lambda_ci, R and the
    streamwise component R_x = R r_x."""
    g = G.reshape(-1, 3, 3)
    n = len(g)
    lci, R, Rx = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in range(0, n, chunk):
        gg = g[s:s + chunk]
        m = len(gg)
        ev, vec = np.linalg.eig(gg)
        im = np.abs(ev.imag)
        ci = im.max(1)
        r = np.real(vec[np.arange(m), :, im.argmin(1)])
        r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-300)
        w = np.stack([gg[:, 2, 1] - gg[:, 1, 2], gg[:, 0, 2] - gg[:, 2, 0], gg[:, 1, 0] - gg[:, 0, 1]], 1)
        wr = (w * r).sum(1)
        sg = np.where(wr < 0, -1.0, 1.0)
        wr *= sg
        rm = np.where(ci > 0, wr - np.sqrt(np.maximum(wr * wr - 4.0 * ci * ci, 0.0)), 0.0)
        lci[s:s + m], R[s:s + m], Rx[s:s + m] = ci, rm, rm * r[:, 0] * sg
    shp = G.shape[:-2]
    return lci.reshape(shp), R.reshape(shp), Rx.reshape(shp)


def tag(a):
    return f'mean_{a.case}_b{a.batch:03d}'


# ---------------------------------------------------------------------------------------------------
# 1. compute (python3)
# ---------------------------------------------------------------------------------------------------
def fields(M, Mt):
    """Q, Q2d, omx, u, theta from the means (..., 4) = U, V, W, T~ and the metrics."""
    from fd_ops_f import grad
    U = M[..., :3]
    G = grad(U, Mt)                                   # (..., a, b) = dU_a / dx_b
    out = {'Q': -0.5 * np.einsum('...ab,...ba->...', G, G),
           'Q2d': -0.5 * (G[..., 1, 1] ** 2 + G[..., 2, 2] ** 2 + 2.0 * G[..., 1, 2] * G[..., 2, 1]),
           'omx': G[..., 2, 1] - G[..., 1, 2]}
    # lambda2 (Jeong & Hussain): eigenvalues of S^2 + W^2, S, W the symmetric and antisymmetric parts
    S, W = 0.5 * (G + np.swapaxes(G, -1, -2)), 0.5 * (G - np.swapaxes(G, -1, -2))
    A = S @ S + W @ W
    out['l2'] = np.linalg.eigvalsh(A)[..., 1]          # middle of 3 (ascending): vortex where < 0
    g = G[..., 1:, 1:]                                 # d(V, W) / d(y, z)
    s2, w2 = 0.5 * (g + np.swapaxes(g, -1, -2)), 0.5 * (g - np.swapaxes(g, -1, -2))
    B = s2 @ s2 + w2 @ w2
    a, b, d = B[..., 0, 0], B[..., 0, 1], B[..., 1, 1]
    out['l2d'] = 0.5 * (a + d) + np.sqrt(0.25 * (a - d) ** 2 + b * b)   # larger of 2: vortex where < 0
    del S, W, A, B
    out['lci'], out['R'], out['Rx'] = swirl_rortex(G)
    T0 = M[..., 3] + 0.5 * (U * U).sum(-1) / CP
    out['u'] = U[..., 0] / U_INF
    out['theta'] = (T0_FS - T0) / (T0_FS - T0_COOL)
    return out


def block_job(run, b, suffix, out):
    from fd_ops_f import metrics
    from tke_io_f import read_stat3_cols
    from q_fields import wall_faces
    from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkIOXML import vtkXMLStructuredGridWriter
    from vtkmodules.util.numpy_support import numpy_to_vtk
    n, shp = b['n'], (b['nk'], b['nj'], b['ni'])
    npt = shp[0] * shp[1] * shp[2]
    C, meta = read_stat3_cols(run, b, suffix, COLS)
    r = C['rho']
    raw = np.stack([C['rhou'] / r, C['rhov'] / r, C['rhow'] / r, C['rhoT'] / r], -1).reshape(shp + (4,))
    del C
    X = np.fromfile(os.path.join(run, f'grid_{n}'), '<f8').reshape(shp + (3,))
    Mt = metrics(X)
    F = fields(raw, Mt)
    F['U'] = raw[..., :3]
    W = wall_faces([((n,), np.concatenate([np.ones(shp + (1,)), raw[..., :3]], -1))], [((n,), X)])
    sg = vtkStructuredGrid()
    sg.SetDimensions(shp[2], shp[1], shp[0])
    p = vtkPoints()
    p.SetData(numpy_to_vtk(np.ascontiguousarray(X.reshape(-1, 3).astype(np.float32)), deep=1))
    sg.SetPoints(p)
    for name, a in F.items():
        v = numpy_to_vtk(np.ascontiguousarray(a.reshape(npt, -1).astype(np.float32)), deep=1)
        v.SetName(name)
        sg.GetPointData().AddArray(v)
    w = vtkXMLStructuredGridWriter()
    w.SetFileName(os.path.join(out, f'block_{n:02d}.vts'))
    w.SetInputData(sg)
    w.SetDataModeToAppended()
    w.SetCompressorTypeToZLib()
    w.Write()
    pc = {k: tuple(float(x) for x in np.percentile(np.abs(F[k]), [99.0, 99.9])) for k in FIELDS}
    return meta['mean_time'], pc, W


def compute(a):
    import block_pool
    from tke_io_f import load_case
    t0 = time.time()
    run = CASES[a.case][0]
    out = os.path.join(DIR, tag(a))
    os.makedirs(out, exist_ok=True)
    _, bl = load_case(run)
    blocks = [bl[n] for n in sorted(bl) if n not in SKIP.get(a.case, ())]
    npt = {b['n']: b['nk'] * b['nj'] * b['ni'] for b in blocks}
    jobs = [(b['n'], (run, b, f'_b{a.batch:03d}', out)) for b in blocks]
    walls, mts = {}, set()
    for n, (mt, pc, W) in block_pool.run(block_job, jobs, lambda n: block_pool.GB + 1500 * npt[n], nw=a.nw):
        walls[n] = W
        mts.add(mt)
        print(f'block {n:2d}: |.| 99th / 99.9th percentile ' + ', '.join(
            f'{k} {pc[k][0]:.1e} / {pc[k][1]:.1e} {UNITS[k]}' for k in FIELDS) + f' [{time.time() - t0:.0f}s]',
              flush=True)
    W = [w for n in sorted(walls) for w in walls[n]]
    np.savez(os.path.join(out, 'walls.npz'), names=np.array([f'{n} {f}' for n, f, _ in W]),
             **{f'w_{m}': fx for m, (_, _, fx) in enumerate(W)})
    with open(os.path.join(DIR, tag(a) + '.vtm'), 'w') as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet" version="1.0">\n'
                '<vtkMultiBlockDataSet>\n')
        for i, b in enumerate(blocks):
            f.write(f'  <DataSet index="{i}" name="block_{b["n"]}" file="{tag(a)}/block_{b["n"]:02d}.vts"/>\n')
        f.write('</vtkMultiBlockDataSet>\n</VTKFile>\n')
    assert len(mts) == 1, mts
    print(f'wrote {os.path.join(DIR, tag(a) + ".vtm")} and {len(W)} wall faces, mean time {mts.pop()} s '
          f'[{time.time() - t0:.0f}s]')


# ---------------------------------------------------------------------------------------------------
# 2. interactive (pvpython)
# ---------------------------------------------------------------------------------------------------
class MeanScene:
    def __init__(self, a):
        import q_render as R
        from vtkmodules.vtkIOXML import vtkXMLMultiBlockDataReader
        vtm = os.path.join(DIR, tag(a) + '.vtm')
        if not os.path.exists(vtm):
            sys.exit(f'{vtm} not found: run  python3 q_mean.py {a.case} --batch {a.batch}  first')
        rd = vtkXMLMultiBlockDataReader()
        rd.SetFileName(vtm)
        rd.Update()
        self.mb = rd.GetOutput()
        self.walls = R.walls_from_npz(os.path.join(DIR, tag(a), 'walls.npz'))
        g = self.mb.GetBlock(0).GetPointData()
        if any(g.GetArray(f) is None for f in FIELDS):
            sys.exit(f'{vtm} lacks some of {FIELDS}: rerun  python3 q_mean.py {a.case}')

    def percentiles(self, name):
        """|name| percentiles over the near-wall region x/D -3..15, z/D -4..2."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        v = []
        for i in range(self.mb.GetNumberOfBlocks()):
            g = self.mb.GetBlock(i)
            q = vtk_to_numpy(g.GetPointData().GetArray(name))
            x = vtk_to_numpy(g.GetPoints().GetData()) / D
            v.append(q[(x[:, 0] > -3) & (x[:, 0] < 15) & (x[:, 2] < 2)])
        p = np.percentile(np.abs(np.concatenate(v)), [90, 99, 99.9])
        print(f'    |{name}| near the wall (x/D -3..15, z/D < 2): 90th / 99th / 99.9th percentile '
              f'{p[0]:.2e} / {p[1]:.2e} / {p[2]:.2e} {UNITS[name]}')


def prompt(text, cur, conv=str, ok=None):
    while True:
        v = input(f'  {text:44s} [{cur}]: ').strip()
        if not v:
            return cur
        try:
            v = conv(v)
            if ok and not ok(v):
                raise ValueError
            return v
        except ValueError:
            print('    invalid, try again')


def ask(s, scene):
    """What to show first, then how."""
    print('\nWhat to show (Enter keeps the value in brackets):')
    s['mode'] = prompt('display: iso (isosurface) / planes (cross-planes)', s['mode'], ok=lambda v: v in ('iso', 'planes'))
    old = s['field']
    print('  fields: Q, Q2d (cross-plane Q), omx (ω_x), l2 (λ2), l2d (cross-plane λ2), lci (swirling strength),\n'
          '          R (Rortex magnitude), Rx (streamwise Rortex, signed)')
    s['field'] = prompt('field', s['field'], ok=lambda v: v in FIELDS)
    scene.percentiles(s['field'])
    if s['field'] != old:
        s['level'], s['c_min'], s['c_max'] = LEVEL[s['field']], -RANGE[s['field']], RANGE[s['field']]
    print('How:')
    if s['mode'] == 'iso':
        note = ' (shown at + and -)' if s['field'] in PM else ' (shown at -level)' if s['field'] in NEG else ''
        lv = 'isosurface level' + note + f' [{UNITS[s["field"]]}]'
        s['level'] = prompt(lv, s['level'], float, lambda v: v > 0 or s['field'] not in PM + NEG)
        s['colour'] = prompt('colour: theta / u / field', s['colour'], ok=lambda v: v in ('theta', 'u', 'field'))
    else:
        s['xD'] = prompt('cross-planes x/D (space separated)', ' '.join(f'{x:g}' for x in s['xD']),
                         lambda v: [float(x) for x in v.split()])
        s['xD'] = s['xD'] if isinstance(s['xD'], list) else [float(x) for x in s['xD'].split()]
        s['colour'] = 'field'
    if s['colour'] == 'theta' and (s['c_min'], s['c_max']) != (0.0, 1.0) and s.get('_last_colour') != 'theta':
        s['c_min'], s['c_max'] = 0.0, 1.0
    if s['colour'] == 'u' and s.get('_last_colour') != 'u':
        s['c_min'], s['c_max'] = -0.2, 1.1
    if s['colour'] == 'field' and s.get('_last_colour') != 'field':
        s['c_min'], s['c_max'] = -RANGE[s['field']], RANGE[s['field']]
    s['_last_colour'] = s['colour']
    s['c_min'] = prompt('colour min', s['c_min'], float)
    s['c_max'] = prompt('colour max', s['c_max'], float)
    s['walls'] = prompt('walls: 1 / 0', int(s['walls']), int, lambda v: v in (0, 1))
    return s


def build(view, scene, s, title, label):
    import q_render as R
    from paraview.simple import Contour, Slice, Show, ColorBy, GetColorTransferFunction, Text, GetScalarBar
    src = R.producer(scene.mb)
    f = s['field']
    if s['mode'] == 'iso':
        con = Contour(Input=src)
        con.ContourBy = ['POINTS', f]
        con.Isosurfaces = iso_levels(s['field'], s['level'])
        con.ComputeScalars = 1
        objs = [con]
        what = f'{LABEL[s["field"]]} = {level_text(s["field"], s["level"])} {UNITS[s["field"]]}'
    else:
        objs = []
        for xD in s['xD']:
            sl = Slice(Input=src)
            sl.SliceType.Origin, sl.SliceType.Normal = [xD * D, 0.0, 0.0], [1.0, 0.0, 0.0]
            objs.append(sl)
        what = f'{LABEL[s["field"]]} on x/D = ' + ', '.join(f'{x:g}' for x in s['xD'])
    carr = f if s['colour'] == 'field' else s['colour']
    lut = GetColorTransferFunction(carr)
    lut.ApplyPreset('Cool to Warm', True)
    if s['colour'] == 'theta':
        lut.InvertTransferFunction()                      # coolant (theta = 1) blue, free stream red
    disps = []
    for o in objs:
        d = Show(o, view)
        ColorBy(d, ('POINTS', carr))
        d.Ambient, d.Diffuse, d.Specular = 0.3, 0.8, 0.1
        disps.append(d)
    lut.AutomaticRescaleRangeMode = 'Never'               # after ColorBy, which rescales to the data
    lut.RescaleTransferFunction(s['c_min'], s['c_max'])
    disps[0].SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = {'theta': 'coolant fraction', 'u': 'u / U'}.get(s['colour'], f'{LABEL[s["field"]]} [{UNITS[s["field"]]}]')
    bar.ComponentTitle = ''
    bar.RangeLabelFormat = '%.1f' if s['colour'] in ('theta', 'u') else '%.1e'
    wsrc = R.producer(scene.walls)
    wdisp = Show(wsrc, view)
    wdisp.Representation = 'Surface'
    wdisp.AmbientColor = wdisp.DiffuseColor = [0.25, 0.25, 0.25]
    wdisp.Visibility = int(s['walls'])
    txt = Text(Text=label)
    tdisp = Show(txt, view)
    tdisp.WindowLocation, tdisp.FontSize = 'Upper Left Corner', 14
    tsrc = Text(Text=f'{title}: {what}')
    ttl = Show(tsrc, view)
    ttl.WindowLocation, ttl.FontSize = 'Upper Center', 14
    view.OrientationAxesVisibility = 1
    view.Background = [1, 1, 1]
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    return dict(src=src, objs=objs, con=objs[0], wsrc=wsrc, wdisp=wdisp, txt=txt, tsrc=tsrc, bar=bar, lut=lut)


def teardown(view, P):
    from paraview.simple import Delete, Hide
    for o in P['objs']:
        Hide(o, view)
    for o in [P['tsrc'], P['txt']] + P['objs'] + [P['wsrc'], P['src']]:
        Delete(o)


def defaults():
    import q_render as R
    return dict(mode='iso', field='Q', level=LEVEL['Q'], colour='theta', c_min=0.0, c_max=1.0,
                walls=1, xD=[2.0, 5.0, 10.0], _last_colour='theta'), dict(R.DEFAULT_CAMERA)


def load_config(a):
    cfg = os.path.join(HERE, f'q_mean_config_{a.case}.json')
    s, cam = defaults()
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        cam = c['camera']
        old = c['settings']
        if 'mode' in old:
            s.update(old)
            s.pop('sym', None)                         # symmetrisation was removed (user, 2026-11-05)
        else:                                          # config from the first version (Q isosurface only)
            s.update(level=old['Q_level'], colour=old['colour'], c_min=old['c_min'], c_max=old['c_max'],
                     walls=int(old['walls']))
        print(f'loaded {cfg}')
    return cfg, s, cam


def interactive(a):
    import q_render as R
    from paraview.simple import GetActiveViewOrCreate, Render, Interact, SaveScreenshot
    cfg, s, cam = load_config(a)
    scene = MeanScene(a)
    view = GetActiveViewOrCreate('RenderView')
    view.ViewSize = R.IMG_RES
    label = f'time-averaged: stat3 batch {a.batch} ({a.batch}.00 FT)'
    while True:
        s = ask(s, scene)
        P = build(view, scene, s, CASES[a.case][1], label)
        R.set_camera(view, cam)
        Render()
        R.set_camera(view, cam)
        Render()
        R.keys(view, P)
        print('ParaView window open: set the view, then CLOSE the window.  Keys: r reset, w walls, arrows pan.')
        Interact()
        cam = R.get_camera(view)
        s['walls'] = int(P['wdisp'].Visibility)
        if input('\nAdjust and re-preview? [y/N]: ').strip().lower() != 'y':
            break
        teardown(view, P)
    json.dump({'settings': s, 'camera': cam}, open(cfg, 'w'), indent=2)
    print(f'saved {cfg}')
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    png = os.path.join(HERE, 'results', tag(a) + '_view.png')
    R.set_camera(view, cam)
    Render()
    SaveScreenshot(png, view, ImageResolution=R.IMG_RES)
    print(f'wrote {png}')
    teardown(view, P)


# ---------------------------------------------------------------------------------------------------
# 3. sweep (pvpython, offscreen): the saved isosurface view at a range of levels
# ---------------------------------------------------------------------------------------------------
def sweep(a):
    import q_render as R
    from paraview.simple import GetActiveViewOrCreate, Render, SaveScreenshot
    cfg, s, cam = load_config(a)                       # camera and walls from the saved view
    s['mode'] = 'iso'
    if a.field:
        s['field'] = a.field
    if a.colour:
        s['colour'] = a.colour
    elif s['field'] in PM:
        s['colour'] = 'field'                          # the + and - surfaces red and blue
    if s['colour'] == 'theta':
        s['c_min'], s['c_max'] = 0.0, 1.0
    elif s['colour'] == 'u':
        s['c_min'], s['c_max'] = -0.2, 1.1
    q0, q1, dq = a.sweep
    levels = [q0 + i * dq for i in range(int(round((q1 - q0) / dq)) + 1)]
    f = s['field']
    out =os.path.join(HERE, 'results', f'{tag(a)}_sweep_{f}')
    os.makedirs(out, exist_ok=True)
    scene = MeanScene(a)
    view = GetActiveViewOrCreate('RenderView')
    view.ViewSize = R.IMG_RES
    title = CASES[a.case][1]
    P = build(view, scene, dict(s, level=levels[0]), title, f'time-averaged: stat3 batch {a.batch} ({a.batch}.00 FT)')
    Render()
    for q in levels:
        P['con'].Isosurfaces = iso_levels(s['field'], q)
        P['tsrc'].Text = f'{title}: {LABEL[s["field"]]} = {level_text(s["field"], q)} {UNITS[s["field"]]}'
        if s['colour'] == 'field':
            P['lut'].RescaleTransferFunction(-q, q)
        R.set_camera(view, cam)
        Render()
        png = os.path.join(out, f'{s["field"]}_{q:.2e}.png')
        SaveScreenshot(png, view, ImageResolution=R.IMG_RES)
        print(f'wrote {png}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', choices=sorted(CASES))
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--nw', type=int, default=4)
    ap.add_argument('--sweep', type=float, nargs=3, metavar=('Q0', 'Q1', 'DQ'),
                    help='offscreen: the saved isosurface view at levels Q0, Q0 + DQ, ..., Q1')
    ap.add_argument('--field', choices=FIELDS, help='--sweep: field (default: the saved one)')
    ap.add_argument('--colour', choices=('theta', 'u', 'field'), help='--sweep: colour (default: saved; omx: field)')
    a = ap.parse_args()
    global DIR
    DIR = DIRS[a.case]
    try:
        import paraview.simple  # noqa: F401
        pv = True
    except ImportError:
        pv = False
    if not pv:
        compute(a)
    elif a.sweep:
        sweep(a)
    else:
        interactive(a)


if __name__ == '__main__':
    main()
