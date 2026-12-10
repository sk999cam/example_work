#!/usr/bin/env python3
"""Stage 2 of the vortex video (PLAN.md): isosurfaces of the streamwise Rortex R_x (at +-level, coloured by sign;
default 1.25e3 1/s) or of Q, one frame per record, then mp4. The first prompt chooses the field.
Adapted from 3DNS_FP/plot_ucu_filmcooled_Q.py (stage 2): same interactive set-up, saved camera and offscreen
workers, but for the 20 curvilinear near-wall boxes of q_fields.py.

    pvpython q_render.py                 # interactive: settings in the terminal, then a ParaView window on the
                                         # first record; set the view, close the window; re-preview or accept.
                                         # Saves q_render_config.json, then renders every frame and the video.
    pvpython q_render.py --batch [--test] [--nw 8]     # offscreen frames from the saved config
    python3  q_render.py --encode [--fps 25]           # frames -> q_c50b.mp4 (OpenCV, mp4v)

Keys in the ParaView window: r reset camera, w walls on/off, arrows pan.
Data from q_fields.py in DIR = /mnt/Tank/DNS/analysis/q_video_c50b: grid.npz, walls.npz, fields/q_<rec>.npz,
times.txt. Output: DIR/frames/q_<n>.png (n = frame number), DIR/q_c50b.mp4 (or q_c50b_test.mp4 with --test).
The grid is built once per process; per frame only the arrays Q, Rx, u, theta are swapped.
Without q_render_config.json the camera comes from q_mean_config_c50b.json (the time-averaged view).
"""
import json, os, subprocess, sys, time

DIR = '/mnt/Tank/DNS/analysis/q_video_c50b'
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, 'q_render_config.json')
PVPYTHON = '/opt/Paraview/Paraview-5.11.2/bin/pvpython'
IMG_RES = [1920, 1080]
N_TEST = 10

FIELDS = {'Q': ('Q', '1/s²', 1.0e9), 'Rx': ('streamwise Rortex R_x', '1/s', 1.25e3)}   # label, unit, default level
DEFAULTS = dict(
    field='Rx',            # Rx: isosurfaces at +level and -level (the two CVP legs); Q: at +level
    level=1.25e3,          # chosen on the time-averaged sweep (user, 2026-11-05)
    colour='field',        # field (sign, red + / blue -), theta (0 free stream, 1 coolant) or u (u/U)
    c_min=-1.25e3, c_max=1.25e3,
    walls=True,
)
# default view: the camera saved in q_mean_config_c50b.json if there is one, else from above and to the side
D = 0.00775
DEFAULT_CAMERA = {'position': [-4 * D, -9 * D, 7 * D], 'focal': [5 * D, 0.0, 0.0], 'up': [0.0, 0.0, 1.0]}
MEAN_CONFIG = os.path.join(HERE, 'q_mean_config_c50b.json')


def load_settings():
    """Settings and camera: q_render_config.json, else the defaults with the q_mean camera."""
    s, cam = dict(DEFAULTS), dict(DEFAULT_CAMERA)
    if os.path.exists(CONFIG):
        c = json.load(open(CONFIG))
        old = c['settings']
        if 'Q_level' in old:                                # first version: Q only
            old = dict(field='Q', level=old['Q_level'], colour=old['colour'], c_min=old['c_min'],
                       c_max=old['c_max'], walls=old['walls'])
        s.update(old)
        cam = c['camera']
        print(f'loaded {CONFIG}')
    elif os.path.exists(MEAN_CONFIG):
        cam = json.load(open(MEAN_CONFIG))['camera']
        print(f'camera from {MEAN_CONFIG}')
    return s, cam


def iso_levels(s):
    return [-s['level'], s['level']] if s['field'] == 'Rx' else [s['level']]


def records(test):
    recs = sorted(int(f[2:7]) for f in os.listdir(os.path.join(DIR, 'fields'))
                  if f.startswith('q_') and f.endswith('.npz') and '.tmp' not in f)
    return recs[:N_TEST] if test else recs


def times():
    import numpy as np
    a = np.loadtxt(os.path.join(DIR, 'times.txt'), ndmin=2)
    return {int(r): tud for r, _, tud in a}


# ---------------------------------------------------------------------------------------------------
# VTK data (pvpython)
# ---------------------------------------------------------------------------------------------------
class Scene:
    """The multiblock grid (built once), the walls, and the arrays of one record."""

    def __init__(self):
        import numpy as np
        from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkStructuredGrid
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.util.numpy_support import numpy_to_vtk
        self.np, self.n2v = np, numpy_to_vtk
        G = np.load(os.path.join(DIR, 'grid.npz'))
        self.mb, self.grids, self.sizes = vtkMultiBlockDataSet(), [], []
        for m, bx in enumerate(G['boxes']):
            x = G[f'x_{bx[0]}']
            nk, nj, ni = x.shape[:3]
            sg = vtkStructuredGrid()
            sg.SetDimensions(ni, nj, nk)                      # C order (nk, nj, ni): i fastest, as VTK
            p = vtkPoints()
            p.SetData(numpy_to_vtk(np.ascontiguousarray(x.reshape(-1, 3)), deep=1))
            sg.SetPoints(p)
            self.mb.SetBlock(m, sg)
            self.grids.append(sg)
            self.sizes.append(nk * nj * ni)
        self.walls = walls_from_npz(os.path.join(DIR, 'walls.npz'))

    def load(self, rec):
        np = self.np
        F = np.load(os.path.join(DIR, 'fields', f'q_{rec:05d}.npz'))
        for name in ('Q', 'Rx', 'u', 'theta'):
            if name not in F:
                continue
            a = F[name].astype(np.float32)
            off = 0
            for sg, n in zip(self.grids, self.sizes):
                v = self.n2v(a[off:off + n], deep=1)
                v.SetName(name)
                sg.GetPointData().AddArray(v)
                off += n
        self.mb.Modified()


def walls_from_npz(path):
    """Multiblock of the wall faces in a walls.npz (q_fields.py or q_mean.py)."""
    import numpy as np
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkStructuredGrid
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.util.numpy_support import numpy_to_vtk
    mb, W = vtkMultiBlockDataSet(), np.load(path)
    for m in range(len(W['names'])):
        w = W[f'w_{m}']
        sg = vtkStructuredGrid()
        sg.SetDimensions(w.shape[1], w.shape[0], 1)
        p = vtkPoints()
        p.SetData(numpy_to_vtk(np.ascontiguousarray(w.reshape(-1, 3)), deep=1))
        sg.SetPoints(p)
        mb.SetBlock(m, sg)
    return mb


def producer(data):
    from paraview.simple import TrivialProducer
    src = TrivialProducer()
    src.GetClientSideObject().SetOutput(data)
    return src


def refresh(src):
    src.GetClientSideObject().Modified()
    src.MarkModified(src)


def build(view, scene, s, title='C50b (50M LES), BR 1.5'):
    """Contour + colour + walls + time label on view. Returns the proxies. scene needs .mb (multiblock with
    point arrays Q, Rx, u, theta) and .walls (multiblock of wall surfaces)."""
    from paraview.simple import Contour, Show, ColorBy, GetColorTransferFunction, Text, GetScalarBar
    f = s['field']
    lab, unit, _ = FIELDS[f]
    src = producer(scene.mb)
    con = Contour(Input=src)
    con.ContourBy = ['POINTS', f]
    con.Isosurfaces = iso_levels(s)
    con.ComputeScalars = int(s['colour'] == 'field')
    disp = Show(con, view)
    carr = f if s['colour'] == 'field' else s['colour']
    ColorBy(disp, ('POINTS', carr))
    lut = GetColorTransferFunction(carr)
    lut.ApplyPreset('Cool to Warm', True)
    if s['colour'] == 'theta':
        lut.InvertTransferFunction()                      # coolant (theta = 1) blue, free stream red
    lut.AutomaticRescaleRangeMode = 'Never'               # after ColorBy, which rescales to the data
    lut.RescaleTransferFunction(s['c_min'], s['c_max'])
    disp.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = {'theta': 'coolant fraction', 'u': 'u / U'}.get(s['colour'], f'{lab} [{unit}]')
    bar.ComponentTitle = ''
    bar.RangeLabelFormat = '%.1f' if s['colour'] in ('theta', 'u') else '%.1e'
    disp.Ambient, disp.Diffuse, disp.Specular = 0.3, 0.8, 0.1
    wsrc = producer(scene.walls)
    wdisp = Show(wsrc, view)
    wdisp.Representation = 'Surface'
    wdisp.AmbientColor = wdisp.DiffuseColor = [0.25, 0.25, 0.25]
    wdisp.Visibility = int(s['walls'])
    txt = Text()
    tdisp = Show(txt, view)
    tdisp.WindowLocation = 'Upper Left Corner'
    tdisp.FontSize = 14
    pm = '±' if f == 'Rx' else ''
    tsrc = Text(Text=f'{title}: {lab} = {pm}{s["level"]:.2e} {unit}')
    ttl = Show(tsrc, view)
    ttl.WindowLocation = 'Upper Center'
    ttl.FontSize = 14
    view.OrientationAxesVisibility = 1
    view.Background = [1, 1, 1]
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    return dict(src=src, con=con, disp=disp, wsrc=wsrc, wdisp=wdisp, txt=txt, tdisp=tdisp, tsrc=tsrc, ttl=ttl)


def set_camera(view, cam):
    view.CameraPosition, view.CameraFocalPoint, view.CameraViewUp = cam['position'], cam['focal'], cam['up']


def get_camera(view):
    return {'position': list(view.CameraPosition), 'focal': list(view.CameraFocalPoint), 'up': list(view.CameraViewUp)}


# ---------------------------------------------------------------------------------------------------
# interactive set-up (pvpython, with a display)
# ---------------------------------------------------------------------------------------------------
def _prompt(text, cur, conv=str, ok=None):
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


def ask(s, pct=None):
    """Field first, then level, colour, range, walls. pct(field) prints that field's percentiles."""
    print('\nRender settings (Enter keeps the value in brackets):')
    old_f, old_c = s['field'], s['colour']
    s['field'] = _prompt('field: Rx (streamwise Rortex, ±level) / Q', s['field'], ok=lambda v: v in FIELDS)
    if pct:
        pct(s['field'])
    if s['field'] != old_f:
        s['level'] = FIELDS[s['field']][2]
    s['level'] = _prompt(f'isosurface level [{FIELDS[s["field"]][1]}]', s['level'], float, lambda v: v > 0)
    s['colour'] = _prompt('colour: field (sign) / theta / u', s['colour'], ok=lambda v: v in ('field', 'theta', 'u'))
    if s['colour'] != old_c or s['field'] != old_f or s['colour'] == 'field':
        s['c_min'], s['c_max'] = {'theta': (0.0, 1.0), 'u': (-0.2, 1.1)}.get(s['colour'], (-s['level'], s['level']))
    s['c_min'] = _prompt('colour min', s['c_min'], float)
    s['c_max'] = _prompt('colour max', s['c_max'], float)
    s['walls'] = bool(_prompt('walls: 1 / 0', int(s['walls']), int, lambda v: v in (0, 1)))
    return s


_KEYS = {}


def keys(view, P):
    """r / w / arrows on the render window. The observer is added once; later calls only point it at the
    current proxies P (re-preview builds new ones)."""
    import math
    _KEYS['P'] = P
    if _KEYS.get('added'):
        return
    rw = view.GetRenderWindow()
    ren = rw.GetRenderers().GetFirstRenderer()

    def on_key(obj, event):
        k, cam = obj.GetKeySym(), ren.GetActiveCamera()
        if k == 'r':
            ren.ResetCamera()
        elif k == 'w':
            wd = _KEYS['P']['wdisp']
            wd.Visibility = 1 - wd.Visibility
        elif k in ('Left', 'Right', 'Up', 'Down'):
            pos, foc, up = list(cam.GetPosition()), list(cam.GetFocalPoint()), list(cam.GetViewUp())
            step = -0.005 * cam.GetDistance()
            vd = [foc[i] - pos[i] for i in range(3)]
            n = math.sqrt(sum(c * c for c in vd)); vd = [c / n for c in vd]
            rt = [vd[1] * up[2] - vd[2] * up[1], vd[2] * up[0] - vd[0] * up[2], vd[0] * up[1] - vd[1] * up[0]]
            n = math.sqrt(sum(c * c for c in rt)); rt = [c / n for c in rt]
            tu = [rt[1] * vd[2] - rt[2] * vd[1], rt[2] * vd[0] - rt[0] * vd[2], rt[0] * vd[1] - rt[1] * vd[0]]
            d = {'Left': [-step * c for c in rt], 'Right': [step * c for c in rt],
                 'Up': [step * c for c in tu], 'Down': [-step * c for c in tu]}[k]
            cam.SetPosition([pos[i] + d[i] for i in range(3)])
            cam.SetFocalPoint([foc[i] + d[i] for i in range(3)])
        else:
            return
        rw.Render()

    rw.GetInteractor().AddObserver('KeyPressEvent', on_key)
    _KEYS['added'] = True


def teardown(P):
    from paraview.simple import Delete, Hide
    for k in ('tsrc', 'txt', 'con', 'wsrc', 'src'):
        Hide(P[k])
        Delete(P[k])


def session(view, scene, s, cam, title, label, pct=None):
    """The interactive loop: settings in the terminal, ParaView window, re-preview. Returns the settings,
    the camera and the proxies of the accepted view (still shown, for a screenshot; teardown(P) after)."""
    from paraview.simple import Render, Interact
    while True:
        s = ask(s, pct)
        P = build(view, scene, s, title)
        P['txt'].Text = label
        set_camera(view, cam)
        Render()
        set_camera(view, cam)                              # the first Render resets the camera once
        Render()
        keys(view, P)
        print('ParaView window open: set the view, then CLOSE the window.  Keys: r reset, w walls, arrows pan.')
        Interact()
        cam = get_camera(view)
        s['walls'] = bool(P['wdisp'].Visibility)
        if input('\nAdjust settings and re-preview? [y/N]: ').strip().lower() != 'y':
            return s, cam, P
        teardown(P)


def interactive():
    from paraview.simple import GetActiveViewOrCreate
    recs = records(False)
    if not recs:
        sys.exit(f'no fields in {DIR}/fields: run q_fields.py first')
    s, cam = load_settings()
    scene = Scene()
    scene.load(recs[0])
    np = scene.np
    F = np.load(os.path.join(DIR, 'fields', f'q_{recs[0]:05d}.npz'))
    if 'Rx' not in F:
        sys.exit(f'record {recs[0]} has no Rx: rerun q_fields.py (with --force) for these records')

    def pct(f):
        a = np.abs(F[f].astype(np.float32))
        print('    |%s| [%s] on record %d: 90th / 99th / 99.9th percentile %.2e / %.2e / %.2e'
              % ((f, FIELDS[f][1], recs[0]) + tuple(np.percentile(a, [90, 99, 99.9]))))

    tud = times()
    view = GetActiveViewOrCreate('RenderView')
    view.ViewSize = IMG_RES
    s, cam, P = session(view, scene, s, cam, 'C50b (50M LES), BR 1.5', f't U/D = {tud[recs[0]]:.1f}', pct)
    teardown(P)
    json.dump({'settings': s, 'camera': cam}, open(CONFIG, 'w'), indent=2)
    print(f'saved {CONFIG}')
    test = input('Render the 10 test frames only (t) or all records (a)? [t]: ').strip().lower() != 'a'
    rc = subprocess.run([PVPYTHON, '--force-offscreen-rendering', os.path.abspath(__file__), '--batch']
                        + (['--test'] if test else [])).returncode
    if rc == 0:
        subprocess.run(['python3', os.path.abspath(__file__), '--encode'] + (['--test'] if test else []))


# ---------------------------------------------------------------------------------------------------
# batch (offscreen pvpython workers)
# ---------------------------------------------------------------------------------------------------
def worker(a, b, test):
    from paraview.simple import GetActiveViewOrCreate, Render, SaveScreenshot
    st, cm = load_settings()
    c = {'settings': st, 'camera': cm}
    recs = records(test)[a:b]
    tud = times()
    out = os.path.join(DIR, 'frames_test' if test else 'frames')
    os.makedirs(out, exist_ok=True)
    scene = Scene()
    view = GetActiveViewOrCreate('RenderView')
    view.ViewSize = IMG_RES
    P = None
    for n, r in enumerate(recs, start=a):
        t0 = time.time()
        scene.load(r)
        if P is None:
            P = build(view, scene, c['settings'])
            set_camera(view, c['camera'])
            Render()
            set_camera(view, c['camera'])                 # the first Render resets the camera once
        else:
            refresh(P['src'])
        P['txt'].Text = f't U/D = {tud[r]:.1f}'
        Render()
        SaveScreenshot(os.path.join(out, f'q_{n:05d}.png'), view, ImageResolution=IMG_RES)
        print(f'worker [{a}:{b}] frame {n} (record {r}) {time.time() - t0:.1f} s', flush=True)


def batch(test, nw):
    from concurrent.futures import ThreadPoolExecutor
    n = len(records(test))
    nw = min(nw, n)
    size = (n + nw - 1) // nw
    chunks = [(i, min(i + size, n)) for i in range(0, n, size)]
    print(f'{n} frames, {len(chunks)} workers', flush=True)

    def run(ch):
        return ch, subprocess.run([PVPYTHON, '--force-offscreen-rendering', os.path.abspath(__file__), '--worker',
                                   str(ch[0]), str(ch[1])] + (['--test'] if test else [])).returncode

    t0 = time.time()
    with ThreadPoolExecutor(len(chunks)) as ex:
        for ch, rc in ex.map(run, chunks):
            print(f'worker {ch}: {"OK" if rc == 0 else f"FAILED rc {rc}"}', flush=True)
            if rc:
                sys.exit(1)
    print(f'frames done [{time.time() - t0:.0f}s]')


def encode(test, fps):
    import glob
    import cv2
    frames = sorted(glob.glob(os.path.join(DIR, 'frames_test' if test else 'frames', 'q_?????.png')))
    if not frames:
        sys.exit('no frames')
    h, w = cv2.imread(frames[0]).shape[:2]
    path = os.path.join(DIR, 'q_c50b_test.mp4' if test else 'q_c50b.mp4')
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        vw.write(cv2.imread(f))
    vw.release()
    print(f'wrote {path}: {len(frames)} frames at {fps} fps = {len(frames) / fps:.1f} s')


if __name__ == '__main__':
    argv = sys.argv[1:]
    test = '--test' in argv
    opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    if '--worker' in argv:
        i = argv.index('--worker')
        worker(int(argv[i + 1]), int(argv[i + 2]), test)
    elif '--batch' in argv:
        batch(test, opt('--nw', 8))
    elif '--encode' in argv:
        encode(test, opt('--fps', 25))
    else:
        interactive()
