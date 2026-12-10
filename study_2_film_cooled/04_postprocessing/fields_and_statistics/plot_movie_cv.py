#!/usr/bin/env python3
"""Plane-sampler movies (Mach, optionally T) drawn with OpenCV, written as animated WebP.

    python3 plot_movie_cv.py RUN_DIR NAME [NAME ...] [--with-T] [--dpi 200] [--ss 3] [--every 1] [--np 8]
                             [--fps 12] [--fmt webp|gif|png] [--quality 95] [--frames N ...] [--chunk 64] [--out DIR]

NAME: cl (with cl_ext and the hole), x4, x10 (with their _ext bands), z000, z010, z050, z100, piv_cl, piv_x4.
The same pictures as plot_cl_movie.py / plot_samp_movie.py (Mach 0..vmax viridis, T tmin..tmax coolwarm; wide
planes stacked, cross planes side by side), drawn differently:
  - matplotlib draws the static parts once (axes, ticks, labels, colour bars, title) as an RGBA template;
  - per frame, each panel is a gather of the sampled values through a precomputed pixel -> sample map (nearest
    sample, the footprint of pcolormesh shading='auto') and a 256-entry colour table;
  - cl: the solid (plate, hole walls, reservoir face) is the exact grid outline at y = 0 (plane_outline.py),
    filled over the field with cv2.fillPoly(LINE_AA) at 1/16-pixel precision, with a black anti-aliased outline;
  - the frame is drawn at ss x dpi and box-filtered down (cv2.INTER_AREA), which anti-aliases every edge.
Fluid pixels are the sampled values (nearest sample); unsampled points (solids of the piv planes, records
without their _ext band) are grey. Records are matched to the _ext records by time (the step restarts every job).
Output: RUN_DIR/hist_samp_<name>/<name>_mach[_T].webp (full colour, lossy at --quality; plays in browsers and
most image viewers; drawn and encoded in chunks of --chunk frames, so memory does not grow with the
record count), or .gif, or the PNG frames <name>_cv_NNNNN.png with --fmt png.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_field as pf  # noqa: E402
import plane_outline  # noqa: E402
from plot_samp_movie import plane_setup, LABEL  # noqa: E402

D, U = 7.75e-3, 86.2812
SHIFT = 4                               # cv2 fixed-point bits for polygon vertices (1/16 px)
GREY = 191
G = {}


def tkey(t):
    return int(round(t * 1e9))


def records(run, name, npts):
    tt = np.loadtxt(os.path.join(run, f'samp_{name}.time'), ndmin=2)
    last = {}
    for r, s, t in zip(tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]):
        last[r] = (s, t)
    nrec = os.path.getsize(os.path.join(run, f'samp_{name}.bin')) // (npts * 20)
    return [(r, *last[r]) for r in sorted(last) if r < nrec]


def ext_records(run, name, n):
    et = np.loadtxt(os.path.join(run, f'samp_{name}_ext.time'), ndmin=2)
    nrec = os.path.getsize(os.path.join(run, f'samp_{name}_ext.bin')) // (n * 20)
    return {tkey(t): int(r) for r, t in zip(et[:, 0], et[:, 2]) if r < nrec}


def fields(path, npts, r):
    q = np.asarray(np.memmap(path, '<f4', 'r', offset=r * npts * 20, shape=(npts, 5)), np.float32)
    return {'M': np.sqrt(q[:, 1]**2 + q[:, 2]**2 + q[:, 3]**2) / np.sqrt(G['gam'] * G['R'] * q[:, 4]),
            'T': q[:, 4]}


def lut(name):
    return (cm.get_cmap(name)(np.linspace(0, 1, 256))[:, :3] * 255 + 0.5).astype(np.uint8)


def template(P, a):
    """Static RGBA layer and each panel's pixel box (x0, y0, x1, y1) at ss x dpi; stamp anchor (right, top)."""
    ca, cb, nv, wide = P['ca'], P['cb'], len(P['vars']), P['wide']
    if P['name'] == 'cl':
        figsize, frac = (16, 4.4 * nv - 0.4 * (nv - 1)), 0.02
    else:
        w, h = np.ptp(ca), np.ptp(cb)
        figsize = (16, max(2.4, 16 * h / w + 1.0)) if wide else (8, 8 * h / w * 0.9 + 1.4)
        if nv == 2:
            figsize = (figsize[0], 2 * figsize[1] - 0.6) if wide else (2 * figsize[0] - 0.8, figsize[1])
        frac = 0.03 if wide else 0.046
    fig, axs = plt.subplots(nv if wide else 1, 1 if wide else nv, figsize=figsize, squeeze=False, dpi=a.dpi * a.ss)
    fig.patch.set_alpha(0)
    specs = {'M': ('viridis', 0, a.vmax, 'Mach'), 'T': ('coolwarm', a.tmin, a.tmax, 'T (K)')}
    axl = list(axs.flat)
    for ax, k in zip(axl, P['vars']):
        cmap, lo, hi, lab = specs[k]
        ax.set_xlim(ca.min(), ca.max())
        ax.set_ylim(cb.min(), cb.max())
        ax.set_aspect('equal')
        ax.patch.set_alpha(0)
        ax.set_xlabel(P['labels'][0])
        ax.set_ylabel(P['labels'][1])
        fig.colorbar(cm.ScalarMappable(colors.Normalize(lo, hi), cmap), ax=ax, pad=0.01, fraction=frac, label=lab)
    what = ' and '.join('Mach' if k == 'M' else 'T' for k in P['vars'])
    where = 'centreline plane y = 0' if P['name'] == 'cl' else LABEL.get(P['name'], P['name'])
    fs = 10 if P['name'] == 'cl' else (9 if wide else 8)
    axl[0].set_title(f"{P['run']}: {what}, {where}", fontsize=fs, loc='left')
    sax = axl[0] if wide else axl[-1]
    sax.set_title(' ' * 44, fontsize=fs, loc='right', family='monospace')    # room for the time stamp
    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    H = rgba.shape[0]
    boxes = []
    for ax in axl:
        b = ax.get_window_extent()
        boxes.append((int(round(b.x0)), int(round(H - b.y1)), int(round(b.x1)), int(round(H - b.y0))))
    sb = sax.get_window_extent()
    plt.close(fig)
    return rgba, boxes, (sb.x1, H - sb.y1), fs


def pixel_map(ca, cb, box):
    """Flat sample index (ia * nb + ib) of every pixel centre of a panel box (nearest sample)."""
    x0, y0, x1, y1 = box
    W, H = x1 - x0, y1 - y0
    xc = ca.min() + (np.arange(W) + 0.5) / W * np.ptp(ca)
    yc = cb.max() - (np.arange(H) + 0.5) / H * np.ptp(cb)
    ia = np.clip(np.searchsorted(0.5 * (ca[1:] + ca[:-1]), xc), 0, len(ca) - 1).astype(np.int32)
    ib = np.clip(np.searchsorted(0.5 * (cb[1:] + cb[:-1]), yc), 0, len(cb) - 1).astype(np.int32)
    return ia[None, :] * np.int32(len(cb)) + ib[:, None]


def to_px(Pts, ca, cb, box):
    x0, y0, x1, y1 = box
    W, H = x1 - x0, y1 - y0
    px = (Pts[:, 0] - ca.min()) / np.ptp(ca) * W
    py = (cb.max() - Pts[:, 1]) / np.ptp(cb) * H
    return np.round(np.stack([px, py], 1) * (1 << SHIFT)).astype(np.int32)


def frame(args):
    i, (r, step, t) = args
    n = G['n']
    F = {k: np.full(n, np.nan, np.float32) for k in G['vars']}
    f = fields(G['bin'], G['npts'], r)
    for k in G['vars']:
        F[k][G['pos']] = f[k]
    e = G['ext']
    if e and tkey(t) in e['recs']:
        f = fields(e['bin'], len(e['iext']), e['recs'][tkey(t)])
        for k in G['vars']:
            F[k][e['iext']] = f[k]
    img = G['base'].copy()
    for j, (k, box) in enumerate(zip(G['vars'], G['boxes'])):
        v = F[k]
        if G['fill'] is not None:
            v[G['fill'][0]] = v[G['fill'][1]]
        lo, hi = G['range'][k]
        idx = np.clip((v - lo) * (255 / (hi - lo)) + 0.5, 0, 255)
        col = G['lut'][k][np.nan_to_num(idx).astype(np.uint8)]
        col[~np.isfinite(v)] = GREY
        rgb = col[G['pmap'][j]]
        if G['solid'] is not None:
            cv2.fillPoly(rgb, [G['solid'][j]], (GREY,) * 3, lineType=cv2.LINE_AA, shift=SHIFT)
            cv2.polylines(rgb, [G['line'][j]], False, (0, 0, 0), thickness=G['lw'], lineType=cv2.LINE_AA,
                          shift=SHIFT)
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = rgb
    ov, oa, oc = G['over']
    fl = img.reshape(-1, 3)
    fl[ov] = (fl[ov] * (1 - oa) + oc * oa).astype(np.uint8)
    ss = G['ss']
    img = cv2.resize(img, (img.shape[1] // ss, img.shape[0] // ss), interpolation=cv2.INTER_AREA)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    stamp = f"t U/D = {t * U / D:6.2f}   step {step}   t = {t * 1e3:.4f} ms"
    xr, yt = G['stamp_xy']
    d.text((xr / ss - d.textlength(stamp, font=G['font']), yt / ss - G['font'].size * 1.3), stamp,
           fill='black', font=G['font'])
    if G['fmt'] == 'png':
        fn = os.path.join(G['out'], f"{G['name']}_cv_{i:05d}.png")
        im.save(fn)
        return fn
    return np.asarray(im)


def setup(run, name, a, gam, cp):
    """Everything a frame needs, in G."""
    if name == 'cl':
        g = np.load(os.path.join(run, 'cl_ext_grid.npz'))
        ca, cb = g['x'], g['z']
        pos, labels, npts = g['icl'], ['x/D', 'z/D'], len(g['icl'])
        ext = dict(bin=os.path.join(run, 'samp_cl_ext.bin'), iext=g['iext'],
                   recs=ext_records(run, 'cl', len(g['iext'])))
    else:
        pl = plane_setup(run, name)
        ca, cb = pl['A'][:, 0], pl['B'][0, :]
        pos, labels, npts, ext = pl['idx'], pl['labels'], pl['npts'], pl['ext']
    na, nb = len(ca), len(cb)
    wide = np.ptp(ca) / np.ptp(cb) > 3 or name == 'cl'
    vars_ = ['M', 'T'] if a.with_T else ['M']
    P = dict(ca=ca, cb=cb, vars=vars_, wide=wide, name=name, labels=labels,
             run=os.path.basename(os.path.abspath(run)))
    tpl, boxes, stamp_xy, fs = template(P, a)
    al = tpl[..., 3:4].astype(np.float32) / 255
    base = (255 * (1 - al) + tpl[..., :3] * al).astype(np.uint8)
    inside = np.zeros(tpl.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        inside[y0:y1, x0:x1] = True
    ov = np.flatnonzero(inside & (tpl[..., 3] > 0))
    fill = solid = line = None
    if name == 'cl':
        have = np.zeros(na * nb, bool)
        have[pos] = True
        have[ext['iext']] = True
        dist, (ii, jj) = distance_transform_edt(~have.reshape(na, nb), return_indices=True)
        m = (dist > 0) & (dist <= 3)
        fill = (np.flatnonzero(m), (ii * nb + jj)[m])
        Pl = plane_outline.outline(run) / D
        S = plane_outline.solid_polygon(Pl, ca.min(), ca.max(), cb.min() - 1.0)
        solid = [to_px(S, ca, cb, b) for b in boxes]
        line = [to_px(Pl, ca, cb, b) for b in boxes]
    font = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), 'fonts/ttf/DejaVuSansMono.ttf'),
                              int(round(fs * a.dpi / 72)))
    out = a.out or os.path.join(run, f'hist_samp_{name}')
    os.makedirs(out, exist_ok=True)
    G.clear()
    G.update(name=name, bin=os.path.join(run, f'samp_{name}.bin'), npts=npts, pos=pos, n=na * nb, ext=ext,
             gam=gam, R=cp * (gam - 1) / gam, vars=vars_, base=base, boxes=boxes,
             over=(ov, al.reshape(-1, 1)[ov], tpl[..., :3].reshape(-1, 3)[ov].astype(np.float32)),
             stamp_xy=stamp_xy, ss=a.ss, lw=max(1, int(round(a.lw * a.dpi * a.ss / 72))), fmt=a.fmt, out=out,
             font=font, fill=fill, solid=solid, line=line,
             range={'M': (0, a.vmax), 'T': (a.tmin, a.tmax)}, lut={'M': lut('viridis'), 'T': lut('coolwarm')},
             pmap=[pixel_map(ca, cb, b) for b in boxes])
    return out


def movie(run, name, a, gam, cp):
    t0 = time.time()
    out = setup(run, name, a, gam, cp)
    recs = records(run, name, G['npts'])[::a.every]
    jobs = list(enumerate(recs))
    if a.frames:
        jobs = [jobs[n] for n in a.frames]
    tag = 'mach_T' if a.with_T else 'mach'
    fn = os.path.join(out, f'{name}_{tag}.{a.fmt}')
    if a.fmt == 'webp':
        n, size = webp_stream(jobs, fn, a)
        print(f'{name}: {n} frames {size[0]}x{size[1]}, drawn and encoded in chunks of {a.chunk}: '
              f'{time.time() - t0:.0f} s -> {fn} ({os.path.getsize(fn) / 1e6:.1f} MB)', flush=True)
        return
    with Pool(a.np) as p:
        res = p.map(frame, jobs, chunksize=2)
    t1 = time.time()
    if a.fmt == 'png':
        print(f'{name}: wrote {len(res)} PNGs in {out} ({t1 - t0:.0f} s)', flush=True)
        return
    ims = [Image.fromarray(x) for x in res]
    del res
    pal = ims[len(ims) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    ims[0].save(fn, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
    print(f'{name}: {len(ims)} frames {ims[0].size[0]}x{ims[0].size[1]}, drawn {t1 - t0:.0f} s, '
          f'encoded {time.time() - t1:.0f} s -> {fn} ({os.path.getsize(fn) / 1e6:.1f} MB)', flush=True)


def webp_stream(jobs, fn, a):
    """Animated WebP written in chunks: the workers draw chunk c + 1 while chunk c is encoded, so at most two
    chunks of decoded frames are held (the encoder keeps only the compressed frames). Same encoder and settings
    as PIL's save_all (PIL.WebPImagePlugin._save_all, lossy, kmin 3, kmax 5, loop 0)."""
    from PIL import _webp
    chunks = [jobs[i:i + a.chunk] for i in range(0, len(jobs), a.chunk)]
    dur, ts, n, enc, size = int(1000 / a.fps), 0, 0, None, None
    with Pool(a.np) as p:
        nxt = p.map_async(frame, chunks[0], chunksize=2)
        for c in range(len(chunks)):
            res = nxt.get()
            if c + 1 < len(chunks):
                nxt = p.map_async(frame, chunks[c + 1], chunksize=2)
            for x in res:
                if enc is None:
                    size = (x.shape[1], x.shape[0])
                    enc = _webp.WebPAnimEncoder(size[0], size[1], 0, 0, False, 3, 5, False, False)
                enc.add(Image.fromarray(x).tobytes('raw', 'RGBX'), ts, size[0], size[1], 'RGBX', False,
                        a.quality, a.method)
                ts += dur
                n += 1
            del res
    enc.add(None, ts, 0, 0, '', False, a.quality, 0)
    data = enc.assemble('', '', '')
    if data is None:
        raise OSError(f'WebP encoder returned nothing for {fn}')
    with open(fn, 'wb') as f:
        f.write(data)
    return n, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', help='output folder (default RUN_DIR/hist_samp_<name>)')
    ap.add_argument('--with-T', action='store_true', help='temperature with the Mach number')
    ap.add_argument('--vmax', type=float, default=0.45)
    ap.add_argument('--tmin', type=float, default=190.0)
    ap.add_argument('--tmax', type=float, default=300.0)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--frames', type=int, nargs='*', help='only these frame numbers (after --every)')
    ap.add_argument('--np', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=64, help='WebP: frames drawn per chunk (memory ~ 2 chunks)')
    ap.add_argument('--fps', type=float, default=12)
    ap.add_argument('--dpi', type=float, default=200)
    ap.add_argument('--ss', type=int, default=3, help='supersampling factor')
    ap.add_argument('--lw', type=float, default=0.8, help='hole outline width (pt)')
    ap.add_argument('--fmt', choices=['webp', 'gif', 'png'], default='webp')
    ap.add_argument('--quality', type=int, default=95)
    ap.add_argument('--method', type=int, default=4, help='WebP effort 0-6')
    a = ap.parse_args()
    gam, cp, *_ = pf.deck_gas(a.run)
    for name in a.names:
        movie(a.run, name, a, gam, cp)


if __name__ == '__main__':
    main()
