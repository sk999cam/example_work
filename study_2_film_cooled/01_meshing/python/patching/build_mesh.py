#!/usr/bin/env python3
"""Build one DNS mesh of the Lm25b family, end to end, from its directory.

    python3 build_mesh.py MESH_DIR [--tank /mnt/Tank/DNS/meshes] [--ref rans_50M_Lm25b.cgns]
                          [--from STEP]

MESH_DIR (e.g. meshing/patching/rans_100M_Lm25b/) holds NAME.yaml, NAME = the directory name.
Steps (logs in MESH_DIR/logs/, big files on --tank, symlinked into meshing/coarsning/data/):
  1 produce   coarsening tool -> NAME_prepatch.cgns (refuses to write on any interface mismatch
              or invalid cell; re-reads and verifies the file)
  2 patch     patch_band.py col-dom-5:col-dom-2, col-dom-6:col-dom-4 -> NAME.cgns
  3 checks    run_checks.py (interfaces bit-identical, wall spacing, quality, negative cells)
  4 jumps     iface_jump.py: every interface spacing jump must be <= 1.5
  5 geometry  metering cut: reservoir face against the reference mesh (same L_m = 2.5D);
              inlet face size (njin x nk, sets the inflow box)
  6 compare   compare_meshes.py against the reference: per-block stats (smallest edge -> dt),
              figures in MESH_DIR/compare/
A summary goes to MESH_DIR/build_summary.json and the end of logs/build.log.
"""
import argparse, json, os, shutil, subprocess, sys, time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COARSE = os.path.normpath(os.path.join(HERE, '..', '..', 'coarsning'))
STEPS = ['produce', 'patch', 'checks', 'jumps', 'geometry', 'compare']
D = 7.75e-3


def run(cmd, log, cwd=None):
    print(f'\n$ {" ".join(cmd)}', flush=True)
    with open(log, 'w') as fh:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line)
            fh.flush()
        p.wait()
    print(f'  -> {log} (exit {p.returncode})', flush=True)
    if p.returncode:
        sys.exit(f'step failed: {" ".join(cmd)}')


def link(target, name):
    """meshing/coarsning/data/NAME -> target on Tank (the coarsening tool writes into data/)."""
    l = os.path.join(COARSE, 'data', name)
    if os.path.islink(l) or os.path.exists(l):
        if os.path.realpath(l) != os.path.realpath(target):
            sys.exit(f'{l} exists and does not point at {target}')
    else:
        os.symlink(target, l)
    return l


def settle(target, name):
    """produce_mesh.py writes data/NAME.tmp and renames it over data/NAME, which replaces the
    symlink with the file: move the file to the target on Tank and link it again."""
    l = os.path.join(COARSE, 'data', name)
    if os.path.isfile(l) and not os.path.islink(l):
        shutil.move(l, target)
        os.symlink(target, l)
        print(f'moved {l} -> {target}, linked', flush=True)


def family_points(path, fam):
    f = h5py.File(path, 'r')
    from_cgns = []
    sys.path.insert(0, os.path.join(COARSE, 'python'))
    from coarsen.cgnsio import read_topology
    for zn, z in read_topology(path).items():
        for b in z.bcs:
            if b.family == fam:
                sl = tuple(slice(min(b.lo[e], b.hi[e]) - 1, max(b.lo[e], b.hi[e])) for e in (2, 1, 0))
                P = np.stack([f[f'Base/{zn}/GridCoordinates/Coordinate{c}/ data'][sl] for c in 'XYZ'], -1)
                from_cgns.append(P.reshape(-1, 3))
    return np.concatenate(from_cgns)


def inlet_face(path):
    sys.path.insert(0, os.path.join(COARSE, 'python'))
    from coarsen.cgnsio import read_topology
    out = {}
    for zn, z in read_topology(path).items():
        for b in z.bcs:
            if b.family == 'inlet':
                n = [abs(b.hi[e] - b.lo[e]) + 1 for e in range(3)]
                out[zn] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mesh_dir')
    ap.add_argument('--tank', default='/mnt/Tank/DNS/meshes')
    ap.add_argument('--ref', default='/mnt/Tank/DNS/meshes/rans_50M_Lm25b.cgns')
    ap.add_argument('--from', dest='start', default='produce', choices=STEPS)
    a = ap.parse_args()
    mdir = os.path.abspath(a.mesh_dir)
    name = os.path.basename(mdir.rstrip('/'))
    cfg = os.path.join(mdir, f'{name}.yaml')
    logs = os.path.join(mdir, 'logs')
    os.makedirs(logs, exist_ok=True)
    pre = os.path.join(a.tank, f'{name}_prepatch.cgns')
    fin = os.path.join(a.tank, f'{name}.cgns')
    py = sys.executable
    todo = STEPS[STEPS.index(a.start):]
    summ_path = os.path.join(mdir, 'build_summary.json')
    summ = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    summ.update(name=name, config=cfg, prepatch=pre, mesh=fin, ref=a.ref)
    t0 = time.time()

    if 'produce' in todo:
        link(pre, f'{name}_prepatch.cgns')
        run([py, 'produce_mesh.py', cfg, '--tag', f'{name}_prepatch'],
            os.path.join(logs, 'produce.log'), cwd=os.path.join(COARSE, 'python'))
        settle(pre, f'{name}_prepatch.cgns')
    if 'patch' in todo:
        run([py, os.path.join(HERE, 'patch_band.py'), pre, fin,
             '--block', 'col-dom-5:col-dom-2', '--block', 'col-dom-6:col-dom-4'],
            os.path.join(logs, 'patch.log'))
        link(fin, f'{name}.cgns')
    if 'checks' in todo:
        run([py, 'run_checks.py', fin, '--tag', name], os.path.join(logs, 'checks.log'),
            cwd=os.path.join(COARSE, 'python'))
        txt = open(os.path.join(logs, 'checks.log')).read()
        summ['interfaces'] = next(l for l in txt.splitlines() if l.startswith('interface match'))
        summ['negative_cells'] = int(next(l for l in txt.splitlines()
                                          if l.startswith('negative/zero')).split()[-1])
    if 'jumps' in todo:
        js = os.path.join(mdir, 'jumps.json')
        run([py, os.path.join(HERE, 'iface_jump.py'), fin, '--json', js, '--top', '60'],
            os.path.join(logs, 'jumps.log'))
        J = json.load(open(js))
        w = max(J, key=lambda r: r['ratio'])
        summ['worst_jump'] = dict(ratio=w['ratio'], a=w['a'], b=w['b'], at_xyzD=w['at_xyzD'])
        summ['jumps_above_1p5'] = sum(r['ratio'] > 1.5 for r in J)
    if 'geometry' in todo:
        geo = {}
        for fam in ('reservoir_inlet',):
            Pn, Pr = family_points(fin, fam), family_points(a.ref, fam)
            geo[fam] = dict(centroid_new_D=(Pn.mean(0) / D).round(5).tolist(),
                            centroid_ref_D=(Pr.mean(0) / D).round(5).tolist(),
                            z_range_new_D=[float(Pn[:, 2].min() / D), float(Pn[:, 2].max() / D)],
                            z_range_ref_D=[float(Pr[:, 2].min() / D), float(Pr[:, 2].max() / D)],
                            max_z_diff_um=float(abs(Pn[:, 2].mean() - Pr[:, 2].mean()) * 1e6))
        geo['inlet_faces'] = inlet_face(fin)
        summ['geometry'] = geo
        print(json.dumps(geo, indent=1))
    if 'compare' in todo:
        run([py, os.path.join(HERE, 'compare_meshes.py'), a.ref, fin, os.path.join(mdir, 'compare'),
             '--labels', os.path.splitext(os.path.basename(a.ref))[0], name],
            os.path.join(logs, 'compare.log'))
        S = json.load(open(os.path.join(mdir, 'compare', 'stats.json')))
        mins = {zn: min(r['new'][f'min_edge_{d}'] for d in 'ijk') for zn, r in S.items()}
        zmin = min(mins, key=mins.get)
        summ['min_edge_um'] = dict(value=mins[zmin] * 1e6, block=zmin)

    summ['build_s'] = summ.get('build_s', 0) + time.time() - t0
    json.dump(summ, open(summ_path, 'w'), indent=1)
    ok = summ.get('negative_cells', 0) == 0 and summ.get('jumps_above_1p5', 0) == 0
    msg = json.dumps(summ, indent=1) + f'\nRESULT: {"PASS" if ok else "CHECK"}\n'
    print(msg)
    open(os.path.join(logs, 'build.log'), 'a').write(msg)


if __name__ == '__main__':
    main()
