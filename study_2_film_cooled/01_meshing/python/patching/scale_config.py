#!/usr/bin/env python3
"""Scale the rans_50M_Lm25b config to another size of the same family.

    python3 scale_config.py SCALE OUT.yaml [--name NAME]

rans_50M_Lm25b (scale 1.72) fixes some counts and end spacings in absolute terms (for the 5-node
CSD3 balance and the interface fixes, meshing/patching/log.md). At another scale S they are
rescaled by r = S / 1.72 so the mesh stays the same family:
  - fixed counts N:            (N - 1) * r + 1, still fixed (re-tune with tune_balance.py);
  - fixed end spacings d0/d1:   / r, still fixed;
  - wall spacings (22 um hole wall at the collar and O-block wall ends, 40 um plate in the
    diffuser) are not scaled;
  - the metering cut `length` (L_m = 2.5D) is geometry and is not scaled;
  - unfixed N, d0, d1 are scaled by the tool itself (`scale`).
"""
import argparse, os, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'coarsning', 'configs', 'rans_50M_Lm25b.yaml')
WALL = {2.2e-5, 4.0e-5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scale', type=float)
    ap.add_argument('out')
    ap.add_argument('--name')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(SRC))
    s0 = float(cfg['scale'])
    r = a.scale / s0
    for name, ov in cfg['classes'].items():
        fixed = ov.get('fixed', [])
        if 'N' in fixed:
            ov['N'] = int(round((ov['N'] - 1) * r)) + 1
        for k in ('d0', 'd1'):
            if k in fixed and ov[k] not in WALL:
                ov[k] = float(f'{ov[k] / r:.4g}')
    cfg['scale'] = a.scale
    src = os.path.relpath(os.path.join(os.path.dirname(SRC), cfg['source']), os.path.dirname(os.path.abspath(a.out)))
    cfg['source'] = src
    name = a.name or os.path.splitext(os.path.basename(a.out))[0]
    head = (f'# {name}: rans_50M_Lm25b scaled to scale {a.scale} (r = {r:.4f} against 1.72) by\n'
            f'# meshing/patching/python/scale_config.py. Same family: L_m 2.5D metering, collar clustered to\n'
            f'# 22 um, interface fixes (graded ends), then patch_band.py on col-dom-5/6. Fixed counts and\n'
            f'# end spacings rescaled by r; wall spacings and the metering length unchanged.\n')
    with open(a.out, 'w') as fh:
        fh.write(head)
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=None, width=110)
    print(f'wrote {a.out} (r = {r:.4f})')


if __name__ == '__main__':
    main()
