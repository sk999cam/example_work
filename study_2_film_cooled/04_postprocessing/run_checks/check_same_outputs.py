#!/usr/bin/env python3
"""Check that a new script's outputs equal the old script's (speed_up_postprocessing.md: every
_p / _f / _pf script is checked this way before it is used).

usage: python3 check_same_outputs.py OLD_DIR NEW_DIR

Every file in OLD_DIR must be in NEW_DIR (and the other way round): .npz files array by array,
bit for bit (NaN equal to NaN, same dtype and shape); all other files (PNG, txt) byte for byte.
For a difference the largest |difference| relative to the largest |value| is printed.
"""
import os, sys

import numpy as np


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    old, new = sys.argv[1:]
    fo, fn = set(os.listdir(old)), set(os.listdir(new))
    ok = True
    for f in sorted(fo ^ fn):
        print(f'  [FAIL] {f}: only in {old if f in fo else new}')
        ok = False
    for f in sorted(fo & fn):
        po, pn = os.path.join(old, f), os.path.join(new, f)
        if f.endswith('.npz'):
            a, b = np.load(po), np.load(pn)
            bad = []
            for k in sorted(set(a.files) | set(b.files)):
                if k not in a.files or k not in b.files:
                    bad.append(f'{k} missing')
                    continue
                x, y = a[k], b[k]
                if x.dtype != y.dtype or x.shape != y.shape:
                    bad.append(f'{k} {x.dtype}{x.shape} vs {y.dtype}{y.shape}')
                elif not np.array_equal(x, y, equal_nan=x.dtype.kind in 'fc'):
                    d = np.nanmax(np.abs(x.astype(float) - y.astype(float)))
                    bad.append(f'{k} max diff {d / (np.nanmax(np.abs(x)) or 1):.1e} rel')
            ok &= not bad
            print(f'  [{"FAIL" if bad else "PASS"}] {f}: {len(a.files)} arrays ' +
                  ('bit-equal' if not bad else '; '.join(bad[:5])))
        else:
            same = open(po, 'rb').read() == open(pn, 'rb').read()
            ok &= same
            print(f'  [{"PASS" if same else "FAIL"}] {f}: ' + ('identical' if same else 'differs'))
    print('ALL SAME' if ok else 'DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
