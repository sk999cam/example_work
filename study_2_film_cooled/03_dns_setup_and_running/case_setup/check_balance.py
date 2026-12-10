"""Load balance of the make_dns_case.py decomposition for a range of node counts, without writing a deck.

usage: python3 check_balance.py MESH.cgns [--cores-per-node 76] [--nodes 2 3 4 5 6 8] [--ranks-tol 0.1]
Reads the mesh as make_dns_case.py does, then runs its decompose() for each target (nodes x cores),
accepting rank counts in [target*(1-tol), target]. Prints ranks, nodes used, efficiency
(mean/max points per rank), the max points per rank and the per-class split.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_dns_case as M

ap = argparse.ArgumentParser()
ap.add_argument('mesh')
ap.add_argument('--cores-per-node', type=int, default=76)
ap.add_argument('--nodes', type=int, nargs='+', default=[2, 3, 4, 5, 6, 8])
ap.add_argument('--ranks-tol', type=float, default=0.1)
ap.add_argument('--min-pts', type=int, default=12)
a = ap.parse_args()

orig = M.decompose


def sweep(blocks, cls, ktip, nk_hole, lo, hi, min_pts, buf_pts, seed=1):
    total = sum(d['ni'] * d['nj'] * d['nk'] for d in blocks.values())
    print(f'mesh {os.path.basename(a.mesh)}: {total:,} points, ktip {ktip}, hole nk {nk_hole}, {len(cls)} classes')
    print(f'{"nodes":>5} {"target":>6} {"ranks":>6} {"eff":>6} {"max pts/rank":>13} {"mean":>10}  ntip nkh_hole')
    for n in a.nodes:
        t = n * a.cores_per_node
        try:
            d = orig(blocks, cls, ktip, nk_hole, int(t * (1 - a.ranks_tol)), t, a.min_pts, buf_pts, seed)
        except SystemExit as e:
            print(f'{n:5d} {t:6d}   none ({e})')
            continue
        print(f'{n:5d} {t:6d} {d["ranks"]:6d} {d["efficiency"]:6.3f} {d["max_load"]:13,d} {d["mean_load"]:10,.0f}  '
              f'{d["ntip"]:4d} {d["nkh"]:4d}')
    sys.exit(0)


M.decompose = sweep
import tempfile
sys.argv = ['make_dns_case.py', a.mesh, tempfile.mkdtemp(prefix='balance_'), '--ranks', '76']   # nothing is written before decompose
M.main()
