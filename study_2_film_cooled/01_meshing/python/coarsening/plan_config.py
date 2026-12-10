"""Phase 7: print the resolved class table and totals for a config.

usage: python plan_config.py CONFIG.yaml
"""
import sys

from coarsen import config as C
from coarsen.session import Session


def report(sess, rows, dims, tot):
    print(f"{'id':>2} {'name':22s} {'type':7s} {'N_old':>5} {'N':>4} {'spec':42s} "
          f"{'L mm':>7} {'d_lo um':>8} {'d_hi um':>8} {'dmax mm':>7} {'grow':>5}")
    for r in rows.values():
        sp = r["spec"]
        sstr = sp["mode"] if sp["mode"] == "preserve" else \
            " ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in sp.items() if k != "mode")
        w = "*" if r["wall"] else " "
        if r["error"]:
            print(f"{r['id']:>2} {r['name']:22s} {r['type']:7s} {r['n_old']:>5} {r['N']:>4} "
                  f"{sstr:42s} ERROR {r['error']}")
            continue
        print(f"{r['id']:>2}{w}{r['name']:22s} {r['type']:7s} {r['n_old']:>5} {r['N']:>4} "
              f"{sstr:42s} {r['L']*1e3:7.2f} {r['d_lo']*1e6:8.1f} {r['d_hi']*1e6:8.1f} "
              f"{r['d_max']*1e3:7.3f} {r['growth']:5.2f}")
    print(f"\ntotals: {tot['points']:,} points, {tot['cells']:,} cells, "
          f"STAR-CCM+ ~{tot['mem'][0]:.0f}-{tot['mem'][1]:.0f} GB")
    big = sorted(dims.items(), key=lambda kv: -(kv[1][0]-1)*(kv[1][1]-1)*(kv[1][2]-1))
    print("blocks:", ", ".join(f"{z} {d[0]}x{d[1]}x{d[2]}" for z, d in big))


if __name__ == "__main__":
    s = Session(C.load(sys.argv[1]))
    report(s, *s.evaluate())
