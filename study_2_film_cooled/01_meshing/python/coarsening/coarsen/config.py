"""Coarsening config: YAML file -> per-class (N_new, distribution spec).

Schema (see configs/*.yaml):
  source:   CGNS path, relative to the config file
  order:    linear | cubic
  wall_d1:  {family: first spacing in m}
  wall_default: distribution for wall classes, e.g. {kind: tanh1}
  f:        coarsening factor per class type {plate, fs_k, hole_xs, hole_ax}
  classes:  {"zone:dir[:a-b]": {N: .., mode: preserve|respecify, kind: .., ...}}
  scale:    optional refinement factor applied last to every class,
            N -> round((N - 1) * scale) + 1; cells scale as scale^3. For grid
            families. Override end spacings (d0/d1) are divided by scale too,
            except those listed in the override's `fixed: [d0]`; wall-derived
            spacings (wall_d1) never scale. `fixed: [N]` takes the override's N
            as the final point count (not scaled), e.g. to set a count for load
            balance.
  length:   per-class override key (with `kind`): resample only the first
            `length` m of the class from its lo end, dropping the rest. Used
            to shorten the metering hole; never scaled.

A class is named by any one of its member segments ("hole-core:k:599-898",
"hole-LE:j"), so the config does not depend on class numbering. Unset
fields fall back to the type factor f and, for wall classes, to the wall
default with d0 = wall_d1 of the wall's family at the wall end.
"""
import os

import yaml

TYPES = ("plate", "fs_k", "hole_xs", "hole_ax")


def seg_key(seg):
    return f"{seg.zone}:{'ijk'[seg.d]}:{seg.a}-{seg.b}"


def class_type(cl):
    kinds = {(m.seg.zone.startswith("hole-"), m.seg.d) for m in cl.members}
    if (False, 2) in kinds:
        return "fs_k"
    if (True, 2) in kinds:
        return "hole_ax"
    if any(h for h, _ in kinds):
        return "hole_xs"
    return "plate"


def find_class(cls, name):
    parts = name.split(":")
    zone, d = parts[0], "ijk".index(parts[1])
    rng = tuple(int(x) for x in parts[2].split("-")) if len(parts) > 2 else None
    hits = [c for c in cls for m in c.members
            if m.seg.zone == zone and m.seg.d == d
            and (rng is None or (m.seg.a, m.seg.b) == rng)]
    if len({c.id for c in hits}) != 1:
        raise ValueError(f"class name {name!r} matches {len({c.id for c in hits})} classes; "
                         "give the k-range, e.g. hole-core:k:400-599")
    return hits[0]


def load(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def save(cfg, path):
    out = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(path, "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False, default_flow_style=None, width=100)


def source_path(cfg):
    return os.path.normpath(os.path.join(cfg["_dir"], cfg["source"]))


def resolve(cfg, cls):
    """{class id: (N_new, spec)} and {class id: config name used}."""
    over = {find_class(cls, name).id: (name, dict(v or {}))
            for name, v in (cfg.get("classes") or {}).items()}
    out, names = {}, {}
    for c in cls:
        name, ov = over.get(c.id, (seg_key(c.members[0].seg), {}))
        names[c.id] = name
        f = float(cfg["f"][class_type(c)])
        N = int(ov.pop("N", max(3, round((c.n - 1) / f) + 1)))
        fixed = ov.pop("fixed", [])
        if cfg.get("scale", 1.0) != 1.0 and "N" not in fixed:
            N = max(3, round((N - 1) * float(cfg["scale"])) + 1)
        if ov:
            spec = {"mode": "respecify", **ov} if "kind" in ov else {"mode": "preserve", **ov}
            for k in ("d0", "d1"):
                if k in spec and k not in fixed:
                    spec[k] = spec[k] / float(cfg.get("scale", 1.0))
        elif c.wall:
            spec = {"mode": "respecify", **cfg.get("wall_default", {"kind": "tanh1"})}
            d1 = {e: min(cfg["wall_d1"][f] for f in fams) for e, fams in c.wall.items()}
            if len(d1) == 2:
                spec.update(kind="tanh2", d0=d1["lo"], d1=d1["hi"])
            else:
                (end, d), = d1.items()
                spec.update(d0=d, end=end)
        else:
            spec = {"mode": "preserve"}
        out[c.id] = (N, spec)
    return out, names


def new_dims(zones, cls, bp, counts):
    """{zone: (ni, nj, nk)} for class counts {class id: N_new}."""
    where = {(m.seg.zone, m.seg.d, m.seg.a): c.id for c in cls for m in c.members}
    dims = {}
    for zn in zones:
        dims[zn] = tuple(1 + sum(counts[where[(zn, d, a)]] - 1 for a in bp[zn][d][:-1])
                         for d in range(3))
    return dims


def totals(dims):
    pts = sum(a * b * c for a, b, c in dims.values())
    cells = sum((a - 1) * (b - 1) * (c - 1) for a, b, c in dims.values())
    return pts, cells
