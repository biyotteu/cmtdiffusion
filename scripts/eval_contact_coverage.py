#!/usr/bin/env python3
"""
Standalone contact-coverage evaluator.

Computes the paper metric **contact coverage @ 2/5/10 mm** for a single
``hand_points → object_mesh`` pair, or for a directory of saved per-sample
.npz files produced by ``scripts/eval_dexgrasp.py``.

The metric is hand-side: for every hand surface point find its nearest
distance to the (densely sampled) object surface, then report the fraction of
hand points whose distance ≤ τ mm.

Modes:

  Single pair::

      python scripts/eval_contact_coverage.py single \\
          --hand_points  outputs/sample_000001_hand_points.npy \\
          --object_mesh  /path/to/DexGraspNet/data/meshdata/CODE/coacd/decomposed.obj \\
          --object_scale 0.08 --unit m --out coverage.csv

  Batch (npz dir from eval_dexgrasp.py)::

      python scripts/eval_contact_coverage.py batch \\
          --npz_dir       exps/cmtdiff_dexgrasp/eval/npz/ \\
          --dexgrasp_root /path/to/DexGraspNet \\
          --eval_yaml     /path/to/new_train_random100.yaml \\
          --out           exps/cmtdiff_dexgrasp/eval/coverage_batch.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.dexgrasp_utils import (
    parse_eval_yaml,
    find_mesh,
    sample_object_surface,
    contact_coverage,
)


def _load_points(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path, allow_pickle=True)
        return np.asarray(arr).reshape(-1, 3)
    if ext == ".npz":
        data = np.load(path, allow_pickle=True)
        for k in ("hand_points", "points", "verts", "vertices"):
            if k in data.files:
                return np.asarray(data[k]).reshape(-1, 3)
        raise KeyError(f"No valid point key in {path}")
    raise ValueError(f"Unsupported point file: {path}")


def cmd_single(args) -> None:
    hand = _load_points(args.hand_points)
    obj_dense, _ = sample_object_surface(
        mesh_path=args.object_mesh,
        scale=args.object_scale,
        npoints=args.n_obj_points,
        seed=args.seed,
    )
    cov = contact_coverage(
        hand_points=hand,
        object_surface_points=obj_dense,
        thresholds_mm=tuple(float(x) for x in args.thresholds_mm.split(",")),
        unit=args.unit,
    )
    rows = [{"path": args.hand_points, **cov}]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for k, v in cov.items():
        print(f"  {k:24s} = {v}")


def cmd_batch(args) -> None:
    eval_map = parse_eval_yaml(args.eval_yaml)
    mesh_lookup = {}
    for k in eval_map.keys():
        m = find_mesh(args.dexgrasp_root, k)
        if m is None:
            continue
        mesh_lookup[k] = m
        mesh_lookup[k.replace("/", "-")] = m

    thresholds = tuple(float(x) for x in args.thresholds_mm.split(","))
    rows: List[dict] = []
    npz_files = sorted(
        os.path.join(args.npz_dir, f) for f in os.listdir(args.npz_dir) if f.endswith(".npz")
    )
    print(f"[batch] {len(npz_files)} npz files found in {args.npz_dir}")
    for i, p in enumerate(npz_files):
        d = np.load(p, allow_pickle=True)
        hand = np.asarray(d["hand_points"]).reshape(-1, 3)
        obj_code = str(d["object_code"]) if "object_code" in d.files else "?"
        scale = float(d["scale"]) if "scale" in d.files else 1.0
        mesh_path = mesh_lookup.get(obj_code) or mesh_lookup.get(obj_code.replace("-", "/", 1))
        if mesh_path is None:
            for k in eval_map.keys():
                if k.replace("/", "-") == obj_code:
                    mesh_path = mesh_lookup.get(k); break
        if mesh_path is None:
            print(f"  [{i}] {obj_code}: mesh not found, skipping")
            continue
        obj_dense, _ = sample_object_surface(
            mesh_path=mesh_path, scale=scale,
            npoints=args.n_obj_points, seed=args.seed,
        )
        cov = contact_coverage(
            hand_points=hand,
            object_surface_points=obj_dense,
            thresholds_mm=thresholds,
            unit=args.unit,
        )
        row = {"npz": os.path.basename(p), "object_code": obj_code, "scale": scale, **cov}
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(npz_files)}] cov@2={cov['coverage@2mm']:.2f}% "
                  f"cov@5={cov['coverage@5mm']:.2f}% cov@10={cov['coverage@10mm']:.2f}%")

    if not rows:
        print("[batch] no rows produced.")
        return
    fields = list(rows[0].keys())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    # aggregate
    arr = {k: np.array([r[k] for r in rows if isinstance(r[k], (int, float))], dtype=np.float64)
           for k in (f"coverage@{int(t)}mm" for t in thresholds)}
    arr["mean_dist_mm"] = np.array([r["mean_dist_mm"] for r in rows], dtype=np.float64)
    print("[batch] === SUMMARY ===")
    for k, v in arr.items():
        print(f"  {k:24s} mean={v.mean():.4f}  std={v.std():.4f}  "
              f"p50={np.percentile(v,50):.4f}  p90={np.percentile(v,90):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("single")
    s.add_argument("--hand_points", required=True)
    s.add_argument("--object_mesh", required=True)
    s.add_argument("--object_scale", type=float, default=1.0)
    s.add_argument("--unit", choices=["m", "mm"], default="m")
    s.add_argument("--n_obj_points", type=int, default=200000)
    s.add_argument("--thresholds_mm", default="2,5,10")
    s.add_argument("--out", default="coverage.csv")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_single)

    b = sub.add_parser("batch")
    b.add_argument("--npz_dir", required=True)
    b.add_argument("--dexgrasp_root", required=True)
    b.add_argument("--eval_yaml", required=True)
    b.add_argument("--unit", choices=["m", "mm"], default="m")
    b.add_argument("--n_obj_points", type=int, default=200000)
    b.add_argument("--thresholds_mm", default="2,5,10")
    b.add_argument("--out", default="coverage_batch.csv")
    b.add_argument("--seed", type=int, default=42)
    b.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
