#!/usr/bin/env python3
"""
Build a CMTDiffusion-compatible dataset from DexGraspNet.

For every grasp ``(object_code, scale, qpos)`` in DexGraspNet:
  1. Sample N points on the (scaled) object surface and their normals.
  2. Run ShadowHand FK from ``qpos`` to get hand surface points.
  3. Compute the object-side contact map via nearest-neighbor distance.
  4. Save a ``three_info.pkl`` with the same field layout as the upstream
     CMTDiffusion ``dataset.py`` expects (plus DexGraspNet-specific bookkeeping
     fields for evaluation).

Object-instance level split:
  * The 100 yaml objects (``--test_yaml``) become the **test/eval** split.
    Only their grasps with scales matching the yaml are exported.
  * Every other DexGraspNet object becomes **train**.
  * No grasp instance overlaps between splits (object held-out).

Output layout::

    {out_root}/
        index.json                     # global index of every saved sample
        train/
            {object_code}/{scale_label}/{grasp_idx:06d}/three_info.pkl
        test/
            {object_code}/{scale_label}/{grasp_idx:06d}/three_info.pkl

Run::

    python scripts/build_dexgrasp_cmtdiff_dataset.py \
        --dexgrasp_root /path/to/DexGraspNet \
        --test_yaml    /path/to/new_train_random100.yaml \
        --out_root     /path/to/dexgrasp_cmtdiff \
        --npoints      2048 \
        --threshold_mm 2.0

By default the script processes EVERY grasp it finds. Use ``--max_grasps_per_obj``
to subsample, or ``--test_only`` / ``--train_only`` to restrict.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Allow ``python scripts/...`` from repo root.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.dexgrasp_utils import (  # noqa: E402
    parse_eval_yaml,
    yaml_key_variants,
    find_grasp_npy,
    find_mesh,
    list_all_grasp_object_codes,
    object_code_to_yaml_key,
    load_hand_model,
    qpos_to_hand_pose,
    sample_object_surface,
    compute_object_contact_map,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def scale_label(scale: float) -> str:
    """Stable string label for a scale value (avoids float precision in path)."""
    return f"s{int(round(float(scale) * 1000)):04d}"  # 0.06 -> "s0060"


def load_grasps(npy_path: str) -> List[dict]:
    """DexGraspNet grasp .npy → list[dict] with 'scale','qpos'."""
    arr = np.load(npy_path, allow_pickle=True)
    if isinstance(arr, np.ndarray):
        arr = arr.tolist()
    if not isinstance(arr, list):
        raise ValueError(f"Unexpected grasp file format in {npy_path}")
    return arr


def grasp_matches_scale(grasp: dict, allowed_scales: Optional[List[float]],
                        atol: float = 1e-3) -> bool:
    if allowed_scales is None:
        return True
    s = float(grasp["scale"])
    for a in allowed_scales:
        if abs(s - float(a)) <= atol:
            return True
    return False


def make_three_info(
    obj_verts: np.ndarray,
    obj_vn: np.ndarray,
    contact_map: np.ndarray,
    data_split: str,
    object_code: str,
    scale: float,
    grasp_idx: int,
    qpos: dict,
    hand_pose_tensor: np.ndarray,
    hand_points: np.ndarray,
    intent: int = 1,
) -> dict:
    """Build the per-grasp pkl payload.

    Required CMTDiffusion fields (consumed by ``dataset.py``):
        obj_verts, obj_vn, contact_map, data_split, intent

    Extra DexGraspNet fields (consumed by ``scripts/eval_dexgrasp.py``):
        obj_id, re_match_id, scale, qpos, hand_pose, hand_points
    """
    re_match_id = f"dexgrasp/{object_code}/{scale_label(scale)}/{grasp_idx:06d}"
    return {
        # ----- CMTDiffusion-required -----
        "obj_verts": obj_verts.astype(np.float32),
        "obj_vn": obj_vn.astype(np.float32),
        "contact_map": contact_map.astype(np.float32),
        "data_split": data_split,
        "intent": int(intent),
        # ----- bookkeeping -----
        "obj_id": object_code,
        "re_match_id": re_match_id,
        "scale": float(scale),
        "grasp_idx": int(grasp_idx),
        # ----- ShadowHand ground truth (eval only; not used by training) -----
        "qpos": {k: float(v) for k, v in qpos.items()},
        "hand_pose": np.asarray(hand_pose_tensor, dtype=np.float32),
        "hand_points": hand_points.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Main per-object processing
# ---------------------------------------------------------------------------

def process_object(
    object_code: str,
    grasp_npy: str,
    mesh_path: str,
    out_dir: str,
    data_split: str,
    hand_model,
    npoints: int,
    threshold_mm: float,
    soft_sigma_mm: Optional[float],
    allowed_scales: Optional[List[float]],
    max_grasps_per_obj: Optional[int],
    seed_base: int,
) -> Tuple[int, int]:
    """Process every (or subsampled) grasp for one object_code.

    Returns ``(n_saved, n_total)``.
    """
    import torch
    grasps = load_grasps(grasp_npy)
    if not grasps:
        return 0, 0

    # Optional subsample.
    if max_grasps_per_obj is not None and len(grasps) > max_grasps_per_obj:
        rng = np.random.default_rng(seed_base)
        idx = rng.choice(len(grasps), size=max_grasps_per_obj, replace=False)
        grasps = [grasps[i] for i in sorted(idx.tolist())]

    n_saved = 0
    n_total = len(grasps)
    joint_names = list(hand_model.joint_names)

    for gi, g in enumerate(grasps):
        if not grasp_matches_scale(g, allowed_scales):
            continue
        scale = float(g["scale"])
        qpos = g["qpos"]

        # 1) Object surface sample (deterministic per (code, gi))
        seed = (seed_base + gi) & 0xFFFFFFFF
        try:
            obj_points, obj_normals = sample_object_surface(
                mesh_path=mesh_path, scale=scale, npoints=npoints, seed=int(seed)
            )
        except Exception as e:
            print(f"  [skip] mesh sample failed for {object_code}#{gi}: {e}")
            continue

        # 2) ShadowHand FK
        try:
            hand_pose_np = qpos_to_hand_pose(qpos, joint_names)
            hand_pose_tensor = torch.from_numpy(hand_pose_np).unsqueeze(0).to(
                hand_model.device
            )
            hand_model.set_parameters(hand_pose_tensor)
            hand_points = (
                hand_model.get_surface_points()[0].detach().cpu().numpy().astype(np.float32)
            )
        except Exception as e:
            print(f"  [skip] FK failed for {object_code}#{gi}: {e}")
            continue

        # 3) Object-side contact map
        contact_map = compute_object_contact_map(
            object_points=obj_points,
            hand_points=hand_points,
            threshold_mm=threshold_mm,
            unit="m",
            soft_sigma_mm=soft_sigma_mm,
        )

        # 4) Save pkl
        info = make_three_info(
            obj_verts=obj_points,
            obj_vn=obj_normals,
            contact_map=contact_map,
            data_split=data_split,
            object_code=object_code,
            scale=scale,
            grasp_idx=gi,
            qpos=qpos,
            hand_pose_tensor=hand_pose_np,
            hand_points=hand_points,
            intent=1,
        )
        sample_dir = os.path.join(out_dir, object_code, scale_label(scale), f"{gi:06d}")
        os.makedirs(sample_dir, exist_ok=True)
        out_pkl = os.path.join(sample_dir, "three_info.pkl")
        with open(out_pkl, "wb") as f:
            pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)
        n_saved += 1

    return n_saved, n_total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dexgrasp_root", required=True,
                        help="DexGraspNet repo root (contains data/ or grasp_generation/data/).")
    parser.add_argument("--test_yaml", required=True,
                        help="YAML listing the 100 held-out test (object_code → [scales]).")
    parser.add_argument("--out_root", required=True,
                        help="Where to write {train,test}/<obj>/<scale>/<grasp>/three_info.pkl.")
    parser.add_argument("--npoints", type=int, default=2048,
                        help="Object surface points per grasp (CMTDiffusion default = 2048).")
    parser.add_argument("--threshold_mm", type=float, default=2.0,
                        help="Binary contact threshold in mm.")
    parser.add_argument("--soft_sigma_mm", type=float, default=None,
                        help="If given, output a soft contact map exp(-d_mm/sigma) instead of binary.")
    parser.add_argument("--n_surface_points", type=int, default=4096,
                        help="HandModel.n_surface_points (ShadowHand sampled points).")
    parser.add_argument("--max_grasps_per_obj", type=int, default=None,
                        help="Optional subsample cap per object_code.")
    parser.add_argument("--max_train_objects", type=int, default=None,
                        help="Optional cap on number of train object_codes (debug).")
    parser.add_argument("--test_only", action="store_true",
                        help="Only export the 100 yaml objects (skip train).")
    parser.add_argument("--train_only", action="store_true",
                        help="Only export train objects (skip the yaml/test ones).")
    parser.add_argument("--device", default="cuda",
                        help="Torch device for HandModel FK (cuda/cpu).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.test_only and args.train_only:
        raise SystemExit("--test_only and --train_only are mutually exclusive.")

    print(f"[build] DexGraspNet root  : {args.dexgrasp_root}")
    print(f"[build] Test yaml         : {args.test_yaml}")
    print(f"[build] Out root          : {args.out_root}")
    print(f"[build] npoints           : {args.npoints}")
    print(f"[build] contact threshold : {args.threshold_mm} mm "
          f"({'soft sigma=' + str(args.soft_sigma_mm) + 'mm' if args.soft_sigma_mm else 'binary'})")

    eval_map = parse_eval_yaml(args.test_yaml)
    print(f"[build] eval objects in yaml: {len(eval_map)}")

    # Map yaml keys → resolved (object_code_used_in_npy, mesh_path, allowed_scales)
    test_targets: List[Tuple[str, str, str, List[float]]] = []
    missing_in_yaml: List[str] = []
    for k, scales in eval_map.items():
        npy = find_grasp_npy(args.dexgrasp_root, k)
        mesh = find_mesh(args.dexgrasp_root, k)
        if npy is None or mesh is None:
            missing_in_yaml.append(k)
            continue
        # Use the yaml-key form for the on-disk object_code (stable for evaluation).
        object_code = k.replace("/", "-")
        test_targets.append((object_code, k, npy, mesh, scales))
    if missing_in_yaml:
        print(f"[build] WARNING: missing grasp/mesh for {len(missing_in_yaml)} yaml entries")
        for k in missing_in_yaml[:10]:
            print(f"        - {k}")
        if len(missing_in_yaml) > 10:
            print(f"        ... and {len(missing_in_yaml) - 10} more")

    # Train targets = every other DexGraspNet object_code on disk.
    test_yaml_codes = {k.replace("/", "-") for k in eval_map.keys()}
    test_yaml_keys = set(eval_map.keys())
    train_targets: List[Tuple[str, str, str, str, Optional[List[float]]]] = []
    if not args.test_only:
        all_codes = list_all_grasp_object_codes(args.dexgrasp_root)
        if not all_codes:
            print("[build] WARNING: no grasp .npy files found under dexgrasp_root.")
        for code in all_codes:
            yaml_key = object_code_to_yaml_key(code)
            if code in test_yaml_codes or yaml_key in test_yaml_keys:
                continue  # held out
            npy = find_grasp_npy(args.dexgrasp_root, yaml_key)
            mesh = find_mesh(args.dexgrasp_root, yaml_key)
            if npy is None or mesh is None:
                # try the flat object_code itself
                npy = npy or find_grasp_npy(args.dexgrasp_root, code)
                mesh = mesh or find_mesh(args.dexgrasp_root, code)
            if npy is None or mesh is None:
                continue
            train_targets.append((code, yaml_key, npy, mesh, None))
        if args.max_train_objects is not None:
            train_targets = train_targets[: args.max_train_objects]
    print(f"[build] resolved train objects: {len(train_targets)}")
    print(f"[build] resolved test  objects: {len(test_targets)}")

    # Load HandModel once.
    print("[build] loading DexGraspNet HandModel...")
    hand_model = load_hand_model(
        dexgrasp_root=args.dexgrasp_root,
        device=args.device,
        n_surface_points=args.n_surface_points,
    )

    # ----- run -----
    os.makedirs(args.out_root, exist_ok=True)
    index: Dict[str, List[str]] = {"train": [], "test": []}
    t0 = time.time()

    def _run(targets, split):
        out_dir = os.path.join(args.out_root, split)
        os.makedirs(out_dir, exist_ok=True)
        total_saved, total_seen = 0, 0
        for i, item in enumerate(targets):
            object_code, yaml_key, npy, mesh, allowed_scales = item
            saved, total = process_object(
                object_code=object_code,
                grasp_npy=npy,
                mesh_path=mesh,
                out_dir=out_dir,
                data_split=split,
                hand_model=hand_model,
                npoints=args.npoints,
                threshold_mm=args.threshold_mm,
                soft_sigma_mm=args.soft_sigma_mm,
                allowed_scales=allowed_scales,
                max_grasps_per_obj=args.max_grasps_per_obj,
                seed_base=args.seed + i * 10007,
            )
            total_saved += saved
            total_seen += total
            if saved > 0:
                index[split].append(object_code)
            if (i + 1) % 25 == 0 or i == len(targets) - 1:
                el = time.time() - t0
                print(f"  [{split} {i+1}/{len(targets)}] {object_code}: "
                      f"saved {saved}/{total} grasps  (cum {total_saved}, {el:.1f}s)")
        print(f"[build] {split}: saved {total_saved} grasps from {len(targets)} objects.")
        return total_saved

    train_n = 0 if args.test_only else _run(train_targets, "train")
    test_n = 0 if args.train_only else _run(test_targets, "test")

    # ----- index -----
    index_path = os.path.join(args.out_root, "index.json")
    with open(index_path, "w") as f:
        json.dump(
            {
                "train_objects": sorted(set(index["train"])),
                "test_objects": sorted(set(index["test"])),
                "yaml": os.path.abspath(args.test_yaml),
                "dexgrasp_root": os.path.abspath(args.dexgrasp_root),
                "npoints": args.npoints,
                "threshold_mm": args.threshold_mm,
                "soft_sigma_mm": args.soft_sigma_mm,
                "n_surface_points": args.n_surface_points,
                "n_train_grasps": train_n,
                "n_test_grasps": test_n,
            },
            f,
            indent=2,
        )
    print(f"[build] index written to {index_path}")
    print(f"[build] DONE. train grasps={train_n}, test grasps={test_n}, "
          f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
