#!/usr/bin/env python3
"""
End-to-end evaluation of CMTDiffusion-DexGraspNet on the held-out 100 objects.

Pipeline per test sample:

  1. CMTDiffusion contact-map diffusion sampling   (timed, CUDA-synced)
  2. ShadowHand pose recovery (200-step Adam)      (timed, CUDA-synced)
  3. Hand surface points via DexGraspNet HandModel
  4. Object surface densely re-sampled from the original mesh (200k pts)
  5. Contact coverage @ 2/5/10 mm  =  fraction of hand surface points whose
     nearest distance to object surface ≤ τ mm

Outputs:

  --out_csv               (per-sample metrics)
  --out_summary_csv       (aggregate over all samples)
  --save_npz_dir          (per-sample npz: hand_points, qpos, contact_map_pred)

Usage::

    python scripts/eval_dexgrasp.py \
        --config         configs/CMTDIFF_DEXGRASP.json \
        --model_path     exps/cmtdiff_dexgrasp/checkpoints/pointnet_ckpt_best.pkl \
        --dexgrasp_root  /path/to/DexGraspNet \
        --eval_yaml      /path/to/new_train_random100.yaml \
        --out_csv        exps/cmtdiff_dexgrasp/eval/per_sample.csv \
        --out_summary_csv exps/cmtdiff_dexgrasp/eval/summary.csv \
        --save_npz_dir   exps/cmtdiff_dexgrasp/eval/npz/

Hand-pose recovery mode:

    --recover_mode predicted   (default; main paper number)
    --recover_mode gt_qpos     (debug / sanity check; not for paper table)

The DDIM/DDPM sampling switch follows the upstream eval.py: if ``--step < T``
we run ``sampling_hybrid`` (DDPM warm-up + DDIM tail).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from torch.utils.data import DataLoader

from utils.util import calc_diffusion_hyperparams, set_seed, split_data
from utils.json_reader import restore_string_to_list_in_a_dict
from models.diffusion import sampling, sampling_hybrid
from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
from dataset import build_dataset

from scripts.dexgrasp_utils import (
    parse_eval_yaml,
    find_mesh,
    sample_object_surface,
    contact_coverage,
    load_hand_model,
)
from scripts.recover_handpose import HandPoseRecoverer, RecoveryConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cuda_sync(device: str) -> None:
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True,
                        help="Path to CMTDIFF_DEXGRASP json config.")
    parser.add_argument("--model_path", required=True,
                        help="Path to pointnet_ckpt_best.pkl (CMTDiffusion checkpoint).")
    parser.add_argument("--dexgrasp_root", required=True,
                        help="DexGraspNet root (used for HandModel + dense object sampling).")
    parser.add_argument("--eval_yaml", required=True,
                        help="The same yaml passed to the dataset builder (held-out 100 objects).")

    parser.add_argument("--out_csv", required=True, help="Per-sample metrics CSV.")
    parser.add_argument("--out_summary_csv", required=True, help="Aggregate metrics CSV.")
    parser.add_argument("--save_npz_dir", default=None,
                        help="If set, save predicted contact map + hand points per sample.")

    parser.add_argument("--recover_mode", default="predicted",
                        choices=["predicted", "gt_qpos"],
                        help="predicted = paper main; gt_qpos = debug only.")
    parser.add_argument("--n_recover_steps", type=int, default=200)
    parser.add_argument("--recover_lr", type=float, default=1e-2)

    parser.add_argument("--n_obj_dense_points", type=int, default=200000,
                        help="Dense object surface sample for hand-side coverage.")
    parser.add_argument("--coverage_thresholds_mm", type=str, default="2,5,10")

    parser.add_argument("--step", type=int, default=None,
                        help="Override sampling step from config (DDIM if < T).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Cap number of test samples processed (debug).")
    parser.add_argument("--warmup", type=int, default=2,
                        help="Warm-up batches before timing kicks in (CUDA timing best practice).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_hand_model_lite", action="store_true",
                        help="Use DexGraspNet's pytorch3d-free hand_model_lite for FK/recovery.")

    args = parser.parse_args()
    set_seed(args.seed)

    # ---- config ----
    with open(args.config) as f:
        config = restore_string_to_list_in_a_dict(json.loads(f.read()))
    diffusion_config = config["diffusion_config"]
    pointnet_config = config["pointnet_config"]
    test_config = config["test_config"]
    dataset_config = config["dataset_config"]
    diffusion_hyperparams = calc_diffusion_hyperparams(**diffusion_config)
    T = diffusion_config["T"]
    sampling_step = args.step if args.step is not None else test_config.get("step", T)

    # ---- dataset ----
    dataset_name = config.get("dataset_name", "CMTDIFF_DEXGRASP")
    use_language = pointnet_config["include_language_feature"]
    test_set = build_dataset(
        name=dataset_name,
        data_dir=dataset_config["data_dir"],
        categories=dataset_config.get("obj_lst"),
        mode="testval",
        use_language=use_language,
    )
    eval_batch_size = dataset_config.get("eval_batch_size", 8)
    testloader = DataLoader(
        test_set, batch_size=eval_batch_size, shuffle=False,
        drop_last=False, num_workers=dataset_config.get("num_workers", 2),
    )

    # ---- network ----
    net = PointNet2CloudCondition(pointnet_config).to(args.device)
    net.eval()
    print(f"[eval] loading checkpoint {args.model_path}")
    ckpt = torch.load(args.model_path, map_location="cpu")
    state = ckpt["model_state_dict"]
    try:
        net.load_state_dict(state)
    except RuntimeError:
        state = {k[7:]: v for k, v in state.items()}    # strip "module."
        net.load_state_dict(state)

    # ---- HandModel + recoverer ----
    print(f"[eval] loading DexGraspNet HandModel "
          f"({'LITE — pytorch3d-free' if args.use_hand_model_lite else 'full'})...")
    hand_model = load_hand_model(
        args.dexgrasp_root, device=args.device,
        use_lite=args.use_hand_model_lite,
    )
    rec_cfg = RecoveryConfig(
        n_steps=args.n_recover_steps,
        lr=args.recover_lr,
        seed=args.seed,
    )
    recoverer = HandPoseRecoverer(hand_model, rec_cfg)

    # ---- yaml mesh map (for dense object sampling) ----
    eval_map = parse_eval_yaml(args.eval_yaml)
    mesh_lookup: Dict[str, str] = {}
    for k in eval_map.keys():
        m = find_mesh(args.dexgrasp_root, k)
        if m is None:
            print(f"[eval] WARNING: mesh not found for {k}")
            continue
        # store under both forms
        mesh_lookup[k] = m
        mesh_lookup[k.replace("/", "-")] = m

    coverage_thresholds = tuple(
        float(x.strip()) for x in args.coverage_thresholds_mm.split(",") if x.strip()
    )

    # ---- output prep ----
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_summary_csv) or ".", exist_ok=True)
    if args.save_npz_dir:
        os.makedirs(args.save_npz_dir, exist_ok=True)

    fieldnames = [
        "sample_idx", "object_code", "scale", "grasp_idx", "re_match_id",
        "map_generation_time_per_object_sec",
        "grasp_recovery_time_per_object_sec",
        "total_time_per_object_sec",
        "n_recover_steps",
        "recover_mode",
        "n_hand_points",
        "mean_dist_mm", "median_dist_mm", "min_dist_mm", "max_dist_mm",
    ]
    for t in coverage_thresholds:
        fieldnames.append(f"coverage@{int(t)}mm")

    # ---- warmup ----
    print(f"[eval] {len(testloader)} batches, batch_size={eval_batch_size}")
    if args.warmup > 0:
        print(f"[eval] CUDA warm-up: {args.warmup} batches")
        with torch.no_grad():
            warmup_iter = iter(testloader)
            for _ in range(args.warmup):
                try:
                    data = next(warmup_iter)
                except StopIteration:
                    break
                gt, t_cond, o_cond, label, caption = split_data(data)
                B, N, _ = gt.shape
                net.reset_cond_features()
                if sampling_step < T:
                    sampling_hybrid(
                        net=net, size=(B, N, 1),
                        diffusion_hyperparams=diffusion_hyperparams,
                        print_every_n_steps=10**9,
                        label=label, template_condition=t_cond,
                        object_condition=o_cond, language_condition=caption,
                        return_middle=False, switch_step=500, ddim_steps=sampling_step,
                    )
                else:
                    sampling(
                        net=net, size=(B, N, 1),
                        diffusion_hyperparams=diffusion_hyperparams,
                        print_every_n_steps=10**9,
                        label=label, template_condition=t_cond,
                        object_condition=o_cond, language_condition=caption,
                        return_middle=False,
                    )
        cuda_sync(args.device)

    # ---- main eval loop ----
    sample_counter = 0
    rows: List[dict] = []
    t_global0 = time.perf_counter()
    with open(args.out_csv, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        for b_idx, data in enumerate(testloader):
            if args.max_samples is not None and sample_counter >= args.max_samples:
                break

            with torch.no_grad():
                gt, template_condition, object_condition, label, caption = split_data(data)
                B, N, _ = gt.shape
                net.reset_cond_features()

                cuda_sync(args.device)
                t0 = time.perf_counter()
                if sampling_step < T:
                    pred_contact, _, _, _ = sampling_hybrid(
                        net=net, size=(B, N, 1),
                        diffusion_hyperparams=diffusion_hyperparams,
                        print_every_n_steps=10**9,
                        label=label, template_condition=template_condition,
                        object_condition=object_condition, language_condition=caption,
                        return_middle=False, switch_step=500, ddim_steps=sampling_step,
                    )
                else:
                    pred_contact, _, _, _ = sampling(
                        net=net, size=(B, N, 1),
                        diffusion_hyperparams=diffusion_hyperparams,
                        print_every_n_steps=10**9,
                        label=label, template_condition=template_condition,
                        object_condition=object_condition, language_condition=caption,
                        return_middle=False,
                    )
                cuda_sync(args.device)
                t1 = time.perf_counter()
                map_time_total = t1 - t0
                # CMTDiffusion sampling outputs the value in [obj_xyz | contact] last channel space.
                # ``pred_contact`` is shape (B, N, 1) – per-point contact prediction.
                pred_contact_np = pred_contact.detach().cpu().numpy().reshape(B, N)
                obj_pts_np = object_condition[:, :, :3].detach().cpu().numpy()
                obj_vn_np = data["obj_vn"].cpu().numpy() if "obj_vn" in data else None

            # Per-sample recovery + coverage
            object_codes = data["object_code"]
            scales = data["scale"].cpu().numpy() if torch.is_tensor(data["scale"]) else data["scale"]
            grasp_ids = data["grasp_idx"].cpu().numpy() if torch.is_tensor(data["grasp_idx"]) else data["grasp_idx"]
            re_match_ids = data["re_match_id"]

            for i in range(B):
                if args.max_samples is not None and sample_counter >= args.max_samples:
                    break

                obj_code = str(object_codes[i])
                scale = float(scales[i])
                grasp_idx = int(grasp_ids[i])
                re_match_id = str(re_match_ids[i])
                pcm = pred_contact_np[i]                       # (N,)
                opts = obj_pts_np[i]                           # (N, 3)
                ons = obj_vn_np[i] if obj_vn_np is not None else None

                # GT qpos (load directly from the saved pkl for accuracy)
                pkl_path = str(data["pkl_path"][i])
                try:
                    import pickle as _pkl
                    with open(pkl_path, "rb") as f:
                        info = _pkl.load(f)
                    gt_qpos = info.get("qpos")
                    gt_hand_pose = info.get("hand_pose")
                except Exception:
                    gt_qpos = None
                    gt_hand_pose = None

                cuda_sync(args.device)
                tA = time.perf_counter()
                if args.recover_mode == "predicted":
                    res = recoverer.recover(
                        obj_points=opts,
                        contact_map=pcm,
                        obj_normals=ons,
                        gt_hand_pose=gt_hand_pose,
                    )
                else:
                    if gt_qpos is None:
                        print(f"[eval] sample {sample_counter}: missing GT qpos; skipping")
                        continue
                    res = recoverer.from_gt_qpos(gt_qpos)
                cuda_sync(args.device)
                tB = time.perf_counter()
                recovery_time = tB - tA
                hand_points = res["hand_points"]               # (Ns, 3)

                # Dense object surface sample for hand-side coverage
                mesh_path = (
                    mesh_lookup.get(obj_code)
                    or mesh_lookup.get(obj_code.replace("-", "/", 1))
                )
                if mesh_path is None:
                    # try yaml-key variant
                    for k in eval_map.keys():
                        if k.replace("/", "-") == obj_code:
                            mesh_path = mesh_lookup.get(k)
                            break
                if mesh_path is None:
                    print(f"[eval] sample {sample_counter}: mesh not found for {obj_code}; "
                          "using sparse object_condition points for coverage")
                    obj_dense = opts
                else:
                    obj_dense, _ = sample_object_surface(
                        mesh_path=mesh_path, scale=scale,
                        npoints=args.n_obj_dense_points, seed=args.seed,
                    )

                cov = contact_coverage(
                    hand_points=hand_points,
                    object_surface_points=obj_dense,
                    thresholds_mm=coverage_thresholds,
                    unit="m",
                )

                map_time_per_obj = map_time_total / max(B, 1)
                total_time_per_obj = map_time_per_obj + recovery_time

                row = {
                    "sample_idx": sample_counter,
                    "object_code": obj_code,
                    "scale": scale,
                    "grasp_idx": grasp_idx,
                    "re_match_id": re_match_id,
                    "map_generation_time_per_object_sec": map_time_per_obj,
                    "grasp_recovery_time_per_object_sec": recovery_time,
                    "total_time_per_object_sec": total_time_per_obj,
                    "n_recover_steps": (args.n_recover_steps
                                        if args.recover_mode == "predicted" else 0),
                    "recover_mode": args.recover_mode,
                    "n_hand_points": cov["n_hand_points"],
                    "mean_dist_mm": cov["mean_dist_mm"],
                    "median_dist_mm": cov["median_dist_mm"],
                    "min_dist_mm": cov["min_dist_mm"],
                    "max_dist_mm": cov["max_dist_mm"],
                }
                for t in coverage_thresholds:
                    row[f"coverage@{int(t)}mm"] = cov[f"coverage@{int(t)}mm"]
                writer.writerow(row)
                fcsv.flush()
                rows.append(row)

                if args.save_npz_dir:
                    np.savez_compressed(
                        os.path.join(args.save_npz_dir, f"sample_{sample_counter:06d}.npz"),
                        object_code=obj_code, scale=scale, grasp_idx=grasp_idx,
                        re_match_id=re_match_id,
                        contact_map_pred=pcm,
                        object_points=opts,
                        hand_points=hand_points,
                        hand_pose=res["hand_pose"],
                        recover_mode=args.recover_mode,
                    )

                if (sample_counter + 1) % 10 == 0:
                    el = time.perf_counter() - t_global0
                    print(f"[eval] {sample_counter+1} samples done | "
                          f"map {map_time_per_obj:.3f}s | "
                          f"recover {recovery_time:.3f}s | "
                          f"cov@2 {row['coverage@2mm']:.2f}% | "
                          f"cov@5 {row['coverage@5mm']:.2f}% | "
                          f"cov@10 {row['coverage@10mm']:.2f}% | "
                          f"elapsed {el:.1f}s")
                sample_counter += 1

    # ---- summary ----
    print(f"[eval] processed {sample_counter} samples")
    if not rows:
        print("[eval] WARNING: no rows; nothing to summarize.")
        return

    def _agg(key: str):
        vals = [r[key] for r in rows if r[key] is not None and not np.isnan(r[key])]
        if not vals:
            return {"mean": float("nan"), "std": float("nan"),
                    "p50": float("nan"), "p90": float("nan")}
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)),
                "p50": percentile(vals, 50), "p90": percentile(vals, 90)}

    summary_keys = [
        "map_generation_time_per_object_sec",
        "grasp_recovery_time_per_object_sec",
        "total_time_per_object_sec",
        "mean_dist_mm", "median_dist_mm",
    ] + [f"coverage@{int(t)}mm" for t in coverage_thresholds]

    summary_rows = [{"metric": k, **_agg(k)} for k in summary_keys]
    with open(args.out_summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "p50", "p90"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[eval] per-sample CSV : {args.out_csv}")
    print(f"[eval] summary CSV    : {args.out_summary_csv}")
    print("[eval] === SUMMARY ===")
    for r in summary_rows:
        print(f"  {r['metric']:42s}  mean={r['mean']:.4f}  std={r['std']:.4f}  "
              f"p50={r['p50']:.4f}  p90={r['p90']:.4f}")


if __name__ == "__main__":
    main()
