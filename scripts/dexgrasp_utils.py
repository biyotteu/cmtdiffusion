"""
Shared utilities for DexGraspNet ↔ CMTDiffusion conversion / evaluation.

Includes:
  * YAML (``new_train_random100.yaml``-style) parser for held-out test objects.
  * Robust DexGraspNet path resolver for grasp .npy files and object meshes.
  * ``qpos`` (DexGraspNet grasp dict) → ShadowHand HandModel input tensor.
  * Object surface point sampling helpers.
  * Object-side contact-map computation (KD-tree based).

The DexGraspNet ``HandModel`` (``DexGraspNet/grasp_generation/utils/hand_model.py``)
is imported lazily so that environments without DexGraspNet installed can still
import this module for offline metric computation.
"""

from __future__ import annotations

import os
import sys
import json
import math
import importlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import yaml  # PyYAML – required for parsing the eval-object yaml.
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyYAML is required: `pip install pyyaml`. "
        "Used for parsing new_train_random100.yaml."
    ) from e


# ---------------------------------------------------------------------------
# YAML parsing
# ---------------------------------------------------------------------------

def parse_eval_yaml(yaml_path: str) -> Dict[str, List[float]]:
    """Parse the eval-object yaml file.

    Expected format::

        core/cellphone-9d021614c39c53dabee972a203aaf80:
        - 0.06
        sem/Bottle-799397068de1ae1c4587d6a85176d7a0:
        - 0.15
        core/bottle-a87fc2164d5bb73b9a6e43b878d5b335:
        - 0.1
        - 0.12

    Returns a mapping ``{yaml_key: [scale1, scale2, ...]}``.
    Yaml keys use ``/`` as the separator between source (``core``/``sem``) and
    object code; this matches the DexGraspNet ``meshdata/<source>/<cat>-<id>/``
    layout.
    """
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"eval yaml not found: {yaml_path}")
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected yaml structure in {yaml_path}")
    out: Dict[str, List[float]] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, (int, float)):
            out[k] = [float(v)]
        elif isinstance(v, list):
            out[k] = [float(x) for x in v]
        else:
            raise ValueError(f"Unexpected scale value for {k}: {v!r}")
    return out


def yaml_key_variants(yaml_key: str) -> List[str]:
    """Return likely DexGraspNet ``object_code`` variants of a yaml key.

    The yaml uses ``source/category-id``; different DexGraspNet snapshots
    flatten this to ``source-category-id`` or just ``category-id``.
    """
    variants: List[str] = []
    variants.append(yaml_key)                           # "core/cellphone-xxxx"
    variants.append(yaml_key.replace("/", "-"))         # "core-cellphone-xxxx"
    if "/" in yaml_key:
        _, tail = yaml_key.split("/", 1)
        variants.append(tail)                           # "cellphone-xxxx"
    # de-dup, preserve order
    seen: set = set()
    out: List[str] = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# DexGraspNet path resolution
# ---------------------------------------------------------------------------

GRASP_NPY_SUBDIRS = (
    os.path.join("data", "dexgraspnet"),
    os.path.join("data", "dataset"),
    os.path.join("data", "graspdata"),
    os.path.join("grasp_generation", "data", "dexgraspnet"),
    os.path.join("grasp_generation", "data", "dataset"),
    os.path.join("grasp_generation", "data", "graspdata"),
)

MESH_BASE_SUBDIRS = (
    os.path.join("data", "meshdata"),
    os.path.join("grasp_generation", "data", "meshdata"),
)

MESH_FILE_CANDIDATES = (
    os.path.join("coacd", "decomposed.obj"),
    os.path.join("coacd", "model.obj"),
    "mesh.obj",
    "model.obj",
    os.path.join("textured_objs", "merged.obj"),
)


def find_grasp_npy(dexgrasp_root: str, yaml_key: str) -> Optional[str]:
    """Find DexGraspNet grasp .npy for ``yaml_key`` under ``dexgrasp_root``."""
    for code in yaml_key_variants(yaml_key):
        for sd in GRASP_NPY_SUBDIRS:
            cand = os.path.join(dexgrasp_root, sd, f"{code}.npy")
            if os.path.exists(cand):
                return cand
    return None


def find_mesh(dexgrasp_root: str, yaml_key: str) -> Optional[str]:
    """Find object mesh path for ``yaml_key`` under ``dexgrasp_root``."""
    for code in yaml_key_variants(yaml_key):
        for base in MESH_BASE_SUBDIRS:
            for fname in MESH_FILE_CANDIDATES:
                cand = os.path.join(dexgrasp_root, base, code, fname)
                if os.path.exists(cand):
                    return cand
    return None


def list_all_grasp_object_codes(dexgrasp_root: str) -> List[str]:
    """Enumerate every DexGraspNet grasp file (object_code) under root.

    Searches every known grasp subdir and returns the union of stem names.
    """
    codes: set = set()
    for sd in GRASP_NPY_SUBDIRS:
        d = os.path.join(dexgrasp_root, sd)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".npy"):
                codes.add(f[:-4])
    return sorted(codes)


def object_code_to_yaml_key(object_code: str) -> str:
    """Best-effort inverse of yaml_key → object_code.

    The yaml uses ``source/category-id``; flat object codes are ``source-category-id``.
    Returns the yaml-style key when the source prefix can be detected, else
    the input unchanged.
    """
    for src in ("core", "sem", "ddg", "mujoco", "shapenet", "ycb", "contactdb"):
        prefix = f"{src}-"
        if object_code.startswith(prefix):
            return f"{src}/{object_code[len(prefix):]}"
    return object_code


# ---------------------------------------------------------------------------
# DexGraspNet HandModel loader (lazy)
# ---------------------------------------------------------------------------

def add_dexgrasp_to_syspath(dexgrasp_root: str) -> None:
    """Add ``DexGraspNet/grasp_generation`` to ``sys.path`` so its utilities
    can be imported. Idempotent."""
    gg = os.path.join(dexgrasp_root, "grasp_generation")
    if not os.path.isdir(gg):
        return
    if gg not in sys.path:
        sys.path.insert(0, gg)


def load_hand_model(
    dexgrasp_root: str,
    device: str = "cuda",
    n_surface_points: int = 4096,
    mjcf_path: Optional[str] = None,
    mesh_path: Optional[str] = None,
    contact_points_path: Optional[str] = None,
    penetration_points_path: Optional[str] = None,
):
    """Load DexGraspNet's ShadowHand ``HandModel``.

    Default asset paths follow the upstream DexGraspNet repo layout::

        grasp_generation/mjcf/shadow_hand_wrist_free.xml
        mjcf/meshes/
        mjcf/contact_points.json
        mjcf/penetration_points.json
    """
    add_dexgrasp_to_syspath(dexgrasp_root)
    try:
        hm_mod = importlib.import_module("utils.hand_model")
    except ImportError as e:
        raise ImportError(
            "Could not import DexGraspNet's HandModel. Make sure "
            f"{dexgrasp_root}/grasp_generation/utils/hand_model.py exists."
        ) from e
    HandModel = hm_mod.HandModel

    gg = os.path.join(dexgrasp_root, "grasp_generation")
    mjcf_path = mjcf_path or os.path.join(gg, "mjcf", "shadow_hand_wrist_free.xml")
    mesh_path = mesh_path or os.path.join(gg, "mjcf", "meshes")
    contact_points_path = contact_points_path or os.path.join(gg, "mjcf", "contact_points.json")
    penetration_points_path = penetration_points_path or os.path.join(
        gg, "mjcf", "penetration_points.json"
    )

    for p in (mjcf_path, mesh_path, contact_points_path, penetration_points_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required ShadowHand asset missing: {p}\n"
                "Edit DEXGRASPNET_ROOT or pass explicit asset paths."
            )

    hand_model = HandModel(
        mjcf_path=mjcf_path,
        mesh_path=mesh_path,
        contact_points_path=contact_points_path,
        penetration_points_path=penetration_points_path,
        n_surface_points=n_surface_points,
        device=device,
    )
    return hand_model


# ---------------------------------------------------------------------------
# qpos → hand_pose tensor
# ---------------------------------------------------------------------------

ROT_KEYS = ("WRJRx", "WRJRy", "WRJRz")
TRANS_KEYS = ("WRJTx", "WRJTy", "WRJTz")


def _euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Extrinsic XYZ Euler → rotation matrix.

    Equivalent to ``transforms3d.euler.euler2mat(rx, ry, rz, axes='sxyz')``
    (the convention used by DexGraspNet's ``visualize_result.py``).
    """
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx  # extrinsic XYZ = R_z * R_y * R_x


def matrix_to_rot6d(mat: np.ndarray) -> np.ndarray:
    """Convert (3,3) rotation matrix → 6D continuous representation used
    by DexGraspNet's HandModel: ``mat[:, :2].T.ravel()``."""
    return mat[:, :2].T.reshape(-1).astype(np.float32)


def qpos_to_hand_pose(
    qpos: Dict[str, float],
    joint_names: Sequence[str],
) -> np.ndarray:
    """Convert a DexGraspNet ``qpos`` dict into the (3+6+n_dofs,) hand-pose
    tensor expected by ``HandModel.set_parameters``.

    ``joint_names`` should be ``hand_model.joint_names`` (ordered list of
    ShadowHand DoF names like ``robot0:FFJ3``).
    """
    trans = np.array([qpos[k] for k in TRANS_KEYS], dtype=np.float32)
    rot_mat = _euler_xyz_to_matrix(*[qpos[k] for k in ROT_KEYS])
    rot6d = matrix_to_rot6d(rot_mat)
    joints = np.array([float(qpos[name]) for name in joint_names], dtype=np.float32)
    return np.concatenate([trans, rot6d, joints], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Object mesh sampling + contact map
# ---------------------------------------------------------------------------

def sample_object_surface(
    mesh_path: str,
    scale: float,
    npoints: int = 2048,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample ``npoints`` points + face-normal vectors from ``mesh_path``,
    after applying ``scale`` (DexGraspNet convention)."""
    import trimesh
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    if hasattr(mesh, "dump"):
        # CoACD decomposed.obj loads as a Scene with multiple convex pieces.
        mesh = mesh.dump(concatenate=True) if hasattr(mesh, "geometry") else mesh
    mesh = mesh.copy()
    mesh.apply_scale(float(scale))
    rng = np.random.default_rng(seed)
    if seed is not None:
        # Trimesh uses numpy global RNG for sample_surface – seed it.
        np.random.seed(seed)
    points, face_idx = mesh.sample(npoints, return_index=True) if hasattr(mesh, "sample") \
        else __import__("trimesh").sample.sample_surface(mesh, npoints)
    normals = mesh.face_normals[face_idx]
    return points.astype(np.float32), normals.astype(np.float32)


def compute_object_contact_map(
    object_points: np.ndarray,
    hand_points: np.ndarray,
    threshold_mm: float = 2.0,
    unit: str = "m",
    soft_sigma_mm: Optional[float] = None,
) -> np.ndarray:
    """Object-side contact map.

    For each object point ``p_i``, find the nearest hand surface point and
    threshold the distance. If ``soft_sigma_mm`` is provided, returns
    ``exp(-d_mm / sigma)`` instead of a binary mask.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(hand_points.astype(np.float32))
    dists, _ = tree.query(object_points, k=1)
    if unit == "m":
        d_mm = dists * 1000.0
    elif unit == "mm":
        d_mm = dists
    else:
        raise ValueError(f"Unsupported unit: {unit}")
    if soft_sigma_mm is None:
        return (d_mm <= threshold_mm).astype(np.float32)
    return np.exp(-d_mm / float(soft_sigma_mm)).astype(np.float32)


def contact_coverage(
    hand_points: np.ndarray,
    object_surface_points: np.ndarray,
    thresholds_mm: Sequence[float] = (2.0, 5.0, 10.0),
    unit: str = "m",
) -> Dict[str, float]:
    """Hand-side contact coverage @ thresholds.

    For each hand surface point, find its nearest distance to the (densely
    sampled) object surface; coverage@τ is the percentage of hand points whose
    nearest distance ≤ τ mm.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(object_surface_points.astype(np.float32))
    dists, _ = tree.query(hand_points, k=1)
    if unit == "m":
        d_mm = dists * 1000.0
    elif unit == "mm":
        d_mm = dists
    else:
        raise ValueError(f"Unsupported unit: {unit}")
    out: Dict[str, float] = {
        "mean_dist_mm": float(d_mm.mean()),
        "median_dist_mm": float(np.median(d_mm)),
        "min_dist_mm": float(d_mm.min()),
        "max_dist_mm": float(d_mm.max()),
        "n_hand_points": int(hand_points.shape[0]),
    }
    for t in thresholds_mm:
        out[f"coverage@{int(t)}mm"] = float((d_mm <= t).mean() * 100.0)
    return out


__all__ = [
    "parse_eval_yaml",
    "yaml_key_variants",
    "find_grasp_npy",
    "find_mesh",
    "list_all_grasp_object_codes",
    "object_code_to_yaml_key",
    "load_hand_model",
    "qpos_to_hand_pose",
    "matrix_to_rot6d",
    "sample_object_surface",
    "compute_object_contact_map",
    "contact_coverage",
    "TRANS_KEYS",
    "ROT_KEYS",
]
