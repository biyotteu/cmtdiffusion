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
    use_lite: bool = False,
):
    """Load DexGraspNet's ShadowHand ``HandModel``.

    Default asset paths follow the upstream DexGraspNet repo layout::

        grasp_generation/mjcf/shadow_hand_wrist_free.xml
        mjcf/meshes/
        mjcf/contact_points.json
        mjcf/penetration_points.json

    When ``use_lite=True``, falls back to ``utils.hand_model_lite`` (the
    pytorch3d-free variant DexGraspNet ships for visualization). Lite mode
    keeps ``set_parameters`` / ``get_surface_points`` / ``joint_names`` so the
    rest of the pipeline (FK, contact-map building, recovery) works unchanged.
    Some helpers like ``self_penetration()`` may be missing on lite — the
    HandPoseRecoverer falls back gracefully (zero self-pen loss).
    """
    add_dexgrasp_to_syspath(dexgrasp_root)

    gg = os.path.join(dexgrasp_root, "grasp_generation")
    mjcf_path = mjcf_path or os.path.join(gg, "mjcf", "shadow_hand_wrist_free.xml")
    mesh_path = mesh_path or os.path.join(gg, "mjcf", "meshes")
    contact_points_path = contact_points_path or os.path.join(gg, "mjcf", "contact_points.json")
    penetration_points_path = penetration_points_path or os.path.join(
        gg, "mjcf", "penetration_points.json"
    )

    if use_lite:
        return _load_hand_model_lite(
            dexgrasp_root=dexgrasp_root,
            device=device,
            n_surface_points=n_surface_points,
            mjcf_path=mjcf_path,
            mesh_path=mesh_path,
            contact_points_path=contact_points_path,
            penetration_points_path=penetration_points_path,
        )

    try:
        hm_mod = importlib.import_module("utils.hand_model")
    except ImportError as e:
        raise ImportError(
            "Could not import DexGraspNet's HandModel. Make sure "
            f"{dexgrasp_root}/grasp_generation/utils/hand_model.py exists.\n"
            "Tip: pytorch3d/CUDA dependency hell? Pass use_lite=True or "
            "the --use_hand_model_lite flag to skip pytorch3d entirely."
        ) from e
    HandModel = hm_mod.HandModel

    for p in (mjcf_path, mesh_path, contact_points_path, penetration_points_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required ShadowHand asset missing: {p}\n"
                "Edit DEXGRASPNET_ROOT or pass explicit asset paths."
            )

    # MJCF parser resolves <mesh file="./mjcf/..."/> relative to cwd,
    # so construct from cwd = grasp_generation/.
    gg_abs = os.path.abspath(gg)

    def _rel(p: str) -> str:
        try:
            return os.path.relpath(os.path.abspath(p), gg_abs)
        except ValueError:
            return os.path.abspath(p)

    with _Chdir(gg_abs):
        hand_model = HandModel(
            mjcf_path=_rel(mjcf_path),
            mesh_path=_rel(mesh_path),
            contact_points_path=_rel(contact_points_path),
            penetration_points_path=_rel(penetration_points_path),
            n_surface_points=n_surface_points,
            device=device,
        )
    return hand_model


class _Chdir:
    """Context manager that temporarily changes the working directory.

    DexGraspNet's MJCF (``shadow_hand_wrist_free.xml``) uses paths like
    ``./mjcf/meshes/...`` for its ``<mesh file="..."/>`` elements, which the
    pytorch_kinematics MJCF parser resolves relative to **cwd** rather than to
    the MJCF file's own directory. Constructing the HandModel from cwd =
    ``grasp_generation/`` is therefore required.
    """
    def __init__(self, new_dir):
        self.new_dir = new_dir
        self.old_dir = None
    def __enter__(self):
        self.old_dir = os.getcwd()
        os.chdir(self.new_dir)
    def __exit__(self, exc_type, exc, tb):
        os.chdir(self.old_dir)


def _load_hand_model_lite(
    dexgrasp_root: str,
    device: str,
    n_surface_points: int,
    mjcf_path: str,
    mesh_path: str,
    contact_points_path: str,
    penetration_points_path: str,
):
    """Load DexGraspNet's pytorch3d-free ``HandModelMJCFLite``.

    DexGraspNet's ``hand_model_lite.py`` ships a class typically named
    ``HandModelMJCFLite`` (some forks use ``HandModelLite`` / ``HandModel``).
    We try them in order and keep the first that constructs successfully.

    The constructor is run inside a temporary chdir to ``grasp_generation/``
    so the MJCF parser resolves ``./mjcf/meshes/*.obj`` correctly. Paths
    passed in are converted to relative form (relative to ``grasp_generation``)
    when possible, otherwise left absolute.
    """
    try:
        hml_mod = importlib.import_module("utils.hand_model_lite")
    except ImportError as e:
        raise ImportError(
            f"Could not import {dexgrasp_root}/grasp_generation/utils/hand_model_lite.py. "
            "Confirm the file exists in your DexGraspNet checkout."
        ) from e

    # Required assets (lite version still wants mjcf + meshes).
    for p in (mjcf_path, mesh_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required ShadowHand asset missing: {p}\n"
                "Edit DEXGRASPNET_ROOT or pass explicit asset paths."
            )

    gg_abs = os.path.abspath(os.path.join(dexgrasp_root, "grasp_generation"))

    def _rel_or_abs(p: str) -> str:
        ap = os.path.abspath(p)
        try:
            return os.path.relpath(ap, gg_abs)
        except ValueError:
            return ap

    mjcf_rel = _rel_or_abs(mjcf_path)
    mesh_rel = _rel_or_abs(mesh_path)
    contact_rel = _rel_or_abs(contact_points_path)
    pen_rel = _rel_or_abs(penetration_points_path)

    candidates = ("HandModelMJCFLite", "HandModelLite", "HandModel")
    last_err = None
    with _Chdir(gg_abs):
        for cls_name in candidates:
            cls = getattr(hml_mod, cls_name, None)
            if cls is None:
                continue
            # Try the most common ctor signatures, in order of likelihood.
            for kwargs in (
                dict(mjcf_path=mjcf_rel, mesh_path=mesh_rel,
                     n_surface_points=n_surface_points, device=device),
                dict(mjcf_path=mjcf_rel, mesh_path=mesh_rel,
                     contact_points_path=contact_rel,
                     penetration_points_path=pen_rel,
                     n_surface_points=n_surface_points, device=device),
                dict(mjcf_path=mjcf_rel, mesh_path=mesh_rel, device=device),
            ):
                try:
                    return cls(**kwargs)
                except TypeError as e:
                    last_err = e
                    continue
                except FileNotFoundError as e:
                    last_err = e
                    continue
    raise ImportError(
        "Found utils.hand_model_lite but no compatible class/ctor. "
        f"Tried classes: {candidates}. Last error: {last_err!r}\n"
        f"Inspect {dexgrasp_root}/grasp_generation/utils/hand_model_lite.py and "
        "pass mjcf_path/mesh_path explicitly if needed."
    )


# ---------------------------------------------------------------------------
# Joint-name discovery (full HandModel vs HandModelMJCFLite)
# ---------------------------------------------------------------------------

def get_joint_names(hand_model) -> List[str]:
    """Return the ordered list of ShadowHand DoF names for ``hand_model``.

    DexGraspNet's full ``HandModel`` exposes ``joint_names`` directly, while
    ``HandModelMJCFLite`` keeps them on the underlying pytorch_kinematics
    ``chain`` object.  This helper hides the difference.
    """
    # 1) Full HandModel
    names = getattr(hand_model, "joint_names", None)
    if names:
        return list(names)
    # 2) Lite: typo / alternate attributes some forks ship
    for attr in ("joints_names", "joint_names_lite", "dof_names"):
        names = getattr(hand_model, attr, None)
        if names:
            return list(names)
    # 3) Lite: pytorch_kinematics chain
    chain = getattr(hand_model, "chain", None) or getattr(hand_model, "robot", None)
    if chain is not None:
        for getter in (
            "get_joint_parameter_names",
            "get_joint_names",
            "joint_parameter_names",
        ):
            attr = getattr(chain, getter, None)
            if attr is None:
                continue
            try:
                names = attr() if callable(attr) else attr
            except TypeError:
                continue
            if names:
                # Some chain APIs return joint *parameter* names — including
                # fixed joints. Filter only DoFs starting with the ShadowHand
                # ``robot0:`` namespace if present; otherwise keep all.
                names = list(names)
                dof_like = [n for n in names if n.startswith("robot0:")]
                return dof_like if dof_like else names
    raise AttributeError(
        "Could not extract joint names from hand_model. "
        f"Tried attributes joint_names/joints_names/joint_names_lite/dof_names "
        f"and chain.get_joint_parameter_names(). HandModel type: {type(hand_model).__name__}"
    )


# ---------------------------------------------------------------------------
# Hand surface point extraction (full HandModel vs HandModelMJCFLite)
# ---------------------------------------------------------------------------

def get_hand_surface_points(hand_model, n_points: int = 4096):
    """Return ShadowHand surface points after ``set_parameters`` was called.

    Tries multiple APIs in order so the rest of the pipeline doesn't care
    whether ``hand_model`` is the full ``HandModel`` or
    ``HandModelMJCFLite``.

    Returns a torch.Tensor of shape ``(N, 3)`` (single batch) or
    ``(B, N, 3)`` (batched), matching whichever the underlying model returns.
    """
    import torch as _torch

    # 1) Full HandModel
    if hasattr(hand_model, "get_surface_points") and callable(hand_model.get_surface_points):
        try:
            return hand_model.get_surface_points()
        except TypeError:
            pass

    # 2) Lite: precomputed surface_points attribute (after set_parameters)
    sp = getattr(hand_model, "surface_points", None)
    if _torch.is_tensor(sp):
        # Some forks store these in canonical frame and require manual transform.
        # If a global_translation/rotation is present, apply it to be safe.
        gt = getattr(hand_model, "global_translation", None)
        gr = getattr(hand_model, "global_rotation", None)
        if _torch.is_tensor(gt) and _torch.is_tensor(gr):
            # sp: (N, 3) or (B, N, 3); gt: (3,) or (B, 3); gr: (3,3) or (B,3,3)
            if sp.dim() == 2 and gr.dim() == 2:
                return sp @ gr.transpose(-1, -2) + gt
            if sp.dim() == 3 and gr.dim() == 3:
                return _torch.einsum('bnk,bjk->bnj', sp, gr) + gt.unsqueeze(1)
        return sp

    # 3) Lite/forks with explicit getter variants
    for getter in (
        "get_surface_points_and_normals",
        "get_pointcloud",
        "compute_surface_points",
        "compute_pointcloud",
        "get_dense_points",
    ):
        fn = getattr(hand_model, getter, None)
        if callable(fn):
            try:
                out = fn()
            except TypeError:
                try:
                    out = fn(n_points)
                except Exception:
                    continue
            # Some return (points, normals); take points only.
            if isinstance(out, tuple):
                out = out[0]
            if _torch.is_tensor(out):
                return out

    # 4) Universal fallback: get hand mesh, sample N points from surface
    mesh_getter = None
    for name in ("get_meshes_from_q", "get_meshes", "get_trimesh_data"):
        if hasattr(hand_model, name) and callable(getattr(hand_model, name)):
            mesh_getter = getattr(hand_model, name)
            break
    if mesh_getter is not None:
        try:
            meshes = mesh_getter()
        except TypeError:
            meshes = mesh_getter(0)  # batch idx 0
        # Combine link meshes if a list/dict.
        import trimesh as _tm
        import numpy as _np
        if isinstance(meshes, dict):
            mesh_list = list(meshes.values())
        elif isinstance(meshes, (list, tuple)):
            mesh_list = list(meshes)
        else:
            mesh_list = [meshes]
        combined = _tm.util.concatenate(mesh_list)
        pts, _ = _tm.sample.sample_surface(combined, n_points)
        device = getattr(hand_model, "device", "cpu")
        return _torch.as_tensor(_np.asarray(pts), dtype=_torch.float32, device=device)

    raise AttributeError(
        f"Could not extract hand surface points from {type(hand_model).__name__}. "
        "Tried get_surface_points / surface_points attribute / "
        "get_surface_points_and_normals / get_pointcloud / get_meshes(_from_q). "
        "Open hand_model_lite.py and tell me which method exposes the post-FK "
        "surface points."
    )


def get_hand_surface_points_batched(
    hand_model,
    batch_size: int,
    n_points: int,
):
    """Batched surface-point extraction for HandModelMJCFLite.

    Assumes ``hand_model.set_parameters(hp_batch)`` was just called with a
    ``(B, dof_total)`` tensor. Returns ``(B, n_points, 3)`` numpy array.

    Path priority:
        1. Full HandModel: ``get_surface_points()`` already returns (B, N, 3).
        2. Lite: per-batch-index ``get_trimesh_data(i)`` then trimesh sample.
           This is the lite-mode fast path — avoids the per-grasp re-FK that
           the per-sample helper would trigger.
        3. Fallback to per-sample ``get_hand_surface_points`` (slowest).
    """
    import torch as _torch
    import numpy as _np

    # Path 1: full HandModel batched
    if hasattr(hand_model, "get_surface_points") and callable(hand_model.get_surface_points):
        try:
            sp = hand_model.get_surface_points()
            if _torch.is_tensor(sp) and sp.dim() == 3 and sp.shape[0] == batch_size:
                return sp.detach().cpu().numpy().astype(_np.float32)
        except TypeError:
            pass

    # Path 2: lite — per-batch-index get_trimesh_data
    if hasattr(hand_model, "get_trimesh_data") and callable(hand_model.get_trimesh_data):
        import trimesh as _tm
        out = _np.empty((batch_size, n_points, 3), dtype=_np.float32)
        for i in range(batch_size):
            mesh = hand_model.get_trimesh_data(i)
            if isinstance(mesh, dict):
                mesh = _tm.util.concatenate(list(mesh.values()))
            elif isinstance(mesh, (list, tuple)):
                mesh = _tm.util.concatenate(list(mesh))
            pts, _ = _tm.sample.sample_surface(mesh, n_points)
            out[i] = _np.asarray(pts, dtype=_np.float32)
        return out

    # Path 3: per-sample fallback (slow)
    out = _np.empty((batch_size, n_points, 3), dtype=_np.float32)
    for i in range(batch_size):
        sp = get_hand_surface_points(hand_model, n_points=n_points)
        if hasattr(sp, "detach"):
            sp = sp.detach().cpu().numpy()
        sp = _np.asarray(sp).reshape(-1, 3)
        if sp.shape[0] != n_points:
            # uniform resample to exactly n_points
            idx = _np.random.choice(sp.shape[0], n_points, replace=sp.shape[0] < n_points)
            sp = sp[idx]
        out[i] = sp.astype(_np.float32)
    return out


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

def load_mesh_cached(mesh_path: str):
    """Load a mesh once and cache the canonical (unscaled) trimesh in memory.

    Avoids re-loading the same CoACD ``decomposed.obj`` once per grasp — this
    is the single largest speedup for ``build_dexgrasp_cmtdiff_dataset.py``.
    """
    import trimesh
    cache = getattr(load_mesh_cached, "_cache", None)
    if cache is None:
        cache = {}
        load_mesh_cached._cache = cache
    if mesh_path in cache:
        return cache[mesh_path]
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    if hasattr(mesh, "geometry"):  # Scene → flatten
        mesh = mesh.dump(concatenate=True)
    cache[mesh_path] = mesh
    return mesh


def sample_object_surface(
    mesh_path: str,
    scale: float,
    npoints: int = 2048,
    seed: Optional[int] = None,
    _mesh_cache: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample ``npoints`` points + face-normal vectors from ``mesh_path``
    after **centering** and applying ``scale`` (DexGraspNet convention).

    DexGraspNet's pipeline: each object mesh is centered at the origin first
    (``mesh -= mesh.bounds.mean()``), then ``scale`` is applied, and grasps
    are generated in that centered+scaled frame. The qpos's ``WRJTx/y/z``
    therefore expects the object to be centered at the origin.

    Skipping the centering step (which earlier versions of this function did)
    causes the hand surface to be offset from the object by the mesh's
    centroid → coverage @ N mm collapses to ~0% even on GT qpos. We center
    here using the mesh's bounding-box midpoint to match DexGraspNet exactly.

    Uses ``load_mesh_cached`` so the same object mesh is loaded only once
    across all its grasps.
    """
    base = load_mesh_cached(mesh_path)
    mesh = base.copy()                      # cheap; geometry is shared until ops below
    # 1) center mesh at origin (DexGraspNet convention)
    bbox = mesh.bounding_box.bounds              # (2, 3): min, max
    bbox_center = bbox.mean(axis=0)              # (3,)
    mesh.apply_translation(-bbox_center)
    # 2) apply DexGraspNet scale
    mesh.apply_scale(float(scale))
    if seed is not None:
        np.random.seed(int(seed))           # trimesh.sample uses numpy RNG
    points, face_idx = mesh.sample(npoints, return_index=True)
    normals = mesh.face_normals[face_idx]
    return points.astype(np.float32), normals.astype(np.float32)


def compute_object_contact_map(
    object_points: np.ndarray,
    hand_points: np.ndarray,
    threshold_mm: float = 2.0,
    unit: str = "m",
    soft_sigma_mm: Optional[float] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """Object-side contact map.

    For each object point ``p_i``, find the nearest hand surface point and
    threshold the distance. If ``soft_sigma_mm`` is provided, returns
    ``exp(-d_mm / sigma)`` instead of a binary mask.

    When ``device`` is a CUDA string (e.g. ``"cuda"``, ``"cuda:0"``), uses
    ``torch.cdist`` on GPU — substantially faster than scipy ``cKDTree`` for
    moderate N (a few thousand). Defaults to CPU/scipy.
    """
    if unit not in ("m", "mm"):
        raise ValueError(f"Unsupported unit: {unit}")
    if device is not None and str(device).startswith("cuda"):
        import torch as _torch
        if _torch.cuda.is_available():
            with _torch.no_grad():
                op = _torch.as_tensor(object_points, dtype=_torch.float32, device=device)
                hp = _torch.as_tensor(hand_points, dtype=_torch.float32, device=device)
                d = _torch.cdist(op, hp).min(dim=1).values   # (No,)
                d_mm = d * 1000.0 if unit == "m" else d
                if soft_sigma_mm is None:
                    return (d_mm <= threshold_mm).to(_torch.float32).cpu().numpy()
                return _torch.exp(-d_mm / float(soft_sigma_mm)).cpu().numpy().astype(np.float32)
    # CPU / scipy path
    from scipy.spatial import cKDTree
    tree = cKDTree(hand_points.astype(np.float32))
    dists, _ = tree.query(object_points, k=1)
    d_mm = dists * 1000.0 if unit == "m" else dists
    if soft_sigma_mm is None:
        return (d_mm <= threshold_mm).astype(np.float32)
    return np.exp(-d_mm / float(soft_sigma_mm)).astype(np.float32)


def compute_object_contact_map_batched(
    object_points_batch: np.ndarray,
    hand_points_batch: np.ndarray,
    threshold_mm: float = 2.0,
    unit: str = "m",
    soft_sigma_mm: Optional[float] = None,
    device: str = "cuda",
) -> np.ndarray:
    """Vectorized contact map over a batch of (object_points, hand_points).

    Inputs:
        object_points_batch : (B, No, 3)
        hand_points_batch   : (B, Nh, 3)
    Output:
        (B, No) numpy float32 contact maps.

    Uses GPU torch.cdist when ``device`` starts with cuda; otherwise loops
    on CPU via the per-grasp routine.
    """
    if unit not in ("m", "mm"):
        raise ValueError(f"Unsupported unit: {unit}")
    use_gpu = str(device).startswith("cuda")
    if use_gpu:
        import torch as _torch
        if not _torch.cuda.is_available():
            use_gpu = False
    if use_gpu:
        import torch as _torch
        with _torch.no_grad():
            op = _torch.as_tensor(object_points_batch, dtype=_torch.float32, device=device)
            hp = _torch.as_tensor(hand_points_batch,   dtype=_torch.float32, device=device)
            # cdist over batch dim
            d = _torch.cdist(op, hp).min(dim=2).values    # (B, No)
            d_mm = d * 1000.0 if unit == "m" else d
            if soft_sigma_mm is None:
                return (d_mm <= threshold_mm).to(_torch.float32).cpu().numpy()
            return _torch.exp(-d_mm / float(soft_sigma_mm)).cpu().numpy().astype(np.float32)
    # CPU loop
    B = object_points_batch.shape[0]
    out = np.empty((B, object_points_batch.shape[1]), dtype=np.float32)
    for b in range(B):
        out[b] = compute_object_contact_map(
            object_points_batch[b], hand_points_batch[b],
            threshold_mm=threshold_mm, unit=unit, soft_sigma_mm=soft_sigma_mm,
            device=None,
        )
    return out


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
    "get_joint_names",
    "get_hand_surface_points",
    "qpos_to_hand_pose",
    "matrix_to_rot6d",
    "sample_object_surface",
    "load_mesh_cached",
    "compute_object_contact_map",
    "compute_object_contact_map_batched",
    "get_hand_surface_points_batched",
    "contact_coverage",
    "TRANS_KEYS",
    "ROT_KEYS",
]
