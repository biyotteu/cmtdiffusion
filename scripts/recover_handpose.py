"""
Recover ShadowHand pose from a CMTDiffusion-predicted object-side contact map.

Following the CMTDiffusion paper (Sec. 3.4: Grasp Generation), we run a
200-step gradient-based optimization (Adam) that minimizes:

    L = w_contact * L_contact   +   w_pen * L_obj_pen
      + w_self    * L_self_pen  +   w_reg * L_reg

  L_contact   :   ∑_{i : M_pred(p_i) > τ_contact} min_j ‖p_i − h_j‖²
  L_obj_pen   :   max(0, hand-into-object SDF) summed over hand surface points
  L_self_pen  :   ShadowHand self-penetration (HandModel.self_penetration())
  L_reg       :   ‖joint_angles − joint_mean‖² (mild prior toward neutral pose)

The recovery uses **DexGraspNet's** ``HandModel`` (ShadowHand FK), so the result
is directly comparable to DexGraspNet ground-truth grasps.

Public API:

  >>> from scripts.recover_handpose import HandPoseRecoverer
  >>> rec = HandPoseRecoverer(hand_model)              # one-time
  >>> result = rec.recover(obj_points, contact_map)    # per-grasp
  >>> hand_points = result['hand_points']              # (Ns, 3) numpy
  >>> qpos        = result['qpos']                     # dict (DexGraspNet style)

Debug path: ``rec.from_gt_qpos(gt_qpos)`` skips optimization entirely and just
runs FK on the ground-truth qpos.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RecoveryConfig:
    n_steps: int = 200
    lr: float = 1e-2
    contact_threshold: float = 0.5      # which M_pred values count as contact
    w_contact: float = 1.0
    w_obj_pen: float = 100.0            # strong: avoid penetration
    w_self_pen: float = 10.0
    w_reg: float = 1e-3
    init_mode: str = "contact_centroid"  # {'contact_centroid','zero','gt'}
    init_jitter: float = 0.05            # small random init for joints
    log_every: int = 0                   # >0: print loss every N steps
    seed: int = 42


# ---------------------------------------------------------------------------
# 6D rotation utilities
# ---------------------------------------------------------------------------

def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """``rot6d`` of shape ``(..., 6)`` produced by
    ``mat[:, :2].T.ravel()`` → recover ``mat`` (..., 3, 3).

    Uses Gram–Schmidt (Zhou et al. 2019, "On the Continuity of Rotation
    Representations in Neural Networks").
    """
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_euler_xyz(mat: np.ndarray) -> np.ndarray:
    """Inverse of ``_euler_xyz_to_matrix`` in dexgrasp_utils (extrinsic XYZ).

    Returns ``[rx, ry, rz]``.
    """
    sy = -mat[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(mat[2, 1], mat[2, 2])
        rz = math.atan2(mat[1, 0], mat[0, 0])
    else:
        # gimbal lock
        rx = math.atan2(-mat[1, 2], mat[1, 1])
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float32)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

class HandPoseRecoverer:
    """Encapsulates 200-step ShadowHand pose recovery from a predicted contact
    map.

    The optimization variable ``hand_pose`` matches DexGraspNet's HandModel
    layout: ``[trans(3), rot6d(6), joint_angles(n_dofs)]``.
    """

    def __init__(self, hand_model, config: Optional[RecoveryConfig] = None):
        self.hand_model = hand_model
        self.config = config or RecoveryConfig()
        self.device = getattr(hand_model, "device", "cuda")

        # Joint name list (ShadowHand DoFs) — works for both full HandModel
        # and HandModelMJCFLite (the latter exposes them through the chain).
        from scripts.dexgrasp_utils import get_joint_names
        self.joint_names = get_joint_names(hand_model)
        self.n_dofs = len(self.joint_names)

        # Joint limits (lower/upper) – best-effort discovery
        lower, upper = self._discover_joint_limits()
        self.joint_lower = torch.as_tensor(lower, dtype=torch.float32, device=self.device)
        self.joint_upper = torch.as_tensor(upper, dtype=torch.float32, device=self.device)
        self.joint_mean = 0.5 * (self.joint_lower + self.joint_upper)

    # ------------------------------------------------------------------
    # Joint-limit / API discovery – defensive across HandModel versions.
    # ------------------------------------------------------------------
    def _discover_joint_limits(self):
        hm = self.hand_model
        for lname, uname in (("joints_lower", "joints_upper"),
                             ("joint_lower", "joint_upper"),
                             ("joints_min", "joints_max")):
            if hasattr(hm, lname) and hasattr(hm, uname):
                lo = self._to_np(getattr(hm, lname))
                hi = self._to_np(getattr(hm, uname))
                if lo.shape[-1] == self.n_dofs and hi.shape[-1] == self.n_dofs:
                    return lo.reshape(-1), hi.reshape(-1)
        # Fallback: reasonable ShadowHand range
        return (-np.ones(self.n_dofs, dtype=np.float32) * 1.5,
                np.ones(self.n_dofs, dtype=np.float32) * 1.5)

    @staticmethod
    def _to_np(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    # ------------------------------------------------------------------
    # FK helpers
    # ------------------------------------------------------------------
    def _fk_surface_points(self, hand_pose: torch.Tensor) -> torch.Tensor:
        """Run HandModel FK; return surface points ``(B, Ns, 3)``."""
        from scripts.dexgrasp_utils import get_hand_surface_points
        if hand_pose.dim() == 1:
            hand_pose = hand_pose.unsqueeze(0)
        self.hand_model.set_parameters(hand_pose)
        sp = get_hand_surface_points(self.hand_model)
        if sp.dim() == 2:                # (N, 3) -> (1, N, 3)
            sp = sp.unsqueeze(0)
        return sp

    def _hand_into_object_penalty(
        self,
        hand_points: torch.Tensor,
        obj_points: torch.Tensor,
        obj_normals: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Approximate hand-into-object penetration loss.

        We treat object surface (with outward normals) as a local plane and
        penalize hand surface points lying on the **inside** half-space.
        Exact mesh SDF is more rigorous but requires the original mesh; this
        approximation is the standard in CMTDiffusion-style recovery and works
        well at small thresholds.

        ``hand_points`` : (Ns, 3) | ``obj_points`` : (No, 3) | ``obj_normals`` : (No, 3)
        """
        # nearest object point per hand point
        diff = hand_points.unsqueeze(1) - obj_points.unsqueeze(0)   # (Ns, No, 3)
        d2 = (diff ** 2).sum(-1)                                    # (Ns, No)
        idx = torch.argmin(d2, dim=1)                               # (Ns,)
        nearest = obj_points[idx]                                   # (Ns, 3)
        if obj_normals is None:
            # without normals, fall back to "minimum distance to surface"
            min_d = torch.gather(d2, 1, idx.unsqueeze(1)).squeeze(1).clamp_min(1e-12).sqrt()
            return min_d.mean()
        normals = obj_normals[idx]                                  # (Ns, 3)
        signed = ((hand_points - nearest) * normals).sum(-1)        # > 0 outside, < 0 inside
        return torch.clamp(-signed, min=0.0).mean()

    @staticmethod
    def _chamfer_one_way(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """min_j ‖src_i − tgt_j‖² averaged over i."""
        # chunked to avoid OOM if Ns/No large
        if src.shape[0] == 0:
            return torch.zeros((), device=src.device, requires_grad=False)
        chunk = 4096
        outs = []
        for i in range(0, src.shape[0], chunk):
            s = src[i:i + chunk]                                    # (c, 3)
            d2 = ((s.unsqueeze(1) - tgt.unsqueeze(0)) ** 2).sum(-1) # (c, No)
            outs.append(d2.min(dim=1).values)
        return torch.cat(outs, dim=0).mean()

    def _self_penetration_loss(self) -> torch.Tensor:
        hm = self.hand_model
        for name in ("self_penetration", "cal_self_penetration", "self_pen"):
            if hasattr(hm, name):
                fn = getattr(hm, name)
                try:
                    val = fn()
                except TypeError:
                    val = fn
                if torch.is_tensor(val):
                    return val.mean()
                return torch.tensor(float(val), device=self.device)
        return torch.zeros((), device=self.device)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _initial_hand_pose(
        self,
        obj_points: torch.Tensor,
        contact_map: torch.Tensor,
        gt_hand_pose: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.config
        if cfg.init_mode == "gt":
            if gt_hand_pose is None:
                raise ValueError("init_mode='gt' requires gt_hand_pose tensor.")
            return gt_hand_pose.clone().to(self.device)

        # Translation: contact-weighted centroid; defaults to point-cloud center.
        if cfg.init_mode == "contact_centroid":
            w = (contact_map > cfg.contact_threshold).float()
            if w.sum() < 1.0:
                w = torch.ones_like(contact_map)
            trans = (obj_points * w.unsqueeze(-1)).sum(0) / w.sum().clamp_min(1.0)
            # offset 5cm along world +Z (palm above object) — coarse heuristic
            trans = trans + torch.tensor([0.0, 0.0, 0.05], device=self.device)
        else:
            trans = obj_points.mean(dim=0) + torch.tensor(
                [0.0, 0.0, 0.05], device=self.device
            )

        # Rotation: identity (rot6d = first 2 cols of I3)
        rot6d = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32, device=self.device)
        # Joints: mean of limits + small Gaussian jitter
        g = torch.Generator(device=self.device)
        g.manual_seed(cfg.seed)
        jitter = torch.randn(self.n_dofs, generator=g, device=self.device) * cfg.init_jitter
        joints = torch.clamp(self.joint_mean + jitter, self.joint_lower, self.joint_upper)
        return torch.cat([trans, rot6d, joints], dim=0).contiguous()

    # ------------------------------------------------------------------
    # Recovery (predicted contact map → hand pose)
    # ------------------------------------------------------------------
    def recover(
        self,
        obj_points: np.ndarray,
        contact_map: np.ndarray,
        obj_normals: Optional[np.ndarray] = None,
        gt_hand_pose: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Optimization-based recovery from a predicted contact map.

        Args:
            obj_points: (N, 3) object surface points (meters).
            contact_map: (N,) per-point contact (binary or in [0,1]).
            obj_normals: (N, 3) outward normals (optional but recommended).
            gt_hand_pose: optional warm-start for ablation/debugging.

        Returns:
            dict with keys:
                hand_pose      : (n_dofs+9,) torch tensor
                hand_points    : (Ns, 3) numpy
                qpos           : DexGraspNet-style dict
                losses         : list of per-step total loss
                wallclock_sec  : time spent in the optimization itself
                init_mode      : config copy
        """
        cfg = self.config
        dev = self.device

        op = torch.as_tensor(obj_points, dtype=torch.float32, device=dev)
        cm = torch.as_tensor(contact_map, dtype=torch.float32, device=dev).reshape(-1)
        on = (
            torch.as_tensor(obj_normals, dtype=torch.float32, device=dev)
            if obj_normals is not None else None
        )
        gt = (
            torch.as_tensor(gt_hand_pose, dtype=torch.float32, device=dev)
            if gt_hand_pose is not None else None
        )

        hand_pose = self._initial_hand_pose(op, cm, gt).clone().requires_grad_(True)
        optimizer = torch.optim.Adam([hand_pose], lr=cfg.lr)

        contact_pos_mask = cm > cfg.contact_threshold
        # Pre-extract the positive-contact subset (fixed across steps).
        op_contact = op[contact_pos_mask]
        if op_contact.shape[0] == 0:
            # No positive contact predicted — fall back to all points (very weak).
            op_contact = op

        if torch.cuda.is_available() and dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        losses = []

        for step in range(cfg.n_steps):
            optimizer.zero_grad()
            hand_pts = self._fk_surface_points(hand_pose)[0]               # (Ns, 3)

            # 1) contact loss: contact-positive object points → nearest hand point
            l_contact = self._chamfer_one_way(op_contact, hand_pts)

            # 2) hand-into-object penalty
            l_obj_pen = self._hand_into_object_penalty(hand_pts, op, on)

            # 3) self-penetration
            l_self = self._self_penetration_loss()

            # 4) joint regularization (toward neutral pose) + joint-limit soft barrier
            joints = hand_pose[9:]
            l_reg = ((joints - self.joint_mean) ** 2).mean()
            l_lim = (
                torch.clamp(self.joint_lower - joints, min=0.0).pow(2).sum() +
                torch.clamp(joints - self.joint_upper, min=0.0).pow(2).sum()
            )

            total = (cfg.w_contact * l_contact
                     + cfg.w_obj_pen * l_obj_pen
                     + cfg.w_self_pen * l_self
                     + cfg.w_reg * (l_reg + l_lim))
            total.backward()
            optimizer.step()

            losses.append(float(total.detach().item()))
            if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == cfg.n_steps - 1):
                print(f"  [recover] step {step:03d} | total {total.item():.5f} "
                      f"| contact {l_contact.item():.5f} | objpen {l_obj_pen.item():.5f} "
                      f"| selfpen {float(l_self):.5f}")

        if torch.cuda.is_available() and dev != "cpu":
            torch.cuda.synchronize()
        wallclock = time.perf_counter() - t0

        with torch.no_grad():
            hand_pts = self._fk_surface_points(hand_pose)[0]
            hand_pts_np = hand_pts.detach().cpu().numpy().astype(np.float32)
        hand_pose_np = hand_pose.detach().cpu().numpy().astype(np.float32)
        qpos = self.hand_pose_to_qpos(hand_pose_np)

        return {
            "hand_pose": hand_pose_np,
            "hand_points": hand_pts_np,
            "qpos": qpos,
            "losses": losses,
            "wallclock_sec": float(wallclock),
            "init_mode": cfg.init_mode,
        }

    # ------------------------------------------------------------------
    # Debug path: GT qpos → hand points (no optimization)
    # ------------------------------------------------------------------
    def from_gt_qpos(self, gt_qpos: dict) -> Dict[str, object]:
        from scripts.dexgrasp_utils import qpos_to_hand_pose
        hand_pose_np = qpos_to_hand_pose(gt_qpos, self.joint_names)
        hand_pose = torch.from_numpy(hand_pose_np).to(self.device)
        if torch.cuda.is_available() and self.device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            hand_pts = self._fk_surface_points(hand_pose)[0]
        if torch.cuda.is_available() and self.device != "cpu":
            torch.cuda.synchronize()
        wallclock = time.perf_counter() - t0
        return {
            "hand_pose": hand_pose_np,
            "hand_points": hand_pts.detach().cpu().numpy().astype(np.float32),
            "qpos": dict(gt_qpos),
            "losses": [],
            "wallclock_sec": float(wallclock),
            "init_mode": "gt_debug",
        }

    # ------------------------------------------------------------------
    # hand_pose tensor → DexGraspNet qpos dict
    # ------------------------------------------------------------------
    def hand_pose_to_qpos(self, hand_pose: np.ndarray) -> Dict[str, float]:
        """Inverse of ``qpos_to_hand_pose`` (extrinsic XYZ Euler).

        ``hand_pose`` shape: (3 + 6 + n_dofs,)
        """
        hp = np.asarray(hand_pose, dtype=np.float32).reshape(-1)
        trans = hp[:3]
        rot6d = hp[3:9]
        joints = hp[9:9 + self.n_dofs]
        # Recover rotation matrix (Gram–Schmidt; mirror of rot6d_to_matrix above).
        a1 = rot6d[0:3]
        a2 = rot6d[3:6]
        b1 = a1 / (np.linalg.norm(a1) + 1e-12)
        proj = (b1 * a2).sum()
        b2 = a2 - proj * b1
        b2 = b2 / (np.linalg.norm(b2) + 1e-12)
        b3 = np.cross(b1, b2)
        rot = np.stack([b1, b2, b3], axis=-1)  # columns are b1, b2, b3
        eul = matrix_to_euler_xyz(rot)
        qpos = {
            "WRJTx": float(trans[0]), "WRJTy": float(trans[1]), "WRJTz": float(trans[2]),
            "WRJRx": float(eul[0]),   "WRJRy": float(eul[1]),   "WRJRz": float(eul[2]),
        }
        for name, val in zip(self.joint_names, joints):
            qpos[name] = float(val)
        return qpos


__all__ = ["RecoveryConfig", "HandPoseRecoverer"]
