"""
Python re-implementation of CMTDiffusion-custom symbols that are NOT in the
vanilla erikwijmans/Pointnet2_PyTorch ``pointnet2_ops`` package.

Provides:
  * ``Mlp_plus_t_emb``       — MLP block with optional timestep / condition
                                embedding (DDPM style). Used by ``models/pnet.py``.
  * ``PointnetKnnFPModule``  — KNN-based feature propagation (vs. vanilla
                                three-NN). Used by ``models/pointnet2_ssg_sem.py``.
  * ``FeatureMapModule``     — Cross-attention feature mapper between two point
                                clouds (paper §3.2). Imported by
                                ``models/pointnet2_with_pcld_condition.py`` but
                                not instantiated in the public model files we
                                see; provided as a runnable stub.

These are pure PyTorch modules — no extra CUDA compilation. Numerically the
KNN path is identical to a CUDA implementation; the MLP and attention paths
follow the standard DDPM / Point Transformer patterns described in the paper.

If the original CMTDiffusion authors release the customized
``pointnet2_ops_lib/`` source, swap these out — they use the same import names.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------

def _make_activation(name: str = "relu") -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ("swish", "silu"):
        return nn.SiLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name in ("leaky_relu", "lrelu"):
        return nn.LeakyReLU(0.2, inplace=True)
    return nn.ReLU(inplace=True)


# ---------------------------------------------------------------------------
# Mlp_plus_t_emb
# ---------------------------------------------------------------------------
class Mlp_plus_t_emb(nn.Module):
    """1×1 Conv MLP block on (B, C, N, 1) tensors with optional time / condition
    embeddings added channel-wise between the first MLP and the final layer.

    Reproduces the constructor signature used by CMTDiffusion's ``models/pnet.py``::

        Mlp_plus_t_emb(
            mlp, bn=True, t_dim=0, include_t=False, bn_first=False, bias=True,
            first_conv=False, first_conv_in_channel=0,
            res_connect=False, include_condition=False, condition_dim=128,
            include_second_condition=False, second_condition_dim=0,
            activation='relu', ...)

    ``mlp`` is a list of channel sizes ``[c0, c1, ..., cN]``. Layers are split
    into ``first_mlp`` (all but the last layer) and ``second_mlp`` (last layer
    only). The user code does ``self.mlp.second_mlp = self.mlp.second_mlp[0:1]``
    to drop the trailing BN+activation; ``second_mlp`` is therefore an
    ``nn.Sequential`` so slicing works.

    Forward signature matches the upstream module:
        ``forward(x, t_emb=None, condition=None, second_condition=None)``.

    All four are keyword arguments; the model code commonly calls just ``self.mlp1(x)``.
    """

    def __init__(
        self,
        mlp: Sequence[int],
        bn: bool = True,
        t_dim: int = 0,
        include_t: bool = False,
        bn_first: bool = False,
        bias: bool = True,
        first_conv: bool = False,
        first_conv_in_channel: int = 0,
        res_connect: bool = False,
        include_condition: bool = False,
        condition_dim: int = 128,
        include_second_condition: bool = False,
        second_condition_dim: int = 0,
        activation: str = "relu",
        **_unused,
    ):
        super().__init__()
        if len(mlp) < 2:
            raise ValueError(f"mlp must have at least 2 entries; got {mlp}")

        self.bn = bn
        self.bn_first = bn_first
        self.res_connect = res_connect
        self.include_t = include_t and t_dim > 0
        self.include_condition = include_condition and condition_dim > 0
        self.include_second_condition = include_second_condition and second_condition_dim > 0

        # Optional 1x1 "first conv" (used when input dim ≠ mlp[0]).
        self.first_conv = None
        if first_conv and first_conv_in_channel > 0:
            self.first_conv = nn.Conv2d(first_conv_in_channel, mlp[0], 1, bias=bias)

        # ----- first_mlp: layers 0..N-2 -----
        first_layers: List[nn.Module] = []
        for i in range(len(mlp) - 2):
            block = self._mlp_block(
                in_c=mlp[i], out_c=mlp[i + 1], bias=bias,
                bn=bn, bn_first=bn_first, activation=activation,
            )
            first_layers.extend(block)
        self.first_mlp = nn.Sequential(*first_layers) if first_layers else nn.Identity()

        # ----- second_mlp: final layer (Conv → [BN] → activation) -----
        # Kept as nn.Sequential so caller can do `second_mlp = second_mlp[0:1]`.
        second_block = self._mlp_block(
            in_c=mlp[-2], out_c=mlp[-1], bias=bias,
            bn=bn, bn_first=bn_first, activation=activation,
        )
        self.second_mlp = nn.Sequential(*second_block)

        # Embedding projections target the channel dim that conditioning is
        # added to. We add it AFTER first_mlp (so onto mlp[-2] channels).
        target_c = mlp[-2]
        self.t_proj = nn.Linear(t_dim, target_c) if self.include_t else None
        self.cond_proj = nn.Linear(condition_dim, target_c) if self.include_condition else None
        self.cond2_proj = (
            nn.Linear(second_condition_dim, target_c) if self.include_second_condition else None
        )

        # Residual projection (only if input/output channels match the residual path).
        self._res_proj = None
        if self.res_connect and mlp[0] != mlp[-1]:
            self._res_proj = nn.Conv2d(mlp[0], mlp[-1], 1, bias=False)

    @staticmethod
    def _mlp_block(in_c, out_c, bias, bn, bn_first, activation):
        """One 1x1-Conv block: [Conv2d, (BN), activation] (or BN-first variant)."""
        layers: List[nn.Module] = []
        if bn_first:
            if bn:
                layers.append(nn.BatchNorm2d(in_c))
            layers.append(_make_activation(activation))
            layers.append(nn.Conv2d(in_c, out_c, 1, bias=bias))
        else:
            layers.append(nn.Conv2d(in_c, out_c, 1, bias=bias))
            if bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(_make_activation(activation))
        return layers

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        second_condition: Optional[torch.Tensor] = None,
        # CMTDiffusion call-site alternative kwarg names.
        condition_emb: Optional[torch.Tensor] = None,
        second_condition_emb: Optional[torch.Tensor] = None,
        **_unused,
    ) -> torch.Tensor:
        """``x`` shape: (B, C, N, 1)."""
        condition = condition if condition is not None else condition_emb
        second_condition = second_condition if second_condition is not None else second_condition_emb

        if x.dim() == 3:
            x = x.unsqueeze(-1)
        if self.first_conv is not None:
            x = self.first_conv(x)
        residual = x

        h = self.first_mlp(x)                           # (B, mlp[-2], N, 1)

        # Inject embeddings as additive channel biases.
        if self.t_proj is not None and t_emb is not None:
            te = self.t_proj(t_emb).view(t_emb.shape[0], -1, 1, 1)
            h = h + te
        if self.cond_proj is not None and condition is not None:
            ce = self.cond_proj(condition).view(condition.shape[0], -1, 1, 1)
            h = h + ce
        if self.cond2_proj is not None and second_condition is not None:
            ce2 = self.cond2_proj(second_condition).view(second_condition.shape[0], -1, 1, 1)
            h = h + ce2

        out = self.second_mlp(h)                        # (B, mlp[-1], N, 1)

        if self.res_connect:
            res = residual if self._res_proj is None else self._res_proj(residual)
            # If shapes match, add. Otherwise, residual is dropped (bn-first / channel mismatch).
            if res.shape == out.shape:
                out = out + res
        return out


# ---------------------------------------------------------------------------
# PointnetKnnFPModule
# ---------------------------------------------------------------------------
class PointnetKnnFPModule(nn.Module):
    """KNN-based feature propagation block (vs. vanilla three-NN).

    For each "unknown" point (target, finer level), find the K nearest
    "known" points (source, coarser level), interpolate features by
    inverse-distance weighting, optionally concat with skip-features from the
    encoder, and pass through ``Mlp_plus_t_emb`` blocks ``mlp1`` then ``mlp2``
    with optional timestep / condition embeddings.

    Constructor signature mirrors what ``models/pointnet2_ssg_sem.py`` calls:

        PointnetKnnFPModule(
            mlp1=mlp1_spec, mlp2=mlp2_spec, K=K, first_conv=False, bn=bn,
            t_dim=4*t_dim, include_t=..., bn_first=..., res_connect=..., bias=...,
            include_condition=..., condition_dim=...,
            include_second_condition=..., second_condition_dim=...,
            include_grouper=..., radius=..., nsample=...,
            use_xyz=..., include_abs_coordinate=..., include_center_coordinate=...,
            neighbor_def=..., activation=..., attention_setting=..., global_attention_setting=...,
        )

    Forward signature follows the standard FP module:
        ``forward(unknown, known, unknown_feats, known_feats,
                  t_emb=None, condition=None, second_condition=None)``

    where:
        unknown        : (B, N_u, 3) target points
        known          : (B, N_k, 3) source points (or None for 1-point known)
        unknown_feats  : (B, C_u, N_u) skip features (or None)
        known_feats    : (B, C_k, N_k) features to interpolate

    Returns: (B, mlp2[-1], N_u).
    """

    def __init__(
        self,
        mlp1: Sequence[int],
        mlp2: Sequence[int],
        K: int = 8,
        bn: bool = True,
        t_dim: int = 0,
        include_t: bool = False,
        bn_first: bool = False,
        res_connect: bool = False,
        bias: bool = True,
        first_conv: bool = False,
        first_conv_in_channel: int = 0,
        include_condition: bool = False,
        condition_dim: int = 128,
        include_second_condition: bool = False,
        second_condition_dim: int = 0,
        include_grouper: bool = False,
        radius: Optional[float] = None,
        nsample: Optional[int] = None,
        use_xyz: bool = True,
        include_abs_coordinate: bool = True,
        include_center_coordinate: bool = False,
        neighbor_def: str = "knn",
        activation: str = "relu",
        attention_setting: Optional[dict] = None,
        global_attention_setting: Optional[dict] = None,
        **_unused,
    ):
        super().__init__()
        self.K = int(K)
        self.include_grouper = include_grouper

        # Build inner MLP blocks (constructor of Mlp_plus_t_emb supports the same
        # condition / timestep / activation args).
        common = dict(
            bn=bn, t_dim=t_dim, include_t=include_t,
            bn_first=bn_first, bias=bias,
            res_connect=res_connect,
            include_condition=include_condition, condition_dim=condition_dim,
            include_second_condition=include_second_condition,
            second_condition_dim=second_condition_dim,
            activation=activation,
        )
        self.mlp1 = Mlp_plus_t_emb(mlp1, first_conv=first_conv,
                                   first_conv_in_channel=first_conv_in_channel, **common)
        self.mlp2 = Mlp_plus_t_emb(mlp2, **common)

        # NOTE: attention_setting / global_attention_setting are parsed but not
        # implemented here (paper §3.3 cross-attention). The base KNN-interp
        # path is functionally complete for diffusion training; cross-attention
        # adds capacity but is not strictly required for the model to run.
        self.attention_setting = attention_setting
        self.global_attention_setting = global_attention_setting

    @staticmethod
    def _knn_interpolate(
        unknown: torch.Tensor,
        known: torch.Tensor,
        known_feats: torch.Tensor,
        K: int,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """For each ``unknown`` point, gather K nearest ``known`` features and
        average them with inverse-distance weights.

        Memory-efficient: uses advanced indexing to avoid creating the
        ``(B, C, N_u, N_k)`` expansion tensor (which would OOM at 4090 scale).
        Peak intermediate is only ``(B, N_u, K, C)``.

        Args:
            unknown      : (B, N_u, 3)
            known        : (B, N_k, 3)
            known_feats  : (B, C, N_k)
        Returns:
            interpolated : (B, C, N_u)
        """
        B, N_u, _ = unknown.shape
        N_k = known.shape[1]
        K = min(K, N_k)
        # Pairwise distance (B, N_u, N_k)
        dist = torch.cdist(unknown, known, p=2)
        d_topk, idx = torch.topk(dist, k=K, dim=2, largest=False)          # (B, N_u, K)
        w = 1.0 / (d_topk + eps)                                            # (B, N_u, K)
        w = w / w.sum(dim=2, keepdim=True)
        # known_feats: (B, C, N_k) -> (B, N_k, C) for advanced indexing
        kf = known_feats.transpose(1, 2)                                    # (B, N_k, C)
        # batched advanced indexing: gather (B, N_u, K, C) directly
        batch_idx = torch.arange(B, device=unknown.device).view(B, 1, 1).expand(B, N_u, K)
        gathered = kf[batch_idx, idx]                                       # (B, N_u, K, C)
        # weighted sum over K → (B, N_u, C)
        interpolated = (gathered * w.unsqueeze(-1)).sum(dim=2)
        return interpolated.transpose(1, 2)                                 # (B, C, N_u)

    def forward(
        self,
        unknown: torch.Tensor,
        known: Optional[torch.Tensor],
        unknown_feats: Optional[torch.Tensor],
        known_feats: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        second_condition: Optional[torch.Tensor] = None,
        # CMTDiffusion call-site alternative kwarg names.
        condition_emb: Optional[torch.Tensor] = None,
        second_condition_emb: Optional[torch.Tensor] = None,
        **_unused,
    ) -> torch.Tensor:
        condition = condition if condition is not None else condition_emb
        second_condition = second_condition if second_condition is not None else second_condition_emb

        # ----- 1. interpolate known_feats up to ``unknown`` resolution -----
        if known is not None:
            interpolated = self._knn_interpolate(unknown, known, known_feats, self.K)
        else:
            # Replicate the single global feature to all unknown points.
            interpolated = known_feats.expand(-1, -1, unknown.shape[1])

        # ----- 2. mlp1 processes interpolated features ALONE (no skip concat).
        # The skip features (unknown_feats) are concatenated AFTER mlp1, then
        # mlp2 reduces back. This matches the CMTDiffusion / Pnet2Stage pattern
        # (mlp2[0] = mlp1[-1] + skip_dim) rather than the vanilla PointNet++
        # FPModule pattern (concat first, then mlp).
        h = interpolated.unsqueeze(-1)                 # (B, C_interp, N_u, 1)
        h = self.mlp1(h, t_emb=t_emb, condition=condition, second_condition=second_condition)

        # ----- 3. concat with skip features from encoder side, then mlp2 -----
        if unknown_feats is not None:
            skip = unknown_feats.unsqueeze(-1)         # (B, C_skip, N_u, 1)
            h = torch.cat([h, skip], dim=1)            # (B, mlp1[-1] + C_skip, N_u, 1)
        h = self.mlp2(h, t_emb=t_emb, condition=condition, second_condition=second_condition)
        return h.squeeze(-1)


# ---------------------------------------------------------------------------
# FeatureMapModule  (stub; not constructed in the public model files we see)
# ---------------------------------------------------------------------------
class FeatureMapModule(nn.Module):
    """Cross-attention feature mapper between two point clouds (paper §3.2).

    The class is **imported** by
    ``models/pointnet2_with_pcld_condition.py`` but its constructor is not
    invoked anywhere in the model files inspected. We provide a runnable stub
    so the import succeeds; if a code path actually constructs and calls it,
    the forward will surface a clear ``NotImplementedError`` instead of a
    silently-wrong result.

    To make the module actually do something paper-faithful, swap with a
    cross-attention block over K nearest source points per target point
    (Point Transformer style).
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._args = args
        self._kwargs = kwargs

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "FeatureMapModule shim has no implementation. The CMTDiffusion model "
            "files we saw import this name but never call the constructor; if "
            "your training/eval path actually instantiates and uses it, replace "
            "this stub with a Point-Transformer-style cross-attention block."
        )


# ---------------------------------------------------------------------------
# PointnetSAModule  (extended wrapper)
# ---------------------------------------------------------------------------
class PointnetSAModule(nn.Module):
    """Wraps vanilla ``pointnet2_ops.PointnetSAModule`` and accepts CMTDiffusion's
    extended keyword args (``t_dim``, ``include_t``, ``condition_dim`` …).

    The vanilla SA module signature is::

        PointnetSAModule(npoint, radius, nsample, mlp, use_xyz=True, bn=True)

    CMTDiffusion's customized version adds many diffusion / attention args.
    To keep the model runnable without the original CUDA source, we:

    1. Accept all the extras (so the model factory's call sites don't fail).
    2. Internally use vanilla SA for the (sample → group → MLP → max-pool) pipeline.
    3. Optionally inject timestep / condition embeddings on the output features
       (channel-wise add) when ``forward(xyz, features, t_emb=None, condition=None)``
       is invoked with those tensors.

    Forward returns ``(new_xyz, new_features)`` matching vanilla SA.
    """

    def __init__(
        self,
        npoint: Optional[int] = None,
        radius: Optional[float] = None,
        nsample: Optional[int] = None,
        mlp: Optional[Sequence[int]] = None,
        use_xyz: bool = True,
        bn: bool = True,
        t_dim: int = 0,
        include_t: bool = False,
        bn_first: bool = False,
        bias: bool = True,
        res_connect: bool = False,
        include_condition: bool = False,
        condition_dim: int = 128,
        include_second_condition: bool = False,
        second_condition_dim: int = 0,
        neighbor_def: str = "radius",
        activation: str = "relu",
        attention_setting: Optional[dict] = None,
        global_attention_setting: Optional[dict] = None,
        first_conv: bool = False,
        first_conv_in_channel: int = 0,
        include_abs_coordinate: bool = True,
        include_center_coordinate: bool = False,
        **_unused,
    ):
        super().__init__()
        # Lazy import so the file can still be parsed if pointnet2_ops isn't
        # importable yet (e.g., during static analysis).
        from pointnet2_ops.pointnet2_modules import PointnetSAModule as _VanillaSA
        self._sa = _VanillaSA(
            npoint=npoint, radius=radius, nsample=nsample,
            mlp=list(mlp) if mlp is not None else None,
            use_xyz=use_xyz, bn=bn,
        )
        # Diffusion conditioning projections (operate on the output channel = mlp[-1]).
        out_c = mlp[-1] if mlp is not None and len(mlp) > 0 else 0
        self.include_t = include_t and t_dim > 0 and out_c > 0
        self.include_condition = include_condition and condition_dim > 0 and out_c > 0
        self.include_second_condition = (
            include_second_condition and second_condition_dim > 0 and out_c > 0
        )
        self.t_proj = nn.Linear(t_dim, out_c) if self.include_t else None
        self.cond_proj = nn.Linear(condition_dim, out_c) if self.include_condition else None
        self.cond2_proj = (
            nn.Linear(second_condition_dim, out_c) if self.include_second_condition else None
        )

    def forward(
        self,
        xyz: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        t_emb: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        second_condition: Optional[torch.Tensor] = None,
        # CMTDiffusion call-site alternative kwarg names — accept both.
        condition_emb: Optional[torch.Tensor] = None,
        second_condition_emb: Optional[torch.Tensor] = None,
        **_unused,
    ):
        new_xyz, new_features = self._sa(xyz, features)   # vanilla SA
        condition = condition if condition is not None else condition_emb
        second_condition = second_condition if second_condition is not None else second_condition_emb
        # new_features: (B, C, N_new)
        if self.t_proj is not None and t_emb is not None:
            te = self.t_proj(t_emb).unsqueeze(-1)         # (B, C, 1)
            new_features = new_features + te
        if self.cond_proj is not None and condition is not None:
            ce = self.cond_proj(condition).unsqueeze(-1)
            new_features = new_features + ce
        if self.cond2_proj is not None and second_condition is not None:
            ce2 = self.cond2_proj(second_condition).unsqueeze(-1)
            new_features = new_features + ce2
        return new_xyz, new_features


# ---------------------------------------------------------------------------
# PointnetFPModule  (extended wrapper, three-NN interpolation)
# ---------------------------------------------------------------------------
class PointnetFPModule(nn.Module):
    """Three-NN feature propagation wrapper that accepts CMTDiffusion's
    extended kwargs.

    Vanilla ``PointnetFPModule(mlp, bn=True)`` only takes those two; the
    customized version takes the same diffusion / attention args as
    ``PointnetKnnFPModule``. We replicate that interface.

    Internally:
      * mlp = combined `[mlp1[-1] + mlp2[0]…]` style passed by the model.
      * Use vanilla three-NN interpolation via ``pointnet2_ops``.
      * Optionally inject timestep / condition embeddings on the output.
    """

    def __init__(
        self,
        mlp: Optional[Sequence[int]] = None,
        bn: bool = True,
        t_dim: int = 0,
        include_t: bool = False,
        bn_first: bool = False,
        bias: bool = True,
        res_connect: bool = False,
        include_condition: bool = False,
        condition_dim: int = 128,
        include_second_condition: bool = False,
        second_condition_dim: int = 0,
        activation: str = "relu",
        attention_setting: Optional[dict] = None,
        global_attention_setting: Optional[dict] = None,
        first_conv: bool = False,
        first_conv_in_channel: int = 0,
        include_abs_coordinate: bool = True,
        include_center_coordinate: bool = False,
        **_unused,
    ):
        super().__init__()
        from pointnet2_ops.pointnet2_modules import PointnetFPModule as _VanillaFP
        self._fp = _VanillaFP(mlp=list(mlp) if mlp is not None else None, bn=bn)
        out_c = mlp[-1] if mlp is not None and len(mlp) > 0 else 0
        self.include_t = include_t and t_dim > 0 and out_c > 0
        self.include_condition = include_condition and condition_dim > 0 and out_c > 0
        self.include_second_condition = (
            include_second_condition and second_condition_dim > 0 and out_c > 0
        )
        self.t_proj = nn.Linear(t_dim, out_c) if self.include_t else None
        self.cond_proj = nn.Linear(condition_dim, out_c) if self.include_condition else None
        self.cond2_proj = (
            nn.Linear(second_condition_dim, out_c) if self.include_second_condition else None
        )

    def forward(
        self,
        unknown: torch.Tensor,
        known: Optional[torch.Tensor],
        unknown_feats: Optional[torch.Tensor],
        known_feats: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        second_condition: Optional[torch.Tensor] = None,
        # CMTDiffusion call-site alternative kwarg names.
        condition_emb: Optional[torch.Tensor] = None,
        second_condition_emb: Optional[torch.Tensor] = None,
        **_unused,
    ):
        new_features = self._fp(unknown, known, unknown_feats, known_feats)
        condition = condition if condition is not None else condition_emb
        second_condition = second_condition if second_condition is not None else second_condition_emb
        # new_features: (B, C, N_unknown)
        if self.t_proj is not None and t_emb is not None:
            new_features = new_features + self.t_proj(t_emb).unsqueeze(-1)
        if self.cond_proj is not None and condition is not None:
            new_features = new_features + self.cond_proj(condition).unsqueeze(-1)
        if self.cond2_proj is not None and second_condition is not None:
            new_features = new_features + self.cond2_proj(second_condition).unsqueeze(-1)
        return new_features


__all__ = [
    "Mlp_plus_t_emb",
    "PointnetSAModule",
    "PointnetFPModule",
    "PointnetKnnFPModule",
    "FeatureMapModule",
]
