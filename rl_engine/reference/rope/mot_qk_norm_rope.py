# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""References for BAGEL's routed per-head Q/K RMSNorm followed by NeoX RoPE.

``MotQkNormRopeReferenceOp`` is the independent FP64 gold. It computes every
step in FP64, from its own FP64 cos/sin table for und or actual BF16 tables
for gen. With ``declared_casts=True``
(the default) it rounds to BF16 at exactly the cast boundaries the strict
profile declares, using a straight-through rounding so gradients stay FP64.

``NativeMotQkNormRopeOp`` is the eager baseline: BAGEL train/prefill or gen
inference depending on the selected call-wide profile.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.mot_qk_norm_rope import (
    BAGEL_RMS_EPS,
    BAGEL_ROPE_THETA,
    HEAD_DIM,
    bagel_rope_tables,
    mot_qk_norm_rope_profile_id,
    validate_mot_qk_norm_rope,
    validate_mot_qk_norm_rope_tables,
)


def _round_bf16(value: Tensor) -> Tensor:
    """Round to the nearest BF16 value but pass the FP64 gradient through."""
    return value + (value.to(torch.bfloat16).to(value.dtype) - value).detach()


def _rotate(low: Tensor, high: Tensor, cos: Tensor, sin: Tensor, cast) -> Tensor:
    out_low = cast(cast(low * cos) + cast(-high * sin))
    out_high = cast(cast(high * cos) + cast(low * sin))
    return torch.cat((out_low, out_high), dim=-1)


class MotQkNormRopeReferenceOp:
    """FP64 reference; returns FP64 query and key."""

    op_class = "elementwise"

    def __init__(self, *, declared_casts: bool = True, profile: str = "und") -> None:
        self.declared_casts = declared_casts
        self.profile_id = mot_qk_norm_rope_profile_id(profile)
        self.profile = profile

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        und_query_weight: Tensor,
        gen_query_weight: Tensor,
        und_key_weight: Tensor,
        gen_key_weight: Tensor,
        positions: Tensor,
        und_indices: Tensor,
        gen_indices: Tensor,
        *,
        eps: float = BAGEL_RMS_EPS,
        theta: float = BAGEL_ROPE_THETA,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        allowed_dtypes = (torch.bfloat16, torch.float32, torch.float64)
        routes = validate_mot_qk_norm_rope(
            query,
            key,
            und_query_weight,
            gen_query_weight,
            und_key_weight,
            gen_key_weight,
            positions,
            und_indices,
            gen_indices,
            eps,
            theta,
            allowed_dtypes=allowed_dtypes,
        )
        cast = _round_bf16 if self.declared_casts else (lambda value: value)
        intermediate = cast if self.profile == "und" else (lambda value: value)
        half = HEAD_DIM // 2
        if cos is None and sin is None and self.declared_casts and self.profile == "gen":
            # Use the exact BF16 table contract; only norm/rotation arithmetic is FP64.
            cos, sin = bagel_rope_tables(routes.positions, theta)
            cos, sin = cos.double(), sin.double()
        elif cos is None and sin is None:
            exponent = torch.arange(0, HEAD_DIM, 2, dtype=torch.float64, device=query.device)
            inv_freq = 1.0 / (float(theta) ** (exponent / HEAD_DIM))
            angle = routes.positions.to(torch.float64).unsqueeze(-1) * inv_freq
            cos, sin = angle.cos(), angle.sin()
        else:
            table_dtypes = allowed_dtypes if self.declared_casts else (torch.float64,)
            if self.declared_casts and self.profile == "gen":
                table_dtypes = (torch.bfloat16,)
            cos, sin = validate_mot_qk_norm_rope_tables(
                cos, sin, query.shape[0], query.device, allowed_dtypes=table_dtypes
            )
            cos, sin = cos.to(torch.float64), sin.to(torch.float64)
        if self.declared_casts:
            cos = cos.to(torch.bfloat16).to(torch.float64)
            sin = sin.to(torch.bfloat16).to(torch.float64)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        is_gen = (routes.route == 1).view(-1, 1, 1)

        outputs = []
        for x, und_weight, gen_weight in (
            (query, und_query_weight, gen_query_weight),
            (key, und_key_weight, gen_key_weight),
        ):
            x = x.to(torch.float64)
            rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + float(eps))
            normalized = intermediate(x * rstd)
            weight = torch.where(is_gen, gen_weight.to(torch.float64), und_weight.to(torch.float64))
            y = intermediate(weight * normalized)
            rotated = _rotate(y[..., :half], y[..., half:], cos, sin, intermediate)
            outputs.append(cast(rotated) if self.profile == "gen" else rotated)
        return outputs[0], outputs[1]


class NativeMotQkNormRopeOp:
    """Eager baseline that follows BAGEL's selected PyTorch path."""

    op_class = "elementwise"

    def __init__(self, *, profile: str = "und") -> None:
        self.profile_id = mot_qk_norm_rope_profile_id(profile)
        self.profile = profile

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        und_query_weight: Tensor,
        gen_query_weight: Tensor,
        und_key_weight: Tensor,
        gen_key_weight: Tensor,
        positions: Tensor,
        und_indices: Tensor,
        gen_indices: Tensor,
        *,
        eps: float = BAGEL_RMS_EPS,
        theta: float = BAGEL_ROPE_THETA,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        routes = validate_mot_qk_norm_rope(
            query,
            key,
            und_query_weight,
            gen_query_weight,
            und_key_weight,
            gen_key_weight,
            positions,
            und_indices,
            gen_indices,
            eps,
            theta,
        )

        def rms_norm(x: Tensor, weight: Tensor) -> Tensor:  # Qwen2RMSNorm.forward
            hidden = x.to(torch.float32)
            variance = hidden.pow(2).mean(-1, keepdim=True)
            hidden = hidden * torch.rsqrt(variance + eps)
            return weight * hidden.to(x.dtype)

        normalized = []
        for x, und_weight, gen_weight in (
            (query, und_query_weight, gen_query_weight),
            (key, und_key_weight, gen_key_weight),
        ):
            if self.profile == "gen":
                x = x.float()
            out = x.new_zeros(x.shape)
            out[routes.und_indices] = rms_norm(x[routes.und_indices], und_weight)
            out[routes.gen_indices] = rms_norm(x[routes.gen_indices], gen_weight)
            normalized.append(out)

        if cos is None and sin is None:
            cos, sin = bagel_rope_tables(routes.positions, theta, dtype=query.dtype)
        else:
            cos, sin = validate_mot_qk_norm_rope_tables(
                cos, sin, query.shape[0], query.device, allowed_dtypes=(query.dtype,)
            )
        cos = torch.cat((cos, cos), dim=-1).unsqueeze(1)
        sin = torch.cat((sin, sin), dim=-1).unsqueeze(1)

        def rotate_half(x: Tensor) -> Tensor:
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        q, k = normalized
        return (
            ((q * cos) + (rotate_half(q) * sin)).to(query.dtype),
            ((k * cos) + (rotate_half(k) * sin)).to(key.dtype),
        )


__all__ = ["MotQkNormRopeReferenceOp", "NativeMotQkNormRopeOp"]
