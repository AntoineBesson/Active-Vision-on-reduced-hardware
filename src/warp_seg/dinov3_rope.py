"""DINOv3 ViT-S/16 with scene-coordinate RoPE (plan 2026-12-18, Task 2).

Wraps timm's ``vit_small_patch16_dinov3`` (``Eva`` with DINOv3 RoPE). The
pretrained patch embedding, prefix tokens (CLS + 4 registers) and blocks are
used untouched; only the RoPE coordinates change: instead of the uniform
``centered`` grid, each patch token gets the scene coordinate ``(y, x)`` in
``[-1, 1]`` of its centre in the unwarped frame. With a uniform warp these are
exactly DINOv3's own coordinates (``normalize_coords='separate'``), so the
branch reproduces the stock model (``tests/test_warp_seg.py``).

The RoPE periods stay FP32 when the model is cast to half (timm rebuilds them
in ``RotaryEmbeddingDinoV3._apply``); the sin/cos table is computed in FP32
from the coordinates and only the rotated queries/keys are cast.

Optional EoMT-style queries (Kerssies et al., CVPR 2025): ``num_queries``
learned tokens are inserted after the prefix tokens for the last
``query_blocks`` blocks. They get an identity rotation (sin 0, cos 1).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

__all__ = ["DINOv3SceneRoPE", "default_taps"]


def default_taps(depth: int) -> Tuple[int, ...]:
    """1-based blocks tapped for the FPN: ``{L/2, 3L/4, L}`` (``{6, 9, 12}`` for 12)."""
    return tuple(sorted({max(1, round(depth / 2)), max(1, round(3 * depth / 4)), depth}))


class DINOv3SceneRoPE(nn.Module):
    def __init__(
        self,
        depth: int = 12,
        taps: Optional[Sequence[int]] = None,
        pretrained: bool = False,
        model_name: str = "vit_small_patch16_dinov3",
        checkpoint_path: Optional[str] = None,
        num_queries: int = 0,
        query_blocks: int = 4,
        scale_embed: bool = True,
    ):
        super().__init__()
        import timm  # optional dependency, only needed for this model

        kw = {"pretrained": pretrained, "num_classes": 0}
        if checkpoint_path:
            kw["pretrained_cfg_overlay"] = {"file": checkpoint_path}
        vit = timm.create_model(model_name, **kw)
        full_depth = len(vit.blocks)
        if not 1 <= depth <= full_depth:
            raise ValueError(f"depth {depth} outside 1..{full_depth}")
        vit.blocks = vit.blocks[:depth]  # pruned neck: the first `depth` pretrained blocks
        self.vit = vit
        self.depth = int(depth)
        self.dim = int(vit.embed_dim)
        self.patch = int(vit.patch_embed.patch_size[0])
        self.npt = int(vit.num_prefix_tokens)
        self.taps = tuple(taps) if taps is not None else default_taps(depth)
        if any(not 1 <= t <= depth for t in self.taps):
            raise ValueError(f"taps {self.taps} outside 1..{depth}")
        # zero-init projection of the per-token (log s_y, log s_x): no shock at step 0
        self.scale_proj = nn.Linear(2, self.dim) if scale_embed else None
        if self.scale_proj is not None:
            nn.init.zeros_(self.scale_proj.weight)
            nn.init.zeros_(self.scale_proj.bias)
        self.num_queries = int(num_queries)
        self.query_blocks = int(query_blocks)
        if self.num_queries:
            if not 1 <= self.query_blocks <= depth:
                raise ValueError(f"query_blocks {query_blocks} outside 1..{depth}")
            self.queries = nn.Parameter(torch.zeros(1, self.num_queries, self.dim))
            nn.init.trunc_normal_(self.queries, std=0.02)

    def rope_table(self, coords: torch.Tensor) -> torch.Tensor:
        """``(N, 2)`` scene coordinates (``(y, x)``, ``[-1, 1]``) -> ``(N, 2 * head_dim)``
        concatenated ``[sin, cos]`` table in FP32, DINOv3's own formula."""
        if coords.dim() == 3:  # per-sample coordinates (B, N, 2) -> (B, 1, N, 2 * head_dim)
            b, n, _ = coords.shape
            sin, cos = self.vit.rope._get_pos_embed_from_coords(coords.float().reshape(b * n, 2))
            return torch.cat([sin, cos], dim=-1).reshape(b, 1, n, -1)
        sin, cos = self.vit.rope._get_pos_embed_from_coords(coords.float())
        return torch.cat([sin, cos], dim=-1)

    def forward(
        self,
        image: torch.Tensor,
        coords: torch.Tensor,
        token_log_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """``image`` (B, 3, h, w), already normalised; ``coords`` (h/16 * w/16, 2).

        Returns the tapped feature maps ``(B, D, h/16, w/16)`` (final norm applied)
        and the query tokens after the last block (``None`` without queries)."""
        vit = self.vit
        x = vit.patch_embed(image)  # (B, Ht, Wt, D) with dynamic_img_size
        b, ht, wt, d = x.shape
        x = x.reshape(b, ht * wt, d)
        if self.scale_proj is not None and token_log_scale is not None:
            sp = self.scale_proj(token_log_scale.to(x.dtype))
            x = x + (sp if sp.dim() == 3 else sp[None])
        prefix = []
        if vit.cls_token is not None:
            prefix.append(vit.cls_token.expand(b, -1, -1))
        if vit.reg_token is not None:
            prefix.append(vit.reg_token.expand(b, -1, -1))
        x = torch.cat(prefix + [x], dim=1)
        x = vit.norm_pre(x)
        rope = self.rope_table(coords)
        first_q = self.depth - self.query_blocks if self.num_queries else self.depth + 1
        taps: List[torch.Tensor] = []
        for i, blk in enumerate(vit.blocks):
            if self.num_queries and i == first_q:
                q = self.queries.to(x.dtype).expand(b, -1, -1)
                x = torch.cat([x[:, : self.npt], q, x[:, self.npt:]], dim=1)
                ident = rope.new_zeros(*rope.shape[:-2], self.num_queries, rope.shape[-1])
                ident[..., rope.shape[-1] // 2:] = 1.0  # sin 0, cos 1: no rotation
                rope = torch.cat([ident, rope], dim=-2)
            x = blk(x, rope=rope)
            if (i + 1) in self.taps:
                nq = self.num_queries if (self.num_queries and i >= first_q) else 0
                p = vit.norm(x[:, self.npt + nq:])
                taps.append(p.transpose(1, 2).reshape(b, d, ht, wt))
        queries = None
        if self.num_queries:
            queries = vit.norm(x[:, self.npt: self.npt + self.num_queries])
        return taps, queries
