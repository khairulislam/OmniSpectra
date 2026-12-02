"""
Building blocks for OmniSpectra (models/omnispectra.py): patchers and decoder heads.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.modules import Block, LayerNorm
from models.spectral_encodings import _log_spaced_omega, sinusoidal_from_omega, apply_lsf_attenuation


# ============================================================================
# PATCHERS — pixels-per-patch -> one token
# ============================================================================

class LinearPatcher(nn.Module):
    """Ablation tokenizer: per-pixel linear projection + masked mean pool."""

    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_channels, embed_dim)
        self.norm = LayerNorm(embed_dim)

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None, **kwargs) -> Tensor:
        x = self.proj(pixels)                                  # (B, T, P, D)
        if pixel_valid is not None:
            pv = pixel_valid.float().unsqueeze(-1)
            x = (x * pv).sum(dim=2) / pv.sum(dim=2).clamp(min=1.0)
        else:
            x = x.mean(dim=2)
        return self.norm(x)


class WavelengthAnchoredPatcher(nn.Module):
    """
    Attention-pooled patch tokenizer. Per-pixel projection, depthwise Conv1d for
    local line shape, then content-based weight-only pooling over the pixels of a
    patch: Linear(D -> H) logits, softmax over pixels, weighted sum within each of
    H feature groups. The scorer is shared across all patches and instruments and
    carries no patch or position index. Position is attached separately at the
    OmniSpectra level via `pos_encoding`.
    """

    def __init__(self, in_channels: int, embed_dim: int, num_heads: int = 4):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        self.in_proj = nn.Sequential(nn.Linear(in_channels, embed_dim), nn.GELU())
        self.pixel_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm = LayerNorm(embed_dim)
        self.score = nn.Linear(embed_dim, num_heads)

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None, **kwargs) -> Tensor:
        """
        pixels:      (B, T, P, C)
        pixel_valid: (B, T, P), True for valid pixels.
        Returns:     (B, T, D)
        """
        B, T, P, _ = pixels.shape
        x = self.in_proj(pixels)                               # (B, T, P, D)
        if pixel_valid is not None:
            x = x * pixel_valid.float().unsqueeze(-1)
        BT, D = B * T, x.size(-1)
        x = self.pixel_conv(x.reshape(BT, P, D).permute(0, 2, 1)).permute(0, 2, 1)  # (BT, P, D)
        if pixel_valid is not None:
            x = x * pixel_valid.reshape(BT, P, 1).float()

        logits = self.score(x)                                 # (BT, P, H)
        if pixel_valid is not None:
            pad = ~pixel_valid.reshape(BT, P).bool()
            # Fully padded rows attend uniformly to keep the softmax finite; their
            # result is discarded downstream via patch_valid.
            pad = pad & ~pad.all(dim=-1, keepdim=True)
            logits = logits.masked_fill(pad.unsqueeze(-1), float("-inf"))
        w = torch.softmax(logits, dim=1)                       # (BT, P, H)
        H = w.size(-1)
        pooled = torch.einsum("mph,mphd->mhd", w, x.view(BT, P, H, D // H)).reshape(BT, D)
        return self.norm(pooled.reshape(B, T, D))


# ============================================================================
# DECODERS — cross-attention over encoder tokens (+ implicit Fourier field)
# ============================================================================

class LinearDecoderBlock(nn.Module):
    """Lightweight decoder refinement block: linear projection + activation, no attention."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm = LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        return x + self.net(self.norm(x))


class ImplicitContinuousDecoder(nn.Module):
    """
    Reconstructs flux at arbitrary wavelength resolution: patch-level context
    via cross-attention over encoder tokens, combined with per-pixel Fourier
    features of the query coordinate, optionally attenuated by the
    instrument's LSF (a closed-form Gaussian gate, in the same family as
    Integrated Positional Encoding).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        out_dim: int = 1,
        num_fourier_features: int = 64,
        fourier_period_min: float = 1e-4,
        fourier_period_max: float = 1.0,
        dropout: float = 0.0,
        num_decoder_layers: int = 0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_fourier_features = num_fourier_features
        self.out_dim = out_dim

        self.q_norm = LayerNorm(embed_dim)
        self.c_norm = LayerNorm(embed_dim)
        self.decoder_blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio=4.0, drop=dropout)
            for _ in range(num_decoder_layers)
        ])
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim + 2 * num_fourier_features, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, out_dim),
        )

        omega = _log_spaced_omega(
            2 * num_fourier_features, fourier_period_min, fourier_period_max,
            torch.device('cpu'), torch.float32,
        )
        self.register_buffer('_omega', omega)

    def fourier_features(self, log_lambda: Tensor) -> Tensor:
        return sinusoidal_from_omega(log_lambda, self._omega.to(dtype=log_lambda.dtype))

    def forward(
        self,
        query_pixel_lambda: Tensor,
        query_emb: Tensor,
        context: Tensor,
        context_attn_mask: Optional[Tensor] = None,
        sigma_log: Optional[Tensor] = None,
        query_valid: Optional[Tensor] = None,
    ) -> Tensor:
        """
        query_pixel_lambda: (B, T_q, P) per-pixel wavelengths for each query patch.
        query_emb:          (B, T_q, D) decoder-side positional query.
        context:             (B, T_k, D) encoder output (projected to decoder width).
        context_attn_mask:  (B, T_k) True for valid context patches.
        query_valid:        (B, T_q) True for non-padding query patches.
        sigma_log:          (B, T_q) per-patch LSF sigma/lambda; if given, Fourier
                             features above the LSF Nyquist are attenuated.
        Returns: (B, T_q, P, out_dim).
        """
        B, T_q, P = query_pixel_lambda.shape
        q = self.q_norm(query_emb)
        c = self.c_norm(context)
        key_padding_mask = (~context_attn_mask.bool()) if context_attn_mask is not None else None
        if key_padding_mask is not None:
            all_ctx_masked = key_padding_mask.all(dim=-1)
            if all_ctx_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_ctx_masked] = False
        attended, _ = self.cross_attn(q, c, c, key_padding_mask=key_padding_mask, need_weights=False)

        if self.decoder_blocks:
            blk_mask = None
            if query_valid is not None:
                blk_mask = torch.zeros(
                    query_valid.shape[0], 1, 1, query_valid.shape[1],
                    device=attended.device, dtype=attended.dtype,
                )
                has_any_valid = query_valid.any(dim=-1)
                safe_mask = query_valid | ~has_any_valid.unsqueeze(-1)
                blk_mask.masked_fill_(~safe_mask[:, None, None, :], torch.finfo(attended.dtype).min)
            for blk in self.decoder_blocks:
                attended = blk(attended, attn_mask=blk_mask)

        per_pixel_log_lambda = torch.log(query_pixel_lambda.clamp(min=1.0))
        ff = self.fourier_features(per_pixel_log_lambda)                      # (B, T_q, P, 2F)

        if sigma_log is not None:
            sl = sigma_log.nan_to_num(0.0).clamp(min=0.0)
            sl_pp = sl.unsqueeze(-1).expand(B, T_q, P)
            omega = self._omega.to(dtype=ff.dtype)
            ff = apply_lsf_attenuation(ff, omega, sl_pp)

        # The first head layer factorizes exactly over the P (pixel) axis.
        # head[0]([attended; ff]) = attended @ W_a^T + ff @ W_f^T + b, where the
        # (D+2F)-wide input weight splits as W = [W_a | W_f] at column D (the
        # concat order is [attended, ff]). `attended` is constant across P, so
        # its projection is computed once per patch and broadcast — identical
        # result, ~P× less work on that term, and no (B,T_q,P,D+2F) concat
        # tensor. Weights are indexed from the existing nn.Sequential, so
        # checkpoints load unchanged. GELU blocks factoring later layers.
        fc0 = self.head[0]
        D = self.embed_dim
        proj_ctx = F.linear(attended, fc0.weight[:, :D], fc0.bias)            # (B, T_q, D)
        h = F.linear(ff, fc0.weight[:, D:])                                   # (B, T_q, P, D)
        h = h + proj_ctx.unsqueeze(-2)
        for layer in self.head[1:]:
            h = layer(h)
        return h


class SimpleCrossAttnDecoder(nn.Module):
    """
    Ablation: cross-attention decoder without Fourier features. Predicts one
    value per query patch, broadcast across its pixels (a step function) —
    architecturally incapable of sub-patch variation regardless of training.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        out_dim: int = 1,
        dropout: float = 0.0,
        num_decoder_layers: int = 0,
    ):
        super().__init__()
        self.q_norm = LayerNorm(embed_dim)
        self.c_norm = LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        self.decoder_blocks = nn.ModuleList([
            LinearDecoderBlock(embed_dim, mlp_ratio=4.0, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, out_dim),
        )

    def forward(
        self,
        query_emb: Tensor,
        context: Tensor,
        context_attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        q = self.q_norm(query_emb)
        c = self.c_norm(context)
        key_padding_mask = (~context_attn_mask.bool()) if context_attn_mask is not None else None
        if key_padding_mask is not None:
            all_ctx_masked = key_padding_mask.all(dim=-1)
            if all_ctx_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_ctx_masked] = False
        attended, _ = self.cross_attn(q, c, c, key_padding_mask=key_padding_mask, need_weights=False)
        for blk in self.decoder_blocks:
            attended = blk(attended)
        return self.head(attended)
