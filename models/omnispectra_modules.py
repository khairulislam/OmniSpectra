"""
Building blocks for OmniSpectra (models/omnispectra.py): patchers and decoder heads.
"""

from __future__ import annotations

import math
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
    """Per-pixel linear projection + masked mean pool. Simplest baseline."""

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


class FlattenPatcher(nn.Module):
    """ViT-style patch embedding: flatten the P pixels of a patch, one linear projection."""

    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(patch_size * in_channels, embed_dim)
        self.norm = LayerNorm(embed_dim)

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None, **kwargs) -> Tensor:
        if pixel_valid is not None:
            pixels = pixels * pixel_valid.unsqueeze(-1).to(pixels.dtype)  # invalid pixels -> 0
        return self.norm(self.proj(pixels.flatten(2)))                    # (B, T, P*C) -> (B, T, D)


class SpectraPatcher(nn.Module):
    """
    Per-pixel linear projection, depthwise Conv1d for local line-shape mixing,
    then masked mean pool. Optionally adds an intra-patch sinusoidal PE
    (Doppler-equivariant: centered log-lambda, invariant to redshift shifts)
    so the pooled token retains where within the patch a feature landed.
    """

    def __init__(self, in_channels: int, embed_dim: int, kernel_size: int = 5,
                 intra_patch_fourier: int = 0):
        super().__init__()
        self.proj = nn.Linear(in_channels, embed_dim)
        self.pixel_conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=kernel_size, padding=kernel_size // 2,
            groups=embed_dim,
        )
        self.act = nn.GELU()
        self.norm = LayerNorm(embed_dim)
        self.intra_patch_fourier = intra_patch_fourier
        if intra_patch_fourier > 0:
            omega = _log_spaced_omega(
                2 * intra_patch_fourier, min_period=1e-4, max_period=5e-3,
                device=torch.device('cpu'), dtype=torch.float32,
            )
            self.register_buffer('_intra_omega', omega)
            self.intra_pe_proj = nn.Linear(2 * intra_patch_fourier, embed_dim, bias=False)

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None,
                spectrum_lambda: Optional[Tensor] = None, **kwargs) -> Tensor:
        B, T, P, _ = pixels.shape
        x = self.proj(pixels)                                  # (B, T, P, D)

        if self.intra_patch_fourier > 0 and spectrum_lambda is not None:
            log_lam = spectrum_lambda.log().nan_to_num(0.0)
            if pixel_valid is not None:
                pv = pixel_valid.float()
                log_lam_bar = (log_lam * pv).sum(-1, keepdim=True) / pv.sum(-1, keepdim=True).clamp(min=1.0)
            else:
                log_lam_bar = log_lam.mean(-1, keepdim=True)
            rel_log = log_lam - log_lam_bar
            omega = self._intra_omega.to(dtype=rel_log.dtype)
            x = x + self.intra_pe_proj(sinusoidal_from_omega(rel_log, omega))

        if pixel_valid is not None:
            x = x * pixel_valid.float().unsqueeze(-1)
        BT, D = B * T, x.size(-1)
        x = self.pixel_conv(x.reshape(BT, P, D).permute(0, 2, 1)).permute(0, 2, 1).reshape(B, T, P, D)
        x = self.act(x)
        if pixel_valid is not None:
            pv = pixel_valid.float().unsqueeze(-1)
            x = (x * pv).sum(dim=2) / pv.sum(dim=2).clamp(min=1.0)
        else:
            x = x.mean(dim=2)
        return self.norm(x)


class SinusoidalPatcher(nn.Module):
    """
    Ablation: absolute-wavelength sinusoidal PE embedded per pixel before
    pooling (Shen et al. 2025-style), rather than attached to the token after
    pooling. Deliberately breaks Doppler equivariance; pair with
    pos_encoding="none" at the OmniSpectra level to avoid double-adding a PE.
    """

    def __init__(self, in_channels: int, embed_dim: int,
                 min_period_angstrom: float = 0.1, max_period_angstrom: float = 1e6):
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even for sinusoidal PE"
        self.proj = nn.Linear(in_channels, embed_dim)
        self.norm = LayerNorm(embed_dim)
        self._embed_dim = embed_dim
        self._min_period = min_period_angstrom
        self._max_period = max_period_angstrom

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None,
                spectrum_lambda: Optional[Tensor] = None, **kwargs) -> Tensor:
        B, T, P, _ = pixels.shape
        x = self.proj(pixels)

        if spectrum_lambda is not None:
            omega = _log_spaced_omega(
                self._embed_dim, self._min_period, self._max_period, pixels.device, pixels.dtype,
            )
            pe = sinusoidal_from_omega(spectrum_lambda.clamp(min=1.0), omega)
            x = x + pe

        if pixel_valid is not None:
            pv = pixel_valid.float().unsqueeze(-1)
            x = (x * pv).sum(dim=2) / pv.sum(dim=2).clamp(min=1.0)
        else:
            x = x.mean(dim=2)
        return self.norm(x)


class WavelengthAnchoredPatcher(nn.Module):
    """
    Reported patcher. Per-pixel projection, depthwise Conv1d for local line
    shape, then attention pooling with a single global learned query
    (content-based, shared across all patches/instruments; carries no patch
    or position index). Position is attached separately at the OmniSpectra
    level via `pos_encoding`.
    """

    # Pooling variants over the P pixels of a patch, all reducing (M, P, D) ->
    # (M, D) with a single learned query:
    #   "attn"       — nn.MultiheadAttention (reported model). Full q/k/v/out
    #                  projections; most expressive, ~80% of patcher runtime.
    #   "dotproduct" — softmax(q·xᵢ)·xᵢ with no projections. Same single-query
    #                  semantics, ~9x cheaper; the encoder/decoder supply the
    #                  representational mixing the k/v/out projections would.
    #   "gated"      — multi-head weight-only pooling: Linear(D→H) logits,
    #                  softmax over pixels, weighted sum within each of H feature
    #                  groups. Generalizes "dotproduct" (H=1); adds H as a knob.
    POOL_MODES = ("attn", "dotproduct", "gated")

    def __init__(self, in_channels: int, embed_dim: int, num_heads: int = 4,
                 dropout: float = 0.0, pool_mode: str = "attn",
                 pool_position_aware: bool = False, pool_position_freeze: bool = False):
        super().__init__()
        if pool_mode not in self.POOL_MODES:
            raise ValueError(f"pool_mode must be one of {self.POOL_MODES}, got {pool_mode!r}")
        self.pool_mode = pool_mode
        self.num_heads = num_heads
        self.in_proj = nn.Sequential(nn.Linear(in_channels, embed_dim), nn.GELU())
        self.pixel_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm = LayerNorm(embed_dim)
        if pool_mode == "attn":
            self.query = nn.Parameter(torch.randn(1, 1, 1, embed_dim) * 0.02)
            self.attn = nn.MultiheadAttention(
                embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True,
            )
        elif pool_mode == "dotproduct":
            self.query = nn.Parameter(torch.randn(embed_dim) * 0.02)
        else:  # "gated"
            if embed_dim % num_heads != 0:
                raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
            self.score = nn.Linear(embed_dim, num_heads)

        # A-lite (position-conditioned pooling query). Checkpoint-safe: only added
        # when pool_position_aware; absent modules are simply not in old state_dicts.
        # Pool weight becomes softmax_i( (q_0 + W·PE(u_i))ᵀ x_i / √D ), V = x_i unchanged
        #. W is zero-initialized so the
        # position term starts inert — the model begins as the exact baseline. For the
        # paired R1 baseline, construct with pool_position_aware=True AND
        # pool_position_freeze=True so RNG matches R2 while the term stays exactly zero.
        self.pool_position_aware = pool_position_aware
        if pool_position_aware:
            if pool_mode != "dotproduct":
                raise ValueError("pool_position_aware is only supported for pool_mode='dotproduct'")
            # PE(u_i) = [u_i], the raw scalar intra-patch coordinate (§4.5). q_0 supplies
            # the bias, so no constant term and bias=False.
            self.pos_proj = nn.Linear(1, embed_dim, bias=False)
            nn.init.zeros_(self.pos_proj.weight)
            if pool_position_freeze:
                self.pos_proj.weight.requires_grad_(False)
        # Opt-in instrumentation for visualization; no effect on the default path.
        self.store_attn = False
        self.last_attn: Optional[Tensor] = None
        # "gated" has H independent per-pixel softmaxes (one per channel group);
        # last_attn averages them for a single-number-per-pixel summary, which
        # hides disagreement between heads. last_attn_per_head keeps the H
        # distributions separate for callers that need the real mechanism
        # (e.g. picking the one head that spotlights a given feature).
        self.last_attn_per_head: Optional[Tensor] = None

    def forward(self, pixels: Tensor, pixel_valid: Optional[Tensor] = None,
                spectrum_lambda: Optional[Tensor] = None, **kwargs) -> Tensor:
        """
        pixels:          (B, T, P, C) dense mode, or (N, P, C) packed mode (N valid
                         tokens, variable P_local — used by OmniNative's sparse
                         packed-token path; unused by OmniSpectra).
        pixel_valid:     (B, T, P) or (N, P).
        spectrum_lambda: (B, T, P) per-pixel wavelength (Å); required only when
                         pool_position_aware, to form the intra-patch coordinate.

        Returns: (B, T, D) in dense mode, (N, D) in packed mode.
        """
        packed = pixels.dim() == 3
        if packed:
            pixels = pixels.unsqueeze(0)                        # (1, N, P, C)
            if pixel_valid is not None:
                pixel_valid = pixel_valid.unsqueeze(0)
            if spectrum_lambda is not None:
                spectrum_lambda = spectrum_lambda.unsqueeze(0)

        B, T, P, C = pixels.shape
        x = self.in_proj(pixels)                               # (B, T, P, D)
        if pixel_valid is not None:
            x = x * pixel_valid.float().unsqueeze(-1)
        BT, D = B * T, x.size(-1)
        x = self.pixel_conv(x.reshape(BT, P, D).permute(0, 2, 1)).permute(0, 2, 1).reshape(B, T, P, D)
        if pixel_valid is not None:
            x = x * pixel_valid.float().unsqueeze(-1)

        pv_flat = pixel_valid.reshape(BT, P) if pixel_valid is not None else None
        u_flat = None
        if self.pool_position_aware and spectrum_lambda is not None:
            u_flat = self._intra_patch_coord(spectrum_lambda).reshape(BT, P)
        pooled = self.norm(self._pool(x.reshape(BT, P, D), pv_flat, u_flat).reshape(B, T, D))
        if self.store_attn and self.last_attn is not None:
            self.last_attn = self.last_attn.reshape(B, T, P)
        if self.store_attn and self.last_attn_per_head is not None:
            self.last_attn_per_head = self.last_attn_per_head.reshape(B, T, P, -1)
        return pooled.squeeze(0) if packed else pooled

    @staticmethod
    def _intra_patch_coord(spectrum_lambda: Tensor) -> Tensor:
        """Mask-stable normalized intra-patch coordinate u_i ∈ [-1, 1] per pixel
       . Center/halfwidth are taken over
        *geometrically present* pixels (spectrum_lambda > 0; collator padding is 0),
        so u_i does not depend on the bad-pixel quality mask. Absent pixels and
        zero-span (single-present-pixel) patches map to u = 0.

        spectrum_lambda: (B, T, P). Returns: (B, T, P).
        """
        present = spectrum_lambda > 0
        log_lam = torch.log(spectrum_lambda.clamp(min=1.0))
        neg_inf = torch.full_like(log_lam, float("-inf"))
        pos_inf = torch.full_like(log_lam, float("inf"))
        lam_max = torch.where(present, log_lam, neg_inf).max(dim=-1).values      # (B, T)
        lam_min = torch.where(present, log_lam, pos_inf).min(dim=-1).values      # (B, T)
        center = ((lam_min + lam_max) * 0.5).unsqueeze(-1)                       # (B, T, 1)
        halfwidth = ((lam_max - lam_min) * 0.5).clamp(min=1e-6).unsqueeze(-1)
        u = ((log_lam - center) / halfwidth).clamp(-1.0, 1.0)                    # (B, T, P)
        # Absent pixels (and any inf/nan from fully-padded patches) → 0.
        u = torch.where(present, u, torch.zeros_like(u))
        return torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)

    def _pool(self, x: Tensor, pixel_valid: Optional[Tensor],
              u: Optional[Tensor] = None) -> Tensor:
        """Reduce (M, P, D) -> (M, D) over pixels using the selected pool_mode.

        pixel_valid: (M, P) bool (True = real pixel) or None. Fully padded rows
        are unmasked (attend to all) to keep softmax finite; their result is
        multiplied out downstream by patch_valid.
        u:           (M, P) intra-patch coordinate for A-lite position-conditioned
        pooling (dotproduct only); None disables it.
        """
        M, P, D = x.shape
        key_padding_mask = None
        if pixel_valid is not None:
            key_padding_mask = ~pixel_valid.bool()             # (M, P) True = pad
            all_pad = key_padding_mask.all(dim=-1)
            if all_pad.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_pad] = False

        if self.pool_mode == "attn":
            q = self.query.view(1, 1, D).expand(M, 1, D)
            # Flash Attention 3 rejects q_len=1 with variable k_len; force math backend.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                pooled, attn_w = self.attn(
                    q, x, x, key_padding_mask=key_padding_mask, need_weights=self.store_attn,
                )
            if self.store_attn and attn_w is not None:
                self.last_attn = attn_w.reshape(M, P).detach()
            return pooled.squeeze(1)

        # Weight-only pooling ("dotproduct" / "gated"): softmax over pixels, no
        # k/v/out projections.
        if self.pool_mode == "dotproduct":
            # A-lite: position-conditioned query q_i = q_0 + W·PE(u_i), V = x (unchanged).
            # With W zero-initialized, q_i = q_0 and this is exactly the baseline.
            q = self.query.view(1, 1, D)                       # (1, 1, D)
            if self.pool_position_aware and u is not None:
                q = q + self.pos_proj(u.unsqueeze(-1))         # (M, P, D)
            logits = (x * q).sum(-1, keepdim=True) / (D ** 0.5)  # (M, P, 1)
        else:  # "gated"
            logits = self.score(x)                             # (M, P, H)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask.unsqueeze(-1), float("-inf"))
        w = torch.softmax(logits, dim=1)                       # (M, P, G)
        G = w.size(-1)
        if G == 1:
            pooled = (w * x).sum(1)                            # (M, D)
        else:
            pooled = torch.einsum("mpg,mpgd->mgd", w, x.view(M, P, G, D // G)).reshape(M, D)
        if self.store_attn:
            self.last_attn = w.mean(-1).reshape(M, P).detach()
            self.last_attn_per_head = w.reshape(M, P, G).detach()
        return pooled


# ============================================================================
# DECODER — cross-attention over encoder tokens + implicit Fourier field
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
        decoder_block_type: str = "transformer",
        head_type: str = "mlp",
        hard_cutoff: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_fourier_features = num_fourier_features
        self.out_dim = out_dim
        self.head_type = head_type
        self.hard_cutoff = hard_cutoff

        if decoder_block_type not in ("transformer", "linear"):
            raise ValueError(f"decoder_block_type must be 'transformer' or 'linear', got {decoder_block_type!r}")
        if head_type not in ("mlp", "linear_coord"):
            raise ValueError(f"head_type must be 'mlp' or 'linear_coord', got {head_type!r}")

        self.q_norm = LayerNorm(embed_dim)
        self.c_norm = LayerNorm(embed_dim)
        if decoder_block_type == "linear":
            self.decoder_blocks = nn.ModuleList([
                LinearDecoderBlock(embed_dim, mlp_ratio=4.0, dropout=dropout)
                for _ in range(num_decoder_layers)
            ])
        else:
            self.decoder_blocks = nn.ModuleList([
                Block(embed_dim, num_heads, mlp_ratio=4.0, drop=dropout)
                for _ in range(num_decoder_layers)
            ])
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        if head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(embed_dim + 2 * num_fourier_features, embed_dim), nn.GELU(),
                nn.Linear(embed_dim, embed_dim), nn.GELU(),
                nn.Linear(embed_dim, out_dim),
            )
        else:
            # 'linear_coord': the context predicts Fourier coefficients; the query
            # coordinate only ever enters linearly. See forward() for why this makes
            # the output band-limited by construction.
            self.coeff = nn.Sequential(
                nn.Linear(embed_dim, embed_dim), nn.GELU(),
                nn.Linear(embed_dim, embed_dim), nn.GELU(),
                nn.Linear(embed_dim, out_dim * 2 * num_fourier_features),
            )
            self.dc = nn.Linear(embed_dim, out_dim)
            nn.init.trunc_normal_(self.coeff[-1].weight, std=0.02)
            nn.init.zeros_(self.coeff[-1].bias)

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
            if self.hard_cutoff:
                ff = self._truncate(ff, omega, sl_pp)

        if self.head_type == "linear_coord":
            # Nonlinear in the context, linear in the coordinate: the context
            # predicts Fourier coefficients, and λ enters only through the (gated)
            # basis. Since no nonlinearity is ever applied as a function of λ, the
            # output is a linear combination of gated basis functions and cannot
            # contain frequencies the basis does not carry — it is band-limited by
            # construction. The 'mlp' head has no such guarantee: its nonlinearity
            # regenerates harmonics from in-band channels. Re-derived 2026-07-29 on
            # omnispectra_gated_hybrid_pe over 7524 SEGUE patches
            # (tests/lsf_verification/lsf_truncation_test.py): sub-LSF power falls
            # from 5.61% to 3.42% (median) when the basis is hard-truncated, so
            # ~61% of it survives removal of 100% of the sub-LSF input and is
            # manufactured by the head. An earlier comment here claimed ~93%; that
            # figure did not reproduce on this checkpoint.
            coef = self.coeff(attended).view(
                B, T_q, self.out_dim, 2 * self.num_fourier_features)
            out = torch.einsum('btpf,btof->btpo', ff, coef)            # (B, T_q, P, out)
            return out + self.dc(attended).unsqueeze(-2)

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

    def _truncate(self, ff: Tensor, omega: Tensor, sigma_pp: Tensor) -> Tensor:
        """Zero every Fourier channel above the instrument cutoff
        ω_c = sqrt(2 ln 2)/σ (the 50% point of the Gaussian gate), so the basis
        carries *exactly* zero energy at scales the instrument cannot resolve.
        The Gaussian gate alone only attenuates, leaving a tail."""
        sig = sigma_pp.unsqueeze(-1)                                   # (B, T_q, P, 1)
        omega_c = torch.where(
            sig > 0,
            math.sqrt(2 * math.log(2)) / sig.clamp(min=1e-12),
            torch.full_like(sig, float('inf')),
        )
        keep = (omega.view(*(1,) * (ff.ndim - 1), -1) <= omega_c).to(ff.dtype)
        mask = torch.zeros_like(ff)
        mask[..., 0::2] = keep
        mask[..., 1::2] = keep
        return ff * mask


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
