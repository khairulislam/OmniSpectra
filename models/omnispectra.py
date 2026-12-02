"""
OmniSpectra — a masked autoencoder for multi-instrument astronomical spectra,
in which positional encoding and reconstruction are defined on the physical
coordinate lambda rather than on pixel or patch index.

Positional encoding is a patcher-independent choice
(`pos_encoding = "log_lambda" | "log_lambda_hybrid" | "index" | "none"`), so
wavelength-anchored position can be compared against index-based position with
everything else held fixed.
"""

from __future__ import annotations

import math
from typing import Optional

import lightning as L
import torch
import torch.nn as nn
from torch import Tensor

from models.modules import (
    Block,
    LayerNorm,
    _init_by_depth,
    create_attention_mask,
)
from models.spectral_encodings import (
    _log_spaced_omega,
    sinusoidal_from_omega,
)
from models.omnispectra_modules import (
    LinearPatcher as _LinearPatcher,
    SpectraPatcher,
    SinusoidalPatcher,
    FlattenPatcher,
    WavelengthAnchoredPatcher,
    ImplicitContinuousDecoder,
    SimpleCrossAttnDecoder,
)


# ============================================================================
# 1. PATCHERS — pixels-per-patch -> one token (see models/omnispectra_modules.py)
# ============================================================================


# ============================================================================
# 2. POSITIONAL ENCODING — the central ablation axis
# ----------------------------------------------------------------------------
# Supported modes, independent of patcher choice:
#   "log_lambda"      — sinusoid of log(lambda) - log(lambda_0), a fixed
#                  global anchor, ADDED to the token. Grid-invariant: the
#                  same physical wavelength produces the same code regardless
#                  of instrument. Reported model's setting.
#   "index"           — learned embedding indexed by patch rank (standard
#                  ViT/BERT/Perceiver-style absolute position). Conflates
#                  physical wavelength with instrument-specific pixel
#                  density; this is the competitor the paper's central claim
#                  is measured against.
#   "none"            — no positional signal added. Lower-bound ablation.
#   "log_lambda_rope" — same log(lambda) - log(lambda_0) anchor, but injected
#                  ONLY as a rotation of encoder self-attention queries/keys
#                  (see apply_rope in models/modules.py), never added to the
#                  token. A shared redshift shift of an object's spectrum is
#                  then an additive constant on every patch's position, which
#                  cancels out of the pairwise differences attention actually
#                  sees. This gives the positional phase in attention a
#                  relative-coordinate bias; it is not an end-to-end
#                  redshift-invariance guarantee, since token content and
#                  sampling can also change under redshifting.
#                  Removing the additive coordinate also weakens access to
#                  absolute observer-frame information in pooled embeddings,
#                  which can hurt downstream redshift regression.
#   "log_lambda_hybrid" — both at once: the additive "log_lambda" token bias
#                  (so absolute/observer-frame information still reaches the
#                  pooled embedding, keeping redshift regression and any task
#                  that benefits from the absolute frame intact) PLUS the same
#                  rope rotation on top of encoder Q/K (so attention scores
#                  also get relative-coordinate structure,
#                  a bias for aligning homologous line features across
#                  objects at different z). Not a strict equivariance
#                  guarantee any more — Q/K are computed from content that
#                  already contains the additive absolute position — but a
#                  strictly additive inductive bias on top of the reported
#                  model, worth testing empirically rather than assuming.
#                  No redshift label is used by any of these modes.
#   "linear_lambda" — additive absolute code using
#                  (lambda - lambda_0) / lambda_0, without RoPE. This is the
#                  no-RoPE control for isolating log- vs. linear-wavelength.
#   "linear_lambda_hybrid" — "log_lambda_hybrid" with the coordinate
#                  (lambda - lambda_0) / lambda_0 in place of
#                  log(lambda) - log(lambda_0), for the additive code and RoPE.
#                  The two agree to first order at the anchor, so the same
#                  frequency span applies (periods 5.5-11000 A at 5500 A).
#                  Ablates the logarithm against a Shen-style linear coordinate.
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        mode: str = "log_lambda",
        max_patches: int = 2048,
        log_period_min: float = 1e-3,
        log_period_max: float = 2.0,
        anchor_angstrom: float = 5500.0,
    ):
        super().__init__()
        valid_modes = ("log_lambda", "linear_lambda", "index", "none", "log_lambda_rope",
                       "log_lambda_hybrid", "linear_lambda_hybrid")
        if mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")
        self.mode = mode
        self.embed_dim = embed_dim
        self.anchor_log = math.log(anchor_angstrom)
        self.linear_coord = mode in ("linear_lambda", "linear_lambda_hybrid")

        if mode in ("log_lambda", "linear_lambda", "log_lambda_hybrid", "linear_lambda_hybrid"):
            self.register_buffer(
                '_omega',
                _log_spaced_omega(embed_dim, log_period_min, log_period_max, 'cpu', torch.float32),
                persistent=False,
            )
        elif mode == "index":
            self.index_embed = nn.Embedding(max_patches, embed_dim)
            nn.init.trunc_normal_(self.index_embed.weight, std=0.02)

    def forward(
        self,
        lam_px: Tensor,
        pixel_valid: Optional[Tensor] = None,
        patch_index: Optional[Tensor] = None,
    ) -> Tensor:
        """
        lam_px:       (B, T, P) per-pixel wavelengths; used by mode="log_lambda".
        pixel_valid:  (B, T, P) validity mask for the masked mean over pixels.
        patch_index:  (B, T) integer patch rank; used by mode="index".
        Returns:      (B, T, embed_dim).
        """
        if self.mode in ("none", "log_lambda_rope"):
            # "log_lambda_rope": position is injected via rotary attention
            # in the encoder (see OmniSpectra.encode), not added here.
            B, T = lam_px.shape[:2]
            return lam_px.new_zeros(B, T, self.embed_dim)

        if self.mode == "index":
            assert patch_index is not None, "pos_encoding='index' requires patch_index"
            idx = patch_index.clamp(min=0, max=self.index_embed.num_embeddings - 1)
            return self.index_embed(idx)

        # log_lambda
        if pixel_valid is not None:
            pv = pixel_valid.float()
            lam_mean = (lam_px * pv).sum(-1) / pv.sum(-1).clamp(min=1.0)
        else:
            lam_mean = lam_px.mean(-1)
        coord = self.coord(torch.log(lam_mean.clamp(min=1.0)))
        return sinusoidal_from_omega(coord, self._omega.to(dtype=coord.dtype))

    def coord(self, log_lam: Tensor) -> Tensor:
        """Anchored positional coordinate from log(lambda): log ratio, or linear offset."""
        if self.linear_coord:
            return torch.exp(log_lam - self.anchor_log) - 1.0
        return log_lam - self.anchor_log


# ============================================================================
# 3. DECODER — cross-attention over encoder tokens + implicit Fourier field
#    (see models/omnispectra_modules.py)
# ============================================================================


# ============================================================================
# 4. THE MODEL
# ============================================================================

class OmniSpectra(L.LightningModule):
    """
    Native-resolution spectroscopic foundation model.

    Pretraining objective: masked reconstruction (chi^2 or MSE) at native
    resolution. Downstream embedding: masked-mean (or CLS) pool over the
    encoder output.

    Required batch keys:
        patches:            (B, T, P, C)   intra-patch raw pixel channels (C=1 typical)
        pixel_valid:        (B, T, P)      per-pixel validity inside each patch
        patch_valid:        (B, T)         per-patch validity (padding flag)
        spectrum_lambda:    (B, T, P)      per-pixel wavelength (Angstrom)
        spectrum_lsf_sigma: (B, T, P)      per-pixel LSF sigma (Angstrom), optional
        spectrum_ivar:      (B, T, P)      per-pixel inverse variance, optional

    Central ablation axis:
        pos_encoding — "log_lambda" (reported) | "index" | "none"

    Other ablation axes:
        patcher_mode             — "wavelength_anchored" (reported) | "spectra" | "linear" | "sinusoidal"
        use_implicit_decoder     — Fourier-feature decoder vs. linear (step-function) decoder
        use_lsf_bandlimited_decoder — gate the Fourier basis by the instrument's LSF
        use_chi2_loss            — IVAR-weighted chi^2 vs. plain MSE
    """

    # Minor tunables accepted via **kwargs (name -> default), collected here
    # so every default lives in one place. Keeping these out of the explicit
    # signature means adding a new one won't break `load_from_checkpoint` on
    # checkpoints saved before it existed.
    _KWARG_DEFAULTS = dict(
        patch_channels=1,
        intra_patch_fourier_features=0,
        weight_decay=0.05,
        pe_log_period_min=1e-3,
        pe_log_period_max=2.0,
        pe_anchor_angstrom=5500.0,
        max_patches=2048,
        fourier_period_min=1e-4,
        fourier_period_max=1.0,
        patcher_pool_mode="attn",
        patcher_pool_position_aware=False,
        patcher_pool_position_freeze=False,
        flatten_patch_size=32,
        pad_as_data=False,
        chi2_sys_sigma=0.0,
    )

    def __init__(
        self,
        encoder_embed_dim: int = 512,
        num_encoder_layers: int = 6,
        encoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        decoder_embed_dim: int = 256,
        decoder_num_heads: int = 8,
        mask_ratio: float = 0.5,
        lr: float = 1e-4,
        # --- patcher ---
        patcher_mode: str = "wavelength_anchored",
        # --- positional encoding ---
        pos_encoding: str = "log_lambda",
        # --- decoder ---
        use_implicit_decoder: bool = True,
        use_lsf_bandlimited_decoder: bool = False,
        use_chi2_loss: bool = True,
        num_decoder_layers: int = 0,
        decoder_block_type: str = "transformer",
        decoder_head_type: str = "mlp",     # "mlp" | "linear_coord"
        decoder_hard_cutoff: bool = False,
        pooling_mode: str = "mean",
        **kwargs,
    ):
        """
        Args:
            encoder_embed_dim: Encoder token width.
            num_encoder_layers: Number of encoder transformer blocks.
            encoder_num_heads: Encoder attention heads.
            mlp_ratio: Encoder MLP hidden-dim multiplier.
            dropout: Dropout used in encoder, decoder, and patcher.
            decoder_embed_dim: Decoder token width.
            decoder_num_heads: Decoder cross-attention heads.
            mask_ratio: Fraction of valid patches masked out per step.
            lr: AdamW learning rate.
            patcher_mode: One of "wavelength_anchored" (reported model,
                cross-attention pooling of raw pixels), "spectra" (intra-patch
                Fourier features), "linear" (flatten + linear projection), or
                "sinusoidal" (per-pixel absolute-lambda PE folded into pooling).
            pos_encoding: Central ablation axis. One of "log_lambda" (reported;
                sinusoid of log-wavelength relative to a fixed global anchor,
                grid-invariant across instruments), "index" (learned embedding
                by patch rank, standard ViT/BERT-style absolute position),
                "none" (no positional signal; lower-bound ablation),
                "log_lambda_rope" (same log-wavelength anchor, but rotating
                encoder attention queries/keys instead of adding a token bias
                — makes the positional phase depend only on log-lambda
                differences within an object, giving a relative-coordinate
                inductive bias without needing z as input. This does not
                guarantee end-to-end redshift invariance, because token
                content and sampling can change under redshifting; it also
                discards the absolute-frame signal redshift regression needs),
                or "linear_lambda" (additive linear-wavelength code without
                RoPE), or "log_lambda_hybrid"
                (the additive "log_lambda" token bias plus the same rotation
                on top, so the absolute frame is retained while attention
                additionally gets the redshift-invariant relative structure).
            use_implicit_decoder: Fourier-feature continuous decoder vs. a
                simple linear (step-function) cross-attention decoder.
            use_lsf_bandlimited_decoder: Gate the Fourier basis by the
                instrument's LSF (only applies when use_implicit_decoder=True).
            use_chi2_loss: IVAR-weighted chi^2 loss vs. plain masked MSE.
            num_decoder_layers: Extra decoder blocks after cross-attention.
            decoder_block_type: One of "transformer" or "linear"; only used
                when num_decoder_layers > 0.
            pooling_mode: One of "mean" (masked-mean over encoder tokens) or
                "cls" (dedicated CLS token).
            **kwargs: Minor tunables with defaults in `_KWARG_DEFAULTS`:
                patch_channels, intra_patch_fourier_features, weight_decay,
                pe_log_period_min, pe_log_period_max, pe_anchor_angstrom,
                max_patches, fourier_period_min, fourier_period_max,
                patcher_pool_mode. The last selects the wavelength_anchored
                patcher's pixel->token pooling: "attn" (reported, MHA),
                "dotproduct" (single learned query, no k/v/o projections,
                ~3x cheaper patcher), or "gated" (multi-head weight-only).
                flatten_patch_size is P for patcher_mode="flatten".
                pad_as_data=True is the zero-padding baseline: padded patches
                enter the encoder as zero-flux tokens instead of being masked
                out of attention; the loss still covers real pixels only.
                chi2_sys_sigma adds a systematic noise floor to the chi^2
                weights: w = ivar / (1 + ivar * chi2_sys_sigma^2).
        """
        super().__init__()
        unknown = set(kwargs) - set(self._KWARG_DEFAULTS)
        if unknown:
            raise TypeError(f"OmniSpectra got unexpected keyword argument(s): {sorted(unknown)}")
        for name, default in self._KWARG_DEFAULTS.items():
            kwargs.setdefault(name, default)
        patch_channels = kwargs["patch_channels"]
        intra_patch_fourier_features = kwargs["intra_patch_fourier_features"]
        pe_log_period_min = kwargs["pe_log_period_min"]
        pe_log_period_max = kwargs["pe_log_period_max"]
        pe_anchor_angstrom = kwargs["pe_anchor_angstrom"]
        max_patches = kwargs["max_patches"]
        fourier_period_min = kwargs["fourier_period_min"]
        fourier_period_max = kwargs["fourier_period_max"]
        patcher_pool_mode = kwargs["patcher_pool_mode"]
        patcher_pool_position_aware = kwargs["patcher_pool_position_aware"]
        patcher_pool_position_freeze = kwargs["patcher_pool_position_freeze"]

        if patcher_mode == "spectra" and intra_patch_fourier_features == 0:
            intra_patch_fourier_features = 8
        self.save_hyperparameters()
        self._val_stats = {}

        # --- Patcher ---
        valid_patchers = ("wavelength_anchored", "spectra", "linear", "sinusoidal", "flatten")
        if patcher_mode not in valid_patchers:
            raise ValueError(f"patcher_mode must be one of {valid_patchers}, got {patcher_mode!r}")
        if patcher_mode == "wavelength_anchored":
            self.patcher = WavelengthAnchoredPatcher(
                in_channels=patch_channels, embed_dim=encoder_embed_dim, num_heads=4,
                dropout=dropout, pool_mode=patcher_pool_mode,
                pool_position_aware=patcher_pool_position_aware,
                pool_position_freeze=patcher_pool_position_freeze,
            )
        elif patcher_mode == "spectra":
            self.patcher = SpectraPatcher(
                in_channels=patch_channels, embed_dim=encoder_embed_dim,
                intra_patch_fourier=intra_patch_fourier_features,
            )
        elif patcher_mode == "sinusoidal":
            self.patcher = SinusoidalPatcher(in_channels=patch_channels, embed_dim=encoder_embed_dim)
        elif patcher_mode == "flatten":
            self.patcher = FlattenPatcher(
                in_channels=patch_channels, patch_size=kwargs["flatten_patch_size"],
                embed_dim=encoder_embed_dim,
            )
        else:  # "linear"
            self.patcher = _LinearPatcher(in_channels=patch_channels, embed_dim=encoder_embed_dim)

        # --- Positional encoding: independent of patcher choice ---
        pe_kwargs = dict(
            mode=pos_encoding, max_patches=max_patches,
            log_period_min=pe_log_period_min, log_period_max=pe_log_period_max,
            anchor_angstrom=pe_anchor_angstrom,
        )
        self.encoder_pos_enc = PositionalEncoding(encoder_embed_dim, **pe_kwargs)
        # The decoder's cross-attention query needs an explicit, non-invariant
        # position to know which wavelength to reconstruct, so it keeps the
        # additive log-lambda scheme even when the encoder uses rotary; the
        # hybrid mode already has an additive component so it needs no override.
        decoder_pe_kwargs = dict(pe_kwargs)
        # Linear-lambda modes ablate the encoder coordinate only; their decoder
        # queries keep the reported log-lambda code.
        if pos_encoding in ("log_lambda_rope", "linear_lambda", "linear_lambda_hybrid"):
            decoder_pe_kwargs["mode"] = "log_lambda"
        self.decoder_pos_enc = PositionalEncoding(decoder_embed_dim, **decoder_pe_kwargs)

        self.use_rope_pos = pos_encoding in ("log_lambda_rope", "log_lambda_hybrid", "linear_lambda_hybrid")
        if self.use_rope_pos:
            if encoder_embed_dim % encoder_num_heads != 0:
                raise ValueError(
                    "encoder_embed_dim must be divisible by encoder_num_heads "
                    f"for pos_encoding={pos_encoding!r}"
                )
            head_dim = encoder_embed_dim // encoder_num_heads
            self.register_buffer(
                "_rope_omega",
                _log_spaced_omega(head_dim, pe_log_period_min, pe_log_period_max, 'cpu', torch.float32),
                persistent=False,
            )

        # --- Encoder ---
        self.encoder_blocks = nn.ModuleList([
            Block(encoder_embed_dim, encoder_num_heads, mlp_ratio=mlp_ratio, drop=dropout)
            for _ in range(num_encoder_layers)
        ])
        self.encoder_norm = LayerNorm(encoder_embed_dim)

        if pooling_mode == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        elif pooling_mode != "mean":
            raise ValueError(f"pooling_mode must be 'mean' or 'cls', got {pooling_mode!r}")

        # --- Decoder ---
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim)

        # These act through the implicit decoder's Fourier basis; fail loudly rather
        # than silently no-op'ing an ablation the caller asked for.
        if decoder_head_type != "mlp" and not use_implicit_decoder:
            raise ValueError("decoder_head_type only applies when use_implicit_decoder=True")
        if decoder_hard_cutoff and not (use_implicit_decoder and use_lsf_bandlimited_decoder):
            raise ValueError("decoder_hard_cutoff requires use_implicit_decoder=True and "
                             "use_lsf_bandlimited_decoder=True")

        if use_implicit_decoder:
            self.decoder = ImplicitContinuousDecoder(
                embed_dim=decoder_embed_dim, num_heads=decoder_num_heads, out_dim=patch_channels,
                fourier_period_min=fourier_period_min, fourier_period_max=fourier_period_max,
                dropout=dropout, num_decoder_layers=num_decoder_layers,
                decoder_block_type=decoder_block_type,
                head_type=decoder_head_type, hard_cutoff=decoder_hard_cutoff,
            )
        else:
            self.decoder = SimpleCrossAttnDecoder(
                embed_dim=decoder_embed_dim, num_heads=decoder_num_heads, out_dim=patch_channels,
                dropout=dropout, num_decoder_layers=num_decoder_layers,
            )

        self._init_weights()

    # ------------------------------------------------------------------
    # weight init
    # ------------------------------------------------------------------
    def _init_weights(self):
        self.encoder_blocks.apply(lambda m: _init_by_depth(m, self.hparams.num_encoder_layers))
        nn.init.trunc_normal_(self.decoder_embed.weight, std=0.02)
        if self.decoder_embed.bias is not None:
            nn.init.zeros_(self.decoder_embed.bias)
        if self.hparams.num_decoder_layers > 0:
            self.decoder.decoder_blocks.apply(
                lambda m: _init_by_depth(m, self.hparams.num_decoder_layers)
            )

    # ------------------------------------------------------------------
    # masking
    # ------------------------------------------------------------------
    def random_patch_mask(self, valid: Tensor) -> Tensor:
        """Bernoulli mask over valid patches."""
        B, T = valid.shape
        noise = torch.rand(B, T, device=valid.device)
        noise = noise + (~valid.bool()).float() * 2.0  # invalid patches never selected
        return noise < self.hparams.mask_ratio

    # ------------------------------------------------------------------
    # encoder
    # ------------------------------------------------------------------
    def encode(self, batch: dict, mask_bool: Optional[Tensor] = None) -> dict:
        pixels = batch["patches"]                                          # (B, T, P, C)
        pixel_valid = batch.get("pixel_valid", None)
        patch_valid = batch["patch_valid"].bool()                          # (B, T)
        spectrum_lambda = batch["spectrum_lambda"]                         # (B, T, P)
        lsf_sigma_pix = batch.get("spectrum_lsf_sigma", None)

        B, T, P, _ = pixels.shape

        if self.hparams.pad_as_data:
            # Padded patches (zero flux, lambda 0) become ordinary tokens.
            pad = ~patch_valid
            if pixel_valid is not None:
                pixel_valid = pixel_valid | pad.unsqueeze(-1)
            patch_valid = torch.ones_like(patch_valid)

        x = self.patcher(
            pixels, pixel_valid=pixel_valid, spectrum_lambda=spectrum_lambda,
            lsf_sigma=lsf_sigma_pix, ivar=batch.get("spectrum_ivar"),
        )                                                                   # (B, T, D)

        # Per-patch mean wavelength / LSF, via masked mean (padded pixels are
        # 0.0 in spectrum_lambda and must be excluded).
        if pixel_valid is not None:
            pv = pixel_valid.float()
            count = pv.sum(dim=-1).clamp(min=1.0)
            lambda_bar = (spectrum_lambda * pv).sum(dim=-1) / count
        else:
            lambda_bar = spectrum_lambda.mean(dim=-1)
        lambda_bar = lambda_bar.clamp(min=1.0)
        log_lambda = torch.log(lambda_bar)                                 # (B, T)

        if lsf_sigma_pix is not None:
            if pixel_valid is not None:
                pv2 = pixel_valid.float()
                cnt2 = pv2.sum(dim=-1).clamp(min=1.0)
                sigma_lambda = (lsf_sigma_pix * pv2).sum(dim=-1) / cnt2
            else:
                sigma_lambda = lsf_sigma_pix.mean(dim=-1)
            sigma_log = sigma_lambda.clamp(min=1e-6) / lambda_bar          # sigma in log-lambda units
        else:
            if self.hparams.use_lsf_bandlimited_decoder:
                import warnings
                warnings.warn(
                    "use_lsf_bandlimited_decoder=True but batch has no "
                    "'spectrum_lsf_sigma'; falling back to a fixed sigma/lambda "
                    "of 1e-3 for every patch. This is an arbitrary assumed "
                    "instrument resolution, not derived from data — verify "
                    "the collator is supposed to omit LSF before trusting "
                    "band-limited decoding results.",
                    stacklevel=2,
                )
            sigma_log = torch.full_like(log_lambda, 1e-3)

        # Positional encoding (skip for the sinusoidal patcher, which already
        # embeds its own absolute-lambda PE per pixel before pooling).
        if self.hparams.patcher_mode != "sinusoidal":
            patch_index = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            pe = self.encoder_pos_enc(spectrum_lambda, pixel_valid=pixel_valid, patch_index=patch_index)
            x = x + pe

        # Drop masked tokens
        if mask_bool is None:
            mask_bool = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        keep = ~mask_bool & patch_valid                                    # (B, T)

        keep_counts = keep.sum(dim=1)
        max_keep = int(keep_counts.max().item())
        order = (~keep).int().argsort(dim=1, stable=True)                  # kept positions first
        order = order[:, :max_keep]                                        # (B, max_keep)

        def gather2(t): return t.gather(1, order)
        def gather3(t): return t.gather(1, order.unsqueeze(-1).expand(-1, -1, t.size(-1)))

        x_kept       = gather3(x)
        log_lambda_k = gather2(log_lambda)
        sigma_log_k  = gather2(sigma_log)
        valid_kept   = torch.arange(max_keep, device=x.device).unsqueeze(0) < keep_counts.unsqueeze(1)

        has_cls = self.hparams.pooling_mode == "cls"
        if has_cls:
            cls = self.cls_token.expand(B, 1, -1)
            x_kept = torch.cat([cls, x_kept], dim=1)
            cls_valid = torch.ones(B, 1, dtype=torch.bool, device=x.device)
            valid_kept = torch.cat([cls_valid, valid_kept], dim=1)
            mean_log_lambda = log_lambda_k.mean(dim=1, keepdim=True)
            log_lambda_k = torch.cat([mean_log_lambda, log_lambda_k], dim=1)
            big_sigma = torch.full((B, 1), 1e3, device=x.device, dtype=sigma_log_k.dtype)
            sigma_log_k = torch.cat([big_sigma, sigma_log_k], dim=1)

        attn_mask = create_attention_mask(valid_kept, symmetric=False, dtype=x_kept.dtype)
        if attn_mask is not None:
            has_kept = valid_kept.any(dim=-1)
            if not has_kept.all():
                attn_mask = attn_mask.clone()
                attn_mask[~has_kept] = 0.0

        rope_pos = None
        if self.use_rope_pos:
            # Absolute anchor offset is irrelevant to the RoPE phase: a
            # per-object constant cancels from pairwise coordinate differences.
            # This does not make full attention scores invariant, because Q/K
            # also depend on token content. Subtracting anchor_log just keeps
            # the sin/cos argument numerically small.
            rope_pos = self.encoder_pos_enc.coord(log_lambda_k)

        for block in self.encoder_blocks:
            x_kept = block(x_kept, attn_mask=attn_mask, rope_pos=rope_pos, rope_omega=self._rope_omega if rope_pos is not None else None)
        x_kept = self.encoder_norm(x_kept)

        return {
            "tokens":          x_kept,                                     # (B, max_keep[+1], D)
            "valid":           valid_kept,                                 # (B, max_keep[+1])
            "order":           order,                                      # (B, max_keep) original positions
            "mask_bool":       mask_bool,                                  # (B, T)
            "patch_valid":     patch_valid,                                # (B, T)
            "log_lambda":      log_lambda,                                 # (B, T)
            "sigma_log":       sigma_log,                                  # (B, T) sigma/lambda, log-lambda units
            "spectrum_lambda": spectrum_lambda,                            # (B, T, P)
            "pixel_valid":     pixel_valid,                                # (B, T, P) or None
            "has_cls":         has_cls,
        }

    # ------------------------------------------------------------------
    # decoder: query the implicit (or simple) field at masked wavelengths
    # ------------------------------------------------------------------
    def decode_at(
        self,
        enc_out: dict,
        query_lambda: Tensor,
        query_pixel_valid: Optional[Tensor] = None,
        sigma_log: Optional[Tensor] = None,
        query_patch_index: Optional[Tensor] = None,
    ) -> Tensor:
        """
        query_lambda:       (B, T_q, P) per-pixel wavelengths to reconstruct.
        query_pixel_valid:  (B, T_q, P) per-pixel validity for the query patches.
        sigma_log:          (B, T_q) per-patch LSF sigma/lambda, for bandlimited decoding.
        query_patch_index:  (B, T_q) original patch rank of each query patch, for
                             pos_encoding="index". Defaults to arange(T_q) if omitted.
        Returns: (B, T_q, P, C) reconstructed flux per pixel.
        """
        B, T_q, P = query_lambda.shape
        context = self.decoder_embed(enc_out["tokens"])                    # (B, K, D')

        if query_patch_index is None:
            query_patch_index = torch.arange(T_q, device=query_lambda.device).unsqueeze(0).expand(B, T_q)
        q_emb = self.decoder_pos_enc(
            query_lambda, pixel_valid=query_pixel_valid, patch_index=query_patch_index,
        )                                                                   # (B, T_q, D')

        query_patch_valid = (
            query_pixel_valid.any(dim=-1) if query_pixel_valid is not None else None
        )

        if self.hparams.use_implicit_decoder:
            return self.decoder(
                query_pixel_lambda=query_lambda,
                query_emb=q_emb,
                context=context,
                context_attn_mask=enc_out["valid"],
                sigma_log=sigma_log if self.hparams.use_lsf_bandlimited_decoder else None,
                query_valid=query_patch_valid,
            )
        else:
            recon_token = self.decoder(
                query_emb=q_emb, context=context, context_attn_mask=enc_out["valid"],
            )
            return recon_token.unsqueeze(-2).expand(B, T_q, P, -1)

    # ------------------------------------------------------------------
    # loss functions
    # ------------------------------------------------------------------
    @staticmethod
    def chi2_loss(pred: Tensor, target: Tensor, ivar: Optional[Tensor], valid: Tensor) -> Tensor:
        """chi^2 = sum (pred - target)^2 * ivar / sum(valid). Reduces to MSE if ivar is None."""
        diff2 = (pred - target).pow(2)
        if ivar is not None:
            diff2 = diff2 * ivar
        valid_f = valid.float()
        return (diff2 * valid_f).sum() / valid_f.sum().clamp(min=1.0)

    @staticmethod
    def mse_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
        """Plain masked MSE — ablation for use_chi2_loss=False."""
        diff2 = (pred - target).pow(2)
        valid_f = valid.float()
        return (diff2 * valid_f).sum() / valid_f.sum().clamp(min=1.0)

    # ------------------------------------------------------------------
    # forward / step
    # ------------------------------------------------------------------
    def forward(self, batch: dict, return_recon: bool = False) -> dict:
        """Inference: encode without masking, return pooled embedding."""
        enc = self.encode(batch, mask_bool=None)
        if enc["has_cls"]:
            pooled = enc["tokens"][:, 0]
        else:
            valid_f = enc["valid"].float().unsqueeze(-1)
            pooled = (enc["tokens"] * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        out = {"embedding": pooled, "tokens": enc["tokens"]}
        if return_recon and enc["spectrum_lambda"] is not None:
            out["reconstructions"] = self.decode_at(
                enc, enc["spectrum_lambda"],
                query_pixel_valid=enc["pixel_valid"],
                sigma_log=enc.get("sigma_log"),
            )
        return out

    def shared_step(self, batch: dict, split: str) -> Tensor:
        patch_valid = batch["patch_valid"].bool()
        mask_bool = self.random_patch_mask(patch_valid)

        enc = self.encode(batch, mask_bool=mask_bool)

        B, T = mask_bool.shape
        max_masked = int(mask_bool.sum(dim=1).max().item())
        if max_masked == 0:
            loss = enc["tokens"].sum() * 0.0
            self.log(f"{split}_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)
            return loss

        order = (~mask_bool).int().argsort(dim=1, stable=True)             # masked-first
        order = order[:, :max_masked]                                      # (B, max_masked)

        def gather3(t, last_dim):
            return t.gather(1, order.unsqueeze(-1).expand(-1, -1, last_dim))

        target_pixels = batch["patches"].gather(
            1, order.unsqueeze(-1).unsqueeze(-1)
                .expand(-1, -1, batch["patches"].size(2), batch["patches"].size(3))
        )                                                                   # (B, max_masked, P, C)
        query_lambda = gather3(batch["spectrum_lambda"], batch["spectrum_lambda"].size(-1))
        query_pixel_valid = None
        if batch.get("pixel_valid", None) is not None:
            query_pixel_valid = gather3(
                batch["pixel_valid"].float(), batch["pixel_valid"].size(-1)
            ).bool()

        # Target-space ivar (collator `target_ivar`) for the chi^2 weights.
        ivar = batch.get("target_ivar", None)
        if ivar is not None:
            ivar = gather3(ivar, ivar.size(-1)).unsqueeze(-1).expand_as(target_pixels)

        raw_pixel_valid = batch.get("pixel_valid", None)
        if raw_pixel_valid is None:
            P_patch = batch["patches"].size(2)
            raw_pixel_valid = batch["patches"].new_ones(B, T, P_patch, dtype=torch.bool)
        pixel_valid = gather3(raw_pixel_valid.float(), raw_pixel_valid.size(-1)).bool()
        pixel_valid = pixel_valid.unsqueeze(-1).expand_as(target_pixels)

        # `order` is masked-first but padded out to max_masked with whatever
        # patches sort next (unmasked/valid ones) for rows with fewer than
        # max_masked masked patches. Those filler slots must NOT contribute to
        # the loss — they were seen verbatim by the encoder as context, so
        # including them would leak a trivial "copy" target into training.
        was_masked = mask_bool.gather(1, order)                             # (B, max_masked)
        was_valid = patch_valid.gather(1, order)                            # (B, max_masked)
        pixel_valid = pixel_valid & was_masked.unsqueeze(-1).unsqueeze(-1) & was_valid.unsqueeze(-1).unsqueeze(-1)

        query_sigma_log = None
        if self.hparams.use_lsf_bandlimited_decoder and enc.get("sigma_log") is not None:
            query_sigma_log = enc["sigma_log"].gather(1, order)

        recon = self.decode_at(
            enc, query_lambda, query_pixel_valid=query_pixel_valid,
            sigma_log=query_sigma_log, query_patch_index=order,
        )                                                                   # (B, max_masked, P, C)

        if self.hparams.use_chi2_loss:
            weight = None
            if ivar is not None:
                weight = ivar / (1.0 + ivar * self.hparams.chi2_sys_sigma ** 2)
            loss = self.chi2_loss(recon, target_pixels, weight, pixel_valid)
        else:
            loss = self.mse_loss(recon, target_pixels, pixel_valid)

        if split == "val":
            self._accumulate_val_stats(batch, recon, target_pixels, pixel_valid)
        self.log(f"{split}_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return loss

    # ------------------------------------------------------------------
    # per-survey validation metrics
    # ------------------------------------------------------------------
    def _accumulate_val_stats(self, batch, recon, target, valid) -> None:
        """Per-survey sums over masked pixels: count, model SE, zero-prediction SE, and the
        within-patch second-difference noise estimate (sum of d2^2 / 6, triplet count).
        The ivar-propagated floor is not used: its mean is dominated by low-ivar pixels
        whose realized error is bounded by the sigma clip and the arcsinh."""
        if "sources" not in batch:
            return
        v = valid.float()
        dims = tuple(range(1, v.dim()))
        d2 = target[:, :, :-2] - 2 * target[:, :, 1:-1] + target[:, :, 2:]
        v3 = v[:, :, :-2] * v[:, :, 1:-1] * v[:, :, 2:]
        stats = torch.stack([
            v.sum(dims),
            ((recon - target).pow(2) * v).sum(dims),
            (target.pow(2) * v).sum(dims),
            (d2.pow(2) * v3).sum(dims) / 6.0,
            v3.sum(dims),
        ], dim=1).double().cpu()
        for source, row in zip(batch["sources"], stats):
            self._val_stats[source] = self._val_stats.get(source, 0) + row

    def on_validation_epoch_start(self) -> None:
        self._val_stats = {}

    def on_validation_epoch_end(self) -> None:
        """Logs val_mse/<survey>, val_gap/<survey>, their macro mean val_gap, and the macro
        mean of MSE / zero-prediction MSE (val_nmse).

        gap = (MSE - noise floor) / (zero-prediction MSE - noise floor): 0 at the noise
        floor, 1 for predicting the normalized continuum. Unlike the pixel-pooled
        val_loss it is not dominated by the noisiest survey.
        """
        stats = self._val_stats
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, stats)
            stats = {}
            for rank_stats in gathered:
                for source, row in rank_stats.items():
                    stats[source] = stats.get(source, 0) + row
        metrics, gaps, nmses = {}, [], []
        for source, (n, sse, zse, d2, n3) in sorted(stats.items()):
            if n == 0 or n3 == 0:
                continue
            mse, zero, floor = sse / n, zse / n, d2 / n3
            gap = (mse - floor) / (zero - floor)
            metrics[f"val_mse/{source}"] = mse
            metrics[f"val_floor/{source}"] = floor
            metrics[f"val_gap/{source}"] = gap
            gaps.append(gap)
            nmses.append(mse / zero)
        if gaps:
            metrics["val_gap"] = sum(gaps) / len(gaps)
            metrics["val_nmse"] = sum(nmses) / len(nmses)
            self.log_dict({k: float(v) for k, v in metrics.items()}, sync_dist=False)

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, split="train")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, split="val")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay,
        )
