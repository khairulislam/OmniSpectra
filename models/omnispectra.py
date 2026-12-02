"""
OmniSpectra — a masked autoencoder for multi-instrument astronomical spectra,
in which positional encoding and reconstruction are defined on the physical
coordinate lambda rather than on pixel or patch index.

Positional encoding is a patcher-independent choice
(`pos_encoding = "log_lambda_hybrid" | "index"`), so wavelength-anchored position
can be compared against index-based position with everything else held fixed.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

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
from models.spectral_encodings import _log_spaced_omega, sinusoidal_from_omega
from models.omnispectra_modules import (
    LinearPatcher,
    WavelengthAnchoredPatcher,
    ImplicitContinuousDecoder,
    SimpleCrossAttnDecoder,
)


# ============================================================================
# 1. PATCHERS — pixels-per-patch -> one token (see models/omnispectra_modules.py)
# ============================================================================


# ============================================================================
# 2. POSITIONAL ENCODING
# ============================================================================
#
# OmniSpectra `pos_encoding`:
#   "log_lambda_hybrid" — reported model. An additive sinusoid of
#                  log(lambda_bar) - log(lambda_0) per patch, where lambda_bar
#                  is the patch's masked-mean wavelength and lambda_0 a fixed
#                  global anchor, so the code is grid-invariant across
#                  instruments; plus rotary (RoPE) rotation of the encoder
#                  attention queries/keys by the same coordinate. The additive
#                  term keeps the absolute (observer-frame) wavelength
#                  available to the pooled embedding; the rotation makes
#                  attention scores depend on log-wavelength differences.
#   "index"           — learned embedding indexed by patch rank (standard
#                  ViT/BERT-style absolute position). Ablation baseline.
#
# PositionalEncoding itself implements the additive part: "log_lambda" and "index".
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        mode: str = "log_lambda",
        max_patches: int = 1024,
        log_period_min: float = 1e-3,
        log_period_max: float = 2.0,
        anchor_angstrom: float = 5500.0,
    ):
        super().__init__()
        if mode not in ("log_lambda", "index"):
            raise ValueError(f"mode must be 'log_lambda' or 'index', got {mode!r}")
        self.mode = mode
        self.embed_dim = embed_dim
        self.anchor_log = math.log(anchor_angstrom)

        if mode == "log_lambda":
            self.register_buffer(
                '_omega',
                _log_spaced_omega(embed_dim, log_period_min, log_period_max, 'cpu', torch.float32),
                persistent=False,
            )
        else:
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
        if self.mode == "index":
            assert patch_index is not None, "pos_encoding='index' requires patch_index"
            idx = patch_index.clamp(min=0, max=self.index_embed.num_embeddings - 1)
            return self.index_embed(idx)

        if pixel_valid is not None:
            pv = pixel_valid.float()
            lam_mean = (lam_px * pv).sum(-1) / pv.sum(-1).clamp(min=1.0)
        else:
            lam_mean = lam_px.mean(-1)
        coord = self.coord(torch.log(lam_mean.clamp(min=1.0)))
        return sinusoidal_from_omega(coord, self._omega.to(dtype=coord.dtype))

    def coord(self, log_lam: Tensor) -> Tensor:
        """Anchored positional coordinate: log(lambda) - log(lambda_0)."""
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

    Pretraining objective: masked reconstruction (ivar-weighted chi^2) at native
    resolution. Downstream embedding: masked-mean pool over the encoder output.

    Required batch keys:
        patches:            (B, T, P, C)   intra-patch raw pixel channels (C=1)
        pixel_valid:        (B, T, P)      per-pixel validity inside each patch
        patch_valid:        (B, T)         per-patch validity (padding flag)
        spectrum_lambda:    (B, T, P)      per-pixel wavelength (Angstrom)
        spectrum_lsf_sigma: (B, T, P)      per-pixel LSF sigma (Angstrom), required
                                           when use_lsf_bandlimited_decoder=True

    The four components compared in the paper's ablation:
        patcher_mode                — "wavelength_anchored" (attention pooling) | "linear" (mean pooling)
        pos_encoding                — "log_lambda_hybrid" (log-lambda + RoPE) | "index"
        use_implicit_decoder        — Fourier-feature decoder | per-patch broadcast decoder
        use_lsf_bandlimited_decoder — gate the Fourier basis by the instrument's LSF
                                      (ignored when use_implicit_decoder=False)
    """

    def __init__(
        self,
        encoder_embed_dim: int = 384,
        num_encoder_layers: int = 6,
        encoder_num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        decoder_embed_dim: int = 128,
        decoder_num_heads: int = 4,
        num_decoder_layers: int = 4,
        mask_ratio: float = 0.5,
        chi2_sys_sigma: float = 0.05,
        patcher_mode: str = "wavelength_anchored",
        pos_encoding: str = "log_lambda_hybrid",
        use_implicit_decoder: bool = True,
        use_lsf_bandlimited_decoder: bool = True,
        patch_channels: int = 1,
        pe_log_period_min: float = 1e-3,
        pe_log_period_max: float = 2.0,
        pe_anchor_angstrom: float = 5500.0,
        max_patches: int = 1024,
        fourier_period_min: float = 1e-4,
        fourier_period_max: float = 1.0,
        optimizer: Optional[Callable] = None,
        lr_scheduler: Optional[Callable] = None,
    ):
        """
        Args:
            mask_ratio: Fraction of valid patches masked out per step.
            chi2_sys_sigma: Systematic noise floor in the chi^2 weights,
                w = ivar / (1 + ivar * chi2_sys_sigma^2).
            pe_anchor_angstrom: Fixed global anchor wavelength lambda_0 (A).
            max_patches: Table size for pos_encoding="index"; must be >= the
                collator's max_seq_len.
            fourier_period_min/max: Implicit decoder Fourier periods, in
                log-lambda units (1e-4 ~ 30 km/s, 1.0 ~ continuum slope).
            optimizer: Callable mapping parameters to an optimizer (a Hydra
                `_partial_` config). Defaults to AdamW(lr=1e-4, weight_decay=0.01).
            lr_scheduler: Optional callable mapping the optimizer to a scheduler,
                stepped once per epoch.
            (Remaining arguments are the usual width/depth settings.)
        """
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer", "lr_scheduler"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = lr_scheduler
        self._val_stats = {}

        if patcher_mode == "wavelength_anchored":
            self.patcher = WavelengthAnchoredPatcher(in_channels=patch_channels, embed_dim=encoder_embed_dim)
        elif patcher_mode == "linear":
            self.patcher = LinearPatcher(in_channels=patch_channels, embed_dim=encoder_embed_dim)
        else:
            raise ValueError(f"patcher_mode must be 'wavelength_anchored' or 'linear', got {patcher_mode!r}")

        if pos_encoding not in ("log_lambda_hybrid", "index"):
            raise ValueError(f"pos_encoding must be 'log_lambda_hybrid' or 'index', got {pos_encoding!r}")

        # --- Positional encoding: independent of patcher choice ---
        pe_mode = "index" if pos_encoding == "index" else "log_lambda"
        pe_kwargs = dict(
            mode=pe_mode, max_patches=max_patches,
            log_period_min=pe_log_period_min, log_period_max=pe_log_period_max,
            anchor_angstrom=pe_anchor_angstrom,
        )
        self.encoder_pos_enc = PositionalEncoding(encoder_embed_dim, **pe_kwargs)
        # The decoder's cross-attention query needs an explicit position to know
        # which wavelength to reconstruct, so it uses the same additive code.
        self.decoder_pos_enc = PositionalEncoding(decoder_embed_dim, **pe_kwargs)

        self.use_rope_pos = pos_encoding == "log_lambda_hybrid"
        if self.use_rope_pos:
            if encoder_embed_dim % encoder_num_heads != 0:
                raise ValueError("encoder_embed_dim must be divisible by encoder_num_heads for RoPE")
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

        # --- Decoder ---
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        if use_implicit_decoder:
            self.decoder = ImplicitContinuousDecoder(
                embed_dim=decoder_embed_dim, num_heads=decoder_num_heads, out_dim=patch_channels,
                fourier_period_min=fourier_period_min, fourier_period_max=fourier_period_max,
                dropout=dropout, num_decoder_layers=num_decoder_layers,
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

        x = self.patcher(pixels, pixel_valid=pixel_valid)                  # (B, T, D)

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

        patch_index = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        x = x + self.encoder_pos_enc(spectrum_lambda, pixel_valid=pixel_valid, patch_index=patch_index)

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
        valid_kept   = torch.arange(max_keep, device=x.device).unsqueeze(0) < keep_counts.unsqueeze(1)

        attn_mask = create_attention_mask(valid_kept, symmetric=False, dtype=x_kept.dtype)
        if attn_mask is not None:
            has_kept = valid_kept.any(dim=-1)
            if not has_kept.all():
                attn_mask = attn_mask.clone()
                attn_mask[~has_kept] = 0.0

        rope_pos = None
        if self.use_rope_pos:
            # An object-wide constant (e.g. a redshift shift in log-lambda) cancels
            # from pairwise coordinate differences. This does not make attention
            # scores invariant, since Q/K also depend on token content.
            rope_pos = self.encoder_pos_enc.coord(log_lambda_k)

        for block in self.encoder_blocks:
            x_kept = block(x_kept, attn_mask=attn_mask, rope_pos=rope_pos, rope_omega=self._rope_omega if rope_pos is not None else None)
        x_kept = self.encoder_norm(x_kept)

        return {
            "tokens":          x_kept,                                     # (B, max_keep, D)
            "valid":           valid_kept,                                 # (B, max_keep)
            "order":           order,                                      # (B, max_keep) original positions
            "mask_bool":       mask_bool,                                  # (B, T)
            "patch_valid":     patch_valid,                                # (B, T)
            "log_lambda":      log_lambda,                                 # (B, T)
            "sigma_log":       sigma_log,                                  # (B, T) sigma/lambda, log-lambda units
            "spectrum_lambda": spectrum_lambda,                            # (B, T, P)
            "pixel_valid":     pixel_valid,                                # (B, T, P) or None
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

    # ------------------------------------------------------------------
    # forward / step
    # ------------------------------------------------------------------
    def forward(self, batch: dict, return_recon: bool = False) -> dict:
        """Inference: encode without masking, return pooled embedding."""
        enc = self.encode(batch, mask_bool=None)
        valid_f = enc["valid"].float().unsqueeze(-1)
        pooled = (enc["tokens"] * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        # Rows of `tokens` past valid.sum(1) are padding; token heads must mask them with ~valid.
        out = {"embedding": pooled, "tokens": enc["tokens"], "valid": enc["valid"], "order": enc["order"]}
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
            ivar = ivar / (1.0 + ivar * self.hparams.chi2_sys_sigma ** 2)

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

        loss = self.chi2_loss(recon, target_pixels, ivar, pixel_valid)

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
        if self.optimizer_factory is not None:
            optimizer = self.optimizer_factory(self.parameters())
        else:
            optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=0.01)
        if self.scheduler_factory is None:
            return optimizer
        scheduler = self.scheduler_factory(optimizer)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1}}
