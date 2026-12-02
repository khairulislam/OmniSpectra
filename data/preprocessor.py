from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ProcessedSpectrum:
    flux: torch.Tensor              # (L,) normalized, NaN-free
    mask: torch.Tensor              # (L,) float32, 1=bad pixel
    norm_val: torch.Tensor          # scalar — primary scale factor
    std_val: torch.Tensor           # scalar — std of valid pixels
    istd: Optional[torch.Tensor] = None  # (L,) if combine_istd=True
    target_ivar: Optional[torch.Tensor] = None  # (L,) ivar of `flux` (target space); 0 at bad pixels


class SpectrumPreprocessor:
    """Per-sample spectrum normalization. Invertible via .invert()."""

    def __init__(
        self,
        norm_type: str = 'standard',        # 'standard' | 'mean' | 'median' | 'none'
        aion_compression: bool = False,
        omni_compression: bool = False,
        sigma_clip_threshold: Optional[float] = 10.0,
        combine_istd: bool = False,
        input_scaling: float = 1,
        clip_ivar: float = 100.0,
    ):
        assert norm_type in ('standard', 'mean', 'median', 'none')
        self.norm_type = norm_type
        self.aion_compression = aion_compression
        self.omni_compression = omni_compression
        self.sigma_clip_threshold = sigma_clip_threshold
        self.combine_istd = combine_istd
        self.input_scaling = input_scaling
        self.clip_ivar = clip_ivar

    def __call__(self, item: dict) -> ProcessedSpectrum:
        flux = item['spectrum_flux'].clone()

        # 1. Sync NaNs, zero-ivar, and survey mask into bad-pixel mask
        nan_mask = torch.isnan(flux)
        flux = torch.nan_to_num(flux, nan=0.0)
        ivar_mask = torch.zeros_like(flux, dtype=torch.bool)
        if 'spectrum_ivar' in item:
            ivar_mask = (item['spectrum_ivar'] <= 0).reshape(flux.shape)
        if 'spectrum_mask' in item:
            mask = torch.logical_or(item['spectrum_mask'].bool(), nan_mask | ivar_mask).float()
        else:
            mask = (nan_mask | ivar_mask).float()
        valid_mask = mask == 0.0

        # 2. Iterative sigma-clipping (3 passes)
        if self.sigma_clip_threshold is not None and valid_mask.any():
            mean_val = torch.tensor(0.0, device=flux.device)
            for _ in range(3):
                if not valid_mask.any():
                    break
                mean_val = flux[valid_mask].mean()
                std_clip = flux[valid_mask].std().clamp(min=1e-6)
                outliers = torch.abs(flux - mean_val) > self.sigma_clip_threshold * std_clip
                new_valid = valid_mask & ~outliers
                if new_valid.equal(valid_mask):
                    break
                valid_mask = new_valid
            mask = (~valid_mask).float()
            flux = torch.where(valid_mask, flux, mean_val)

        # 3. Robust stats from valid pixels
        if valid_mask.sum() > 1:
            std = flux[valid_mask].std().clamp(min=1e-5)
        else:
            std = torch.tensor(1.0, device=flux.device)
        mean = flux[valid_mask].mean() if valid_mask.any() else torch.tensor(0.0, device=flux.device)

        # 4. Normalize
        if self.aion_compression or self.omni_compression:
            n = (flux * valid_mask.float()).sum() / (valid_mask.float().sum() + 1.0)
            n = torch.clamp(n, 0.1)
            flux = (flux / n) - 1.0
            norm_val, std_val = n, std
        elif self.norm_type == 'standard':
            flux = (flux - mean) / std
            norm_val, std_val = mean, std
        elif self.norm_type in ('mean', 'median'):
            masked_flux = torch.where(valid_mask, flux, torch.full_like(flux, float('nan')))
            if self.norm_type == 'median':
                norm_factor = torch.nanmedian(masked_flux)
            else:
                norm_factor = torch.nanmean(masked_flux)
            norm_factor = torch.nan_to_num(norm_factor, nan=1e-5).abs().clamp(min=1e-5)
            flux = (flux / norm_factor) - 1.0
            norm_val, std_val = norm_factor, std
        else:  # 'none'
            norm_val = torch.tensor(0.0, device=flux.device)
            std_val = torch.tensor(1.0, device=flux.device)

        # 5. Zero invalid pixels
        flux = torch.where(valid_mask, flux, torch.zeros_like(flux))

        # 6. Optional arcsinh compression
        if self.aion_compression or self.omni_compression:
            flux = torch.arcsinh(flux * self.input_scaling)

        # 7. Compute istd if requested
        # istd = sqrt(ivar) scaled to normalized flux units:
        #   standard:     σ_norm = σ_flux/std  → istd_norm = istd * std
        #   mean/median:  σ_norm = σ_flux/norm → istd_norm = istd * norm
        #   aion:         applied via arcsinh approximation matching aion_spectrum.py
        istd = None
        if self.combine_istd:
            ivar = item.get('spectrum_ivar', torch.ones_like(flux))
            ivar = torch.nan_to_num(ivar, nan=0.0).clamp(0.0, self.clip_ivar)
            istd = torch.sqrt(ivar)
            if self.omni_compression:
                istd = torch.arcsinh((istd * norm_val) / self.input_scaling)
            elif self.aion_compression:
                istd = torch.arcsinh((istd / norm_val) * self.input_scaling)
            elif self.norm_type == 'standard':
                istd = istd * std_val
            elif self.norm_type in ('mean', 'median'):
                istd = istd * norm_val

        # 7.5 Inverse variance of the returned flux, propagated through normalization and
        # arcsinh (first order): d arcsinh(s(f/n - 1))/df = s cosh(y)^-1 / n.
        target_ivar = None
        if 'spectrum_ivar' in item:
            # Non-finite ivar (GALAH has inf) carries no usable noise estimate: weight 0.
            ivar = torch.nan_to_num(item['spectrum_ivar'].reshape(flux.shape).float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            if self.aion_compression or self.omni_compression:
                target_ivar = ivar * (norm_val * torch.cosh(flux) / self.input_scaling) ** 2
            elif self.norm_type == 'standard':
                target_ivar = ivar * std_val ** 2
            elif self.norm_type in ('mean', 'median'):
                target_ivar = ivar * norm_val ** 2
            else:
                target_ivar = ivar
            # Bogus huge raw ivar can overflow the product to inf (inf/inf = NaN chi^2 weight).
            target_ivar = torch.nan_to_num(target_ivar, nan=0.0, posinf=0.0)
            target_ivar = torch.where(valid_mask, target_ivar, torch.zeros_like(target_ivar))

        # 8. Compress the global stats if using aion_compression or omni_compression
        if self.omni_compression:
            norm_val = torch.arcsinh(norm_val * self.input_scaling)
            std_val = torch.arcsinh(std_val * self.input_scaling)
        elif self.aion_compression:
            norm_val = torch.log10(norm_val + 1.0)
            std_val = torch.log10(std_val + 1.0)

        return ProcessedSpectrum(flux=flux, mask=mask, norm_val=norm_val, std_val=std_val, istd=istd,
                                 target_ivar=target_ivar)

    def invert(
        self,
        flux: torch.Tensor,          # (L,) or (B, L)
        norm_val: torch.Tensor,       # scalar or (B,)
        std_val: torch.Tensor,        # scalar or (B,)
    ) -> torch.Tensor:
        """Undo normalization to recover flux in original units."""
        nv = norm_val[..., None] if norm_val.ndim > 0 else norm_val
        sv = std_val[..., None] if std_val.ndim > 0 else std_val
        if self.omni_compression:
            raw_nv = torch.sinh(nv) / self.input_scaling
            return (torch.sinh(flux) / self.input_scaling + 1.0) * raw_nv
        elif self.aion_compression:
            raw_nv = torch.clamp(10 ** nv - 1.0, 0.1)
            return (torch.sinh(flux) / self.input_scaling + 1.0) * raw_nv
        elif self.norm_type == 'standard':
            return flux * sv + nv
        elif self.norm_type in ('mean', 'median'):
            return (flux + 1.0) * nv
        else:
            return flux
