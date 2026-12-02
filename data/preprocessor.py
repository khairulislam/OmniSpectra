from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ProcessedSpectrum:
    flux: torch.Tensor              # (L,) normalized and arcsinh-compressed, NaN-free
    mask: torch.Tensor              # (L,) float32, 1=bad pixel
    norm_val: torch.Tensor          # scalar, arcsinh of the normalization scale
    std_val: torch.Tensor           # scalar, arcsinh of the std of valid pixels
    target_ivar: Optional[torch.Tensor] = None  # (L,) ivar of `flux` (target space); 0 at bad pixels


class SpectrumPreprocessor:
    """Per-sample spectrum normalization and arcsinh compression. Invertible via .invert()."""

    def __init__(self, sigma_clip_threshold: Optional[float] = None):
        self.sigma_clip_threshold = sigma_clip_threshold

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

        # 3. Std of valid pixels
        if valid_mask.sum() > 1:
            std = flux[valid_mask].std().clamp(min=1e-5)
        else:
            std = torch.tensor(1.0, device=flux.device)

        # 4. Normalize by the (clamped) mean flux, subtract the continuum level, zero invalid pixels
        n = (flux * valid_mask.float()).sum() / (valid_mask.float().sum() + 1.0)
        n = torch.clamp(n, 0.1)
        flux = (flux / n) - 1.0
        flux = torch.where(valid_mask, flux, torch.zeros_like(flux))

        # 5. arcsinh compression
        flux = torch.arcsinh(flux)

        # 6. Inverse variance of the returned flux, propagated through normalization and
        # arcsinh (first order): d arcsinh(f/n - 1)/df = cosh(y)^-1 / n.
        target_ivar = None
        if 'spectrum_ivar' in item:
            # Non-finite ivar (GALAH has inf) carries no usable noise estimate: weight 0.
            ivar = torch.nan_to_num(item['spectrum_ivar'].reshape(flux.shape).float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            target_ivar = ivar * (n * torch.cosh(flux)) ** 2
            # Bogus huge raw ivar can overflow the product to inf (inf/inf = NaN chi^2 weight).
            target_ivar = torch.nan_to_num(target_ivar, nan=0.0, posinf=0.0)
            target_ivar = torch.where(valid_mask, target_ivar, torch.zeros_like(target_ivar))

        # 7. Compress the global stats
        norm_val, std_val = torch.arcsinh(n), torch.arcsinh(std)
        return ProcessedSpectrum(flux=flux, mask=mask, norm_val=norm_val, std_val=std_val,
                                 target_ivar=target_ivar)

    @staticmethod
    def invert(
        flux: torch.Tensor,          # (L,) or (B, L)
        norm_val: torch.Tensor,       # scalar or (B,)
    ) -> torch.Tensor:
        """Undo normalization to recover flux in original units."""
        nv = norm_val[..., None] if norm_val.ndim > 0 else norm_val
        return (torch.sinh(flux) + 1.0) * torch.sinh(nv)
