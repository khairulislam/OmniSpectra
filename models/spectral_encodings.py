"""
Sinusoidal helpers shared by the OmniSpectra positional encoding and implicit decoder:
log-spaced frequency bases, sinusoid evaluation, and LSF-based attenuation.
"""

import math

import torch
from torch import Tensor

# ============================================================================
# Shared utility
# ============================================================================

def _log_spaced_omega(
    dim: int,
    min_period: float,
    max_period: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """
    Return `dim//2` angular frequencies log-spaced in
    [2π/max_period, 2π/min_period].

    Physically: max_period should be ~10× the widest spectral feature you
    care about (continuum slope, ~10000 Å); min_period should be ~0.5× the
    narrowest resolvable feature (thermal line width, ~0.1 Å).
    """
    half = dim // 2
    log_lo = math.log(2 * math.pi / max_period)
    log_hi = math.log(2 * math.pi / min_period)
    return torch.exp(
        torch.linspace(log_lo, log_hi, half, device=device, dtype=dtype)
    )  # (half,)


def sinusoidal_from_omega(x: Tensor, omega: Tensor) -> Tensor:
    """
    Sinusoidal encoding for arbitrary positions x using pre-computed omega.

    Args:
        x:     (...) positions.
        omega: (half,) angular frequencies.
    Returns:
        (..., 2*half) interleaved sin/cos encoding.
    """
    angles = x.unsqueeze(-1) * omega          # (..., half)
    # Interleave as [sin0, cos0, sin1, cos1, ...] via stack+flatten — contiguous,
    # no zeros-alloc or strided writes. Identical layout to the prior 0::2/1::2.
    return torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2)

def apply_lsf_attenuation(enc: Tensor, omega: Tensor, sigma_lsf: Tensor) -> Tensor:
    """
    Applies Gaussian attenuation exp(-0.5 * (omega * sigma)^2) to an encoding.
    enc: (..., D)
    omega: (D//2,)
    sigma_lsf: (...) Same prefix as enc, representing the resolution limit in the coordinate's units.
    """
    half = omega.shape[0]
    # Match dimensions for broadcasting
    omega_view = omega.view(*(1 for _ in range(enc.ndim - 1)), -1)
    # sigma_lsf: (B, T) -> (B, T, 1) to match (B, T, half)
    attn_half = torch.exp(-0.5 * (omega_view * sigma_lsf.unsqueeze(-1)) ** 2)  # (..., half)
    # enc packs interleaved (sin_i, cos_i) pairs; scale each pair by attn_half_i
    # without materializing a full zeros_like attenuation tensor.
    enc_pairs = enc.unflatten(-1, (half, 2))                                   # (..., half, 2)
    return (enc_pairs * attn_half.unsqueeze(-1)).flatten(-2)


# ============================================================================
# 3. HierarchicalLayerEncoding
# ============================================================================


# ============================================================================
# 4. DualScaleEncoding
# ============================================================================


# ============================================================================
# Minimal integration example
# ============================================================================
