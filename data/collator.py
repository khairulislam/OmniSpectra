import math
from typing import Optional, List, Any, Dict, Union

import numpy as np
import torch

from data.preprocessor import SpectrumPreprocessor


class Patchify(torch.nn.Module):
    def __init__(self, patch_size: int, overlap: int = 0, channel_first: bool = False, pad: bool = True):
        super().__init__()
        assert overlap < patch_size, 'Overlap must be less than patch size'
        self.patch_size = patch_size
        self.overlap = overlap
        self.channel_first = channel_first
        self.pad = pad

    def _slice(self, x: torch.Tensor) -> torch.Tensor:
        stride = self.patch_size - self.overlap
        start_indices = np.arange(0, x.shape[0] - self.overlap, stride)
        sections = [x[s:s + self.patch_size].T for s in start_indices]
        if sections[-1].shape[1] < self.patch_size:
            sections.pop(-1)
        return torch.cat(sections, 0)

    def patchify_spectrum(self, x: torch.Tensor, include_info: bool = True, pad_value: float = 0.0):
        if x.dtype == torch.bool:
            x = x.to(torch.float32)
        if self.channel_first:
            x = x.T
        T, C = x.shape
        assert C == 1, f'Spectrum channel must be 1D, got {C}'
        assert T >= self.patch_size, f'Spectrum must be at least {self.patch_size} points long'

        pad_len = 0
        if self.pad:
            stride = self.patch_size - self.overlap
            if self.overlap > 0 and stride > 0:
                pad_len = (stride - (T - self.patch_size) % stride) % stride
            else:
                pad_len = (self.patch_size - (T % self.patch_size)) % self.patch_size
            if pad_len > 0:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad_len), value=pad_value)

        patches = self._slice(x)
        if not include_info:
            return patches

        n_steps = patches.shape[0]
        valid = torch.ones(n_steps, dtype=torch.bool, device=x.device)
        if pad_len > 0:
            valid[-1] = False
        return patches, valid

    def forward(self, x: torch.Tensor, include_info: bool = True, pad_value: float = 0.0) -> Any:
        output = self.patchify_spectrum(x, include_info=include_info, pad_value=pad_value)
        if include_info:
            return {'patches': output[0], 'patch_valid': output[1]}
        return output

    def unpatchify(
        self,
        patches: torch.Tensor,         # (T, D) or (B, T, D)
        patch_valid: torch.Tensor,      # (T,) or (B, T)
        stats_dim: int = 0,             # leading stat features to skip (e.g. 2 for add_mean_std)
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Stitch valid patches back into 1D signals via overlap-averaging."""
        is_unbatched = patches.ndim == 2
        if is_unbatched:
            patches = patches.unsqueeze(0)
            patch_valid = patch_valid.unsqueeze(0)

        stride = self.patch_size - self.overlap
        results = []

        for b in range(patches.shape[0]):
            valid = patch_valid[b].bool()
            pixel_patches = patches[b, valid, stats_dim:stats_dim + self.patch_size]

            N = pixel_patches.shape[0]
            if N == 0:
                results.append(torch.empty(0, device=patches.device))
                continue

            total_len = (N - 1) * stride + self.patch_size
            recon = torch.zeros(total_len, dtype=pixel_patches.dtype, device=patches.device)
            counts = torch.zeros(total_len, dtype=pixel_patches.dtype, device=patches.device)

            for j in range(N):
                start = j * stride
                recon[start:start + self.patch_size] += pixel_patches[j]
                counts[start:start + self.patch_size] += 1.0

            results.append(recon / counts)

        return results[0] if is_unbatched else results


def make_resample_grid(lam_min: float, lam_max: float, step: float, log: bool = True) -> np.ndarray:
    """Common wavelength grid (Å): uniform in ln(lambda) with step dln, or in lambda with step Å."""
    if log:
        return np.exp(np.arange(math.log(lam_min), math.log(lam_max), step))
    return np.arange(lam_min, lam_max, step)


# Common log grid of the rb_resampled_log baseline: SDSS pixel step, covers the corpus.
SDSS_STEP_LOG_GRID = dict(lam_min=3500, lam_max=17500, step=0.0002302585, log=True)


def _area_average_to_grid(item: Dict, grid: np.ndarray) -> Dict:
    """Box-average the valid native pixels inside each grid cell (antialiased downsampling).

    A cell with no valid native pixel is masked. Variance of the mean assumes independent
    pixels. The LSF width gains the cell's box width in quadrature (var = w^2 / 12).
    """
    lam = item['spectrum_lambda'].reshape(-1).double()
    order = torch.argsort(lam)
    lam = lam[order].numpy()
    ok_lam = np.isfinite(lam) & (lam > 0)
    g = grid[(grid >= lam[ok_lam][0]) & (grid <= lam[ok_lam][-1])]
    mid = 0.5 * (g[1:] + g[:-1])
    edges = np.concatenate([[g[0] - (mid[0] - g[0])], mid, [g[-1] + (g[-1] - mid[-1])]])
    lo, hi = np.searchsorted(lam, edges[:-1]), np.searchsorted(lam, edges[1:])

    def take(key):
        return item[key].reshape(-1)[order].double().numpy()

    flux = take('spectrum_flux')
    valid = ok_lam & np.isfinite(flux)
    if 'spectrum_mask' in item:
        valid &= ~(take('spectrum_mask') > 0)
    if 'spectrum_ivar' in item:
        iv = take('spectrum_ivar')
        valid &= iv > 0

    def cell_sum(x):
        c = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
        return c[hi] - c[lo]

    n = cell_sum(np.ones_like(flux))
    has = n > 0
    nn = np.where(has, n, 1.0)
    out = {k: v for k, v in item.items() if not k.startswith('spectrum_')}
    out['spectrum_flux'] = torch.tensor(np.where(has, cell_sum(np.nan_to_num(flux)) / nn, 0.0),
                                        dtype=torch.float32).unsqueeze(-1)
    out['spectrum_lambda'] = torch.tensor(g, dtype=torch.float32).unsqueeze(-1)
    out['spectrum_mask'] = torch.tensor(~has).unsqueeze(-1)
    if 'spectrum_ivar' in item:
        var_sum = cell_sum(1.0 / np.where(iv > 0, iv, 1.0))
        ivar = np.where(has, nn ** 2 / np.where(var_sum > 0, var_sum, 1.0), 0.0)
        out['spectrum_ivar'] = torch.tensor(ivar, dtype=torch.float32).unsqueeze(-1)
    if 'spectrum_lsf_sigma' in item:
        s2 = cell_sum(np.nan_to_num(take('spectrum_lsf_sigma')) ** 2) / nn
        width = edges[1:] - edges[:-1]
        out['spectrum_lsf_sigma'] = torch.tensor(np.sqrt(s2 + width ** 2 / 12.0),
                                                 dtype=torch.float32).unsqueeze(-1)
    return out


def resample_to_grid(item: Dict, grid: np.ndarray, gap_factor: float = 5.0, mode: str = 'linear') -> Dict:
    """Resample one spectrum onto the part of `grid` inside its coverage.

    mode='area' box-averages native pixels per grid cell (antialiased); 'linear' interpolates
    and aliases when the native sampling is finer than the grid. Linear details:

    Grid points between two native pixels further apart than gap_factor x the
    median native spacing (chip or band gaps) are masked. A grid point is also
    masked if either bracketing native pixel is masked, NaN, or has ivar <= 0;
    variance is propagated with squared interpolation weights (neighbouring native
    pixels treated as independent; the covariance this induces between adjacent
    grid points is not represented).
    """
    if mode == 'area':
        return _area_average_to_grid(item, grid)
    if mode != 'linear':
        raise ValueError(f'unknown resample mode {mode!r}')
    lam = item['spectrum_lambda'].reshape(-1).double()
    order = torch.argsort(lam)
    lam = lam[order].numpy()
    keep = np.isfinite(lam) & (lam > 0)
    lam_valid = lam[keep]
    g = grid[(grid >= lam_valid[0]) & (grid <= lam_valid[-1])]

    r = np.clip(np.searchsorted(lam, g), 1, len(lam) - 1)
    l = r - 1
    dl = lam[r] - lam[l]
    w = np.where(dl > 0, (g - lam[l]) / np.where(dl > 0, dl, 1.0), 0.0)
    gap = dl > gap_factor * np.median(np.diff(lam_valid))

    def take(key):
        return item[key].reshape(-1)[order].double().numpy()

    def lerp(x):
        return (1 - w) * x[l] + w * x[r]

    out = {k: v for k, v in item.items() if not k.startswith('spectrum_')}
    flux = take('spectrum_flux')
    bad = gap | ~np.isfinite(flux[l]) | ~np.isfinite(flux[r])
    if 'spectrum_mask' in item:
        m = take('spectrum_mask') > 0
        bad |= m[l] | m[r]
    if 'spectrum_ivar' in item:
        iv = take('spectrum_ivar')
        ok = (iv[l] > 0) & (iv[r] > 0)
        # Independent native samples: Var((1-w) x_l + w x_r) = (1-w)^2 var_l + w^2 var_r.
        var = (1 - w) ** 2 / np.where(ok, iv[l], 1.0) + w ** 2 / np.where(ok, iv[r], 1.0)
        out['spectrum_ivar'] = torch.tensor(np.where(ok, 1.0 / var, 0.0), dtype=torch.float32).unsqueeze(-1)
        bad |= ~ok
    if 'spectrum_lsf_sigma' in item:
        out['spectrum_lsf_sigma'] = torch.tensor(lerp(take('spectrum_lsf_sigma')), dtype=torch.float32).unsqueeze(-1)
    out['spectrum_flux'] = torch.tensor(lerp(flux), dtype=torch.float32).unsqueeze(-1)
    out['spectrum_lambda'] = torch.tensor(g, dtype=torch.float32).unsqueeze(-1)
    out['spectrum_mask'] = torch.tensor(bad).unsqueeze(-1)
    return out


class OmniCollator:
    def __init__(
        self,
        patch_size: int,
        overlap: int,
        norm_type: str = 'standard',
        aion_compression: bool = False,
        omni_compression: bool = False,
        sigma_clip_threshold: Optional[float] = None, # 10.0
        combine_istd: bool = False,
        input_scaling: float = 1,
        clip_ivar: float = 100.0,
        max_seq_len: Optional[int] = None,
        add_mean_std: bool = True,
        per_patch_stats: bool = False,
        add_channel_dim: bool = False,
        collate_keys: List[str] = [
            'spectrum_flux', 'spectrum_lambda',
            # 'spectrum_ivar', 'spectrum_lsf_sigma', 'spectrum_mask'
        ],
        mask_noisy_patches_threshold: Optional[float] = None, # suggested 0.5
        min_valid_fraction_per_patch: Optional[float] = None,  # e.g. 0.25 → skip patches with <25% valid pixels
        max_wavelength_span_per_patch: Optional[float] = None,  # Å; filters cross-band patches (e.g. 10.0 for GALAH)
        patch_size_choices: Optional[List[int]] = None,  # FlexiViT-style variable P: sample one per batch
        patch_size_by_length: Optional[Dict] = None,  # length-adaptive P: {target_tokens, choices, jitter_prob}
        pad_to_max_seq_len: bool = False,  # always emit max_seq_len patches (zero-padding baseline)
        resample_grid: Optional[Dict] = None,  # make_resample_grid kwargs: interpolate onto one common grid
        resample_mode: str = 'linear',  # 'linear' or 'area' (see resample_to_grid)
    ):
        self.patch_size = patch_size
        self.overlap = overlap
        self.patchify = Patchify(patch_size=patch_size, overlap=overlap)
        # FlexiViT-style variable patch size. When set, one P is sampled per batch
        # (all spectra in a batch share it, so they still stack). The patcher pools
        # over however many pixels a patch has and patch_channels is P-independent,
        # so only this collator changes — the model needs no modification. Requires
        # add_mean_std=False so feature_dim stays exactly P (no stats pixels that
        # would break the (B,T,P,1) → (B,T,P,C) view the model relies on).
        self.patch_size_choices = list(patch_size_choices) if patch_size_choices else None
        if self.patch_size_choices is not None:
            if any(ps <= overlap for ps in self.patch_size_choices):
                raise ValueError(f'All patch_size_choices must exceed overlap={overlap}, '
                                 f'got {self.patch_size_choices}')
            if add_mean_std:
                raise ValueError('patch_size_choices requires add_mean_std=False so feature_dim '
                                 'equals P exactly; prepended stats break the P-agnostic patch view.')
        # Length-adaptive patch size. One P per batch: the choice nearest to L_max / target_tokens,
        # where L_max is the longest raw spectrum in the batch, so long inputs get larger patches and
        # token count stays near target_tokens. With probability jitter_prob the choice moves one step
        # up or down, so neighbouring P are seen in training. Deterministic (jitter_prob=0) at inference.
        self.patch_size_by_length = None
        if patch_size_by_length is not None:
            if patch_size_choices is not None:
                raise ValueError('patch_size_by_length and patch_size_choices are mutually exclusive')
            if add_mean_std:
                raise ValueError('patch_size_by_length requires add_mean_std=False (see patch_size_choices)')
            cfg = dict(patch_size_by_length)
            cfg['choices'] = sorted(int(c) for c in cfg['choices'])
            if any(c <= overlap for c in cfg['choices']):
                raise ValueError(f"All choices must exceed overlap={overlap}, got {cfg['choices']}")
            cfg.setdefault('jitter_prob', 0.0)
            self.patch_size_by_length = cfg
        self.preprocessor = SpectrumPreprocessor(
            norm_type=norm_type,
            aion_compression=aion_compression,
            omni_compression=omni_compression,
            sigma_clip_threshold=sigma_clip_threshold,
            combine_istd=combine_istd,
            input_scaling=input_scaling,
            clip_ivar=clip_ivar,
        )
        self.max_seq_len = max_seq_len
        self.pad_to_max_seq_len = pad_to_max_seq_len
        if pad_to_max_seq_len and max_seq_len is None:
            raise ValueError('pad_to_max_seq_len requires max_seq_len')
        self.resample_grid = make_resample_grid(**resample_grid) if resample_grid else None
        self.resample_mode = resample_mode
        self.add_mean_std = add_mean_std
        self.per_patch_stats = per_patch_stats
        self.add_channel_dim = add_channel_dim
        self.collate_keys = collate_keys
        self.mask_noisy_patches_threshold = mask_noisy_patches_threshold
        self.min_valid_fraction_per_patch = min_valid_fraction_per_patch
        self.max_wavelength_span_per_patch = max_wavelength_span_per_patch
        if min_valid_fraction_per_patch is not None:
            print(f'Will filter patches with <{min_valid_fraction_per_patch:.0%} valid pixels '
                  f'(={min_valid_fraction_per_patch * patch_size:.1f}/{patch_size} pixels)')
        if max_wavelength_span_per_patch is not None:
            print(f'Will filter cross-band patches with wavelength span >{max_wavelength_span_per_patch:.1f} Å')
        print(f'Will collate the following keys: {collate_keys}')

    def __call__(self, batch: List[Dict]) -> Dict:
        batch_size = len(batch)

        # 0. FlexiViT-style variable patch size: pick one P for this whole batch.
        # Every downstream step reads self.patch_size / self.patchify, so rebinding
        # them here reconfigures patchify, the sparse filters (threshold scales with
        # P), and the output feature_dim consistently. Each dataloader worker holds
        # its own collator copy and __call__ runs sequentially within a worker, so
        # this per-batch mutation is safe.
        if self.patch_size_choices is not None:
            ps = int(np.random.choice(self.patch_size_choices))
            self.patch_size = ps
            self.patchify = Patchify(patch_size=ps, overlap=self.overlap)

        if self.patch_size_by_length is not None:
            cfg = self.patch_size_by_length
            choices = cfg['choices']
            l_max = max(len(item['spectrum_flux']) for item in batch)
            k = int(np.argmin([abs(c - l_max / cfg['target_tokens']) for c in choices]))
            if cfg['jitter_prob'] > 0 and np.random.rand() < cfg['jitter_prob']:
                k = int(np.clip(k + np.random.choice([-1, 1]), 0, len(choices) - 1))
            self.patch_size = choices[k]
            self.patchify = Patchify(patch_size=self.patch_size, overlap=self.overlap)

        # 0.5. Resampled-input baseline: every spectrum onto one common grid.
        if self.resample_grid is not None:
            batch = [resample_to_grid(item, self.resample_grid, mode=self.resample_mode) for item in batch]

        # 1. Preprocess each spectrum
        processed = [self.preprocessor(item) for item in batch]

        # 2. Patchify
        patch_dicts = [self.patchify(p.flux) for p in processed]
        if self.preprocessor.combine_istd:
            istd_dicts = [self.patchify(p.istd) for p in processed]

        # 2.5. Compute sparse validity masks (before sequence length calculation)
        sparse_validity_masks = []
        for i, (item, p) in enumerate(zip(batch, processed)):
            length = len(patch_dicts[i]['patches'])
            current_patch_valid = patch_dicts[i]['patch_valid'][:length].clone()

            # Apply noisy patch filter
            if self.mask_noisy_patches_threshold is not None:
                mask_patches = self.patchify(p.mask, include_info=False, pad_value=1.0)
                bad_fraction = mask_patches[:length].float().mean(dim=-1)
                current_patch_valid = current_patch_valid & (bad_fraction < self.mask_noisy_patches_threshold)

            # Apply sparse patch filter using ivar <= 0 and/or spectrum_mask.
            # Both are checked so GALAH (no spectrum_mask) still benefits from ivar-based filtering.
            if self.min_valid_fraction_per_patch is not None:
                has_ivar = 'spectrum_ivar' in item
                has_mask = 'spectrum_mask' in item
                if has_ivar or has_mask:
                    bad_pixel = None
                    if has_ivar:
                        bad_pixel = (item['spectrum_ivar'].float() <= 0).float()
                    if has_mask:
                        msk = item['spectrum_mask'].float()
                        bad_pixel = msk if bad_pixel is None else (bad_pixel + msk).clamp(max=1.0)
                    bad_patches = self.patchify(bad_pixel, include_info=False, pad_value=1.0)
                    valid_pixels_per_patch = (1.0 - bad_patches[:length]).sum(dim=-1)
                    threshold = self.min_valid_fraction_per_patch * self.patch_size
                    sparse_filter = valid_pixels_per_patch >= threshold
                    current_patch_valid = current_patch_valid & sparse_filter
                elif i == 0:
                    import warnings
                    warnings.warn(
                        'min_valid_fraction_per_patch is set but neither spectrum_ivar nor '
                        'spectrum_mask found in batch items — sparse filtering is a no-op.',
                        stacklevel=3,
                    )

            # Filter cross-band patches: patches straddling a band boundary have a
            # wavelength span far larger than within-band patches (e.g. 700Å vs 1Å for GALAH).
            if self.max_wavelength_span_per_patch is not None and 'spectrum_lambda' in item:
                lam = item['spectrum_lambda']
                lam_patches = self.patchify(lam.float(), include_info=False, pad_value=0.0)
                valid_lam = lam_patches[:length].clamp(min=0.0)
                lam_max = valid_lam.max(dim=-1).values
                lam_min = valid_lam.where(valid_lam > 0, torch.full_like(valid_lam, float('inf'))).min(dim=-1).values
                span = lam_max - lam_min
                current_patch_valid = current_patch_valid & (span <= self.max_wavelength_span_per_patch)

            sparse_validity_masks.append(current_patch_valid)

        # 3. Determine sequence length based on valid patches only
        valid_patch_counts = [mask.sum().item() for mask in sparse_validity_masks]
        current_max = max(valid_patch_counts) if valid_patch_counts else 0
        if current_max == 0:
            raise ValueError(
                f'All patches in this batch were filtered out '
                f'(min_valid_fraction_per_patch={self.min_valid_fraction_per_patch}). '
                'Lower the threshold or check that quality masks are not overly aggressive.'
            )
        max_seq_len = current_max if self.max_seq_len is None else min(self.max_seq_len, current_max)
        if self.pad_to_max_seq_len:
            max_seq_len = self.max_seq_len

        # 4. Allocate output tensors
        patch_part_dim = self.patch_size * (2 if self.preprocessor.combine_istd else 1)
        stats_dim = 2 if self.add_mean_std else 0
        feature_dim = patch_part_dim + stats_dim

        patches = torch.zeros((batch_size, max_seq_len, feature_dim), dtype=torch.float32)
        patch_valid = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
        norm_vals = torch.zeros(batch_size, dtype=torch.float32)
        std_vals = torch.zeros(batch_size, dtype=torch.float32)

        # 5. Handle metadata keys (lambda, ivar, lsf, mask)
        meta_outputs: Dict[str, torch.Tensor] = {}
        for key in self.collate_keys:
            if key == 'spectrum_flux':
                continue
            if key == 'spectrum_mask':
                meta_outputs[key] = torch.ones((batch_size, max_seq_len, self.patch_size))
            else:
                meta_outputs[key] = torch.zeros((batch_size, max_seq_len, self.patch_size))

        # Per-pixel validity from the *processed* bad-pixel mask (survey mask ∪ NaN ∪
        # ivar<=0 ∪ sigma-clip). The emitted `spectrum_mask` metadata is only the *raw*
        # survey mask repatchified, so ~spectrum_mask would miss NaN/ivar/clipped pixels;
        # p.mask is the authoritative validity. Padded rows stay False (invalid).
        pixel_valid = torch.zeros((batch_size, max_seq_len, self.patch_size), dtype=torch.bool)
        # Inverse variance of the target pixels (after normalization + compression); see
        # SpectrumPreprocessor step 7.5. Used by the chi^2 loss and the val noise floor.
        has_target_ivar = all(p.target_ivar is not None for p in processed)
        if has_target_ivar:
            target_ivar = torch.zeros((batch_size, max_seq_len, self.patch_size), dtype=torch.float32)

        # 6. Fill the batch
        for i, (item, p) in enumerate(zip(batch, processed)):
            current_patch_valid = sparse_validity_masks[i]

            # Extract only valid patches
            valid_indices = torch.where(current_patch_valid)[0]
            n_valid = len(valid_indices)

            # Pad valid patches to max_seq_len
            valid_count = min(n_valid, max_seq_len)

            if self.preprocessor.combine_istd:
                all_patches = torch.cat([
                    patch_dicts[i]['patches'],
                    istd_dicts[i]['patches'],
                ], dim=-1)
                current_patches = all_patches[valid_indices[:valid_count]]
            else:
                current_patches = patch_dicts[i]['patches'][valid_indices[:valid_count]]

            # Fill into output (pad remainder with zeros)
            patches[i, :valid_count, stats_dim:] = current_patches
            patch_valid[i, :valid_count] = True

            norm_vals[i] = p.norm_val
            std_vals[i] = p.std_val

            if self.add_mean_std:
                flux_patches = patch_dicts[i]['patches'][valid_indices[:valid_count]]

                if self.per_patch_stats:
                    patches[i, :valid_count, 0] = flux_patches.mean(dim=-1)
                    patches[i, :valid_count, 1] = flux_patches.std(dim=-1)
                else:
                    patches[i, :valid_count, 0] = p.norm_val
                    patches[i, :valid_count, 1] = p.std_val

            # Metadata (lambda, ivar, lsf_sigma, mask)
            for key in meta_outputs:
                if key in item:
                    val = item[key]
                    if val.dtype == torch.bool:
                        val = val.float()
                    pad_val = 1.0 if key == 'spectrum_mask' else 0.0
                    if key != 'spectrum_mask':
                        val = torch.nan_to_num(val, nan=0.0)
                    p_meta = self.patchify(val, include_info=False, pad_value=pad_val)
                    meta_outputs[key][i, :valid_count] = p_meta[valid_indices[:valid_count]]
                elif key == 'spectrum_mask':
                    meta_outputs[key][i, :valid_count] = 0.0

            # Processed per-pixel validity, aligned through the same valid_indices
            # compaction as flux/metadata. pad_value=1.0 marks structural padding invalid.
            mask_patches = self.patchify(p.mask, include_info=False, pad_value=1.0)
            pixel_valid[i, :valid_count] = ~mask_patches[valid_indices[:valid_count]].bool()
            if has_target_ivar:
                tiv = self.patchify(p.target_ivar, include_info=False, pad_value=0.0)
                target_ivar[i, :valid_count] = tiv[valid_indices[:valid_count]]

        if self.add_channel_dim:
            patches = patches.unsqueeze(-1)                     # (B, T, D) → (B, T, D, 1)

        output = {
            'patches': patches,
            'patch_valid': patch_valid,
            'pixel_valid': pixel_valid,     # authoritative processed per-pixel validity
            'norm_val': norm_vals,
            'std_val': std_vals,
            **meta_outputs,                 # note: spectrum_mask here is the RAW survey mask only
        }
        if has_target_ivar:
            output['target_ivar'] = target_ivar

        if 'source' in batch[0]:
            output['sources'] = [item['source'] for item in batch]
        if 'id' in batch[0]:
            output['ids'] = [item['id'] for item in batch]
        if 'target' in batch[0]:
            output['target'] = collate_target(batch)

        return output


def collate_target(batch):
    targets = [item['target'] for item in batch]
    if isinstance(targets[0], np.generic):
        return torch.tensor([t.item() for t in targets])
    elif isinstance(targets[0], (int, float)):
        return torch.tensor(targets)
    elif isinstance(targets[0], (list, np.ndarray)):
        return torch.tensor(np.array(targets))
    elif isinstance(targets[0], torch.Tensor):
        return torch.stack(targets)
    else:
        raise TypeError(f'Unsupported target type: {type(targets[0])}')
