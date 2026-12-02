from typing import Any, Dict, List, Optional

import numpy as np
import torch

from data.preprocessor import SpectrumPreprocessor


class Patchify(torch.nn.Module):
    """Splits a (T, 1) spectrum into non-overlapping patches of `patch_size` pixels."""

    def __init__(self, patch_size: int, pad: bool = True):
        super().__init__()
        self.patch_size = patch_size
        self.pad = pad

    def patchify_spectrum(self, x: torch.Tensor, include_info: bool = True, pad_value: float = 0.0):
        if x.dtype == torch.bool:
            x = x.to(torch.float32)
        T, C = x.shape
        assert C == 1, f'Spectrum channel must be 1D, got {C}'
        assert T >= self.patch_size, f'Spectrum must be at least {self.patch_size} points long'

        pad_len = 0
        if self.pad:
            pad_len = (self.patch_size - (T % self.patch_size)) % self.patch_size
            if pad_len > 0:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad_len), value=pad_value)

        patches = x[: x.shape[0] // self.patch_size * self.patch_size].T.reshape(-1, self.patch_size)
        if not include_info:
            return patches

        valid = torch.ones(patches.shape[0], dtype=torch.bool, device=x.device)
        if pad_len > 0:
            valid[-1] = False
        return patches, valid

    def forward(self, x: torch.Tensor, include_info: bool = True, pad_value: float = 0.0) -> Any:
        output = self.patchify_spectrum(x, include_info=include_info, pad_value=pad_value)
        if include_info:
            return {'patches': output[0], 'patch_valid': output[1]}
        return output


class OmniCollator:
    """Patchifies variable-length spectra into fixed-size patches of P native pixels.

    Args:
        patch_size: Pixels per patch (P).
        max_seq_len: Cap on patches per spectrum; None keeps every valid patch.
        sigma_clip_threshold: Iterative sigma clipping (removes outliers before arcsinh).
        mask_noisy_patches_threshold: Drop patches whose bad-pixel fraction is >= this.
        collate_keys: Per-pixel metadata keys patchified alongside the flux.
    """

    def __init__(
        self,
        patch_size: int,
        max_seq_len: Optional[int] = None,
        sigma_clip_threshold: Optional[float] = None,
        mask_noisy_patches_threshold: Optional[float] = None,
        collate_keys: List[str] = [
            'spectrum_lambda', 'spectrum_lsf_sigma', 'spectrum_mask', 'spectrum_ivar',
        ],
    ):
        self.patch_size = patch_size
        self.patchify = Patchify(patch_size=patch_size)
        self.preprocessor = SpectrumPreprocessor(sigma_clip_threshold=sigma_clip_threshold)
        self.max_seq_len = max_seq_len
        self.collate_keys = [k for k in collate_keys if k != 'spectrum_flux']
        self.mask_noisy_patches_threshold = mask_noisy_patches_threshold

    def __call__(self, batch: List[Dict]) -> Dict:
        batch_size = len(batch)

        # 1. Preprocess and patchify each spectrum
        processed = [self.preprocessor(item) for item in batch]
        patch_dicts = [self.patchify(p.flux) for p in processed]

        # 2. Per-patch validity: structural padding and noisy-patch filter
        patch_masks = []
        for pd, p in zip(patch_dicts, processed):
            length = len(pd['patches'])
            valid = pd['patch_valid'][:length].clone()
            if self.mask_noisy_patches_threshold is not None:
                mask_patches = self.patchify(p.mask, include_info=False, pad_value=1.0)
                bad_fraction = mask_patches[:length].float().mean(dim=-1)
                valid = valid & (bad_fraction < self.mask_noisy_patches_threshold)
            patch_masks.append(valid)

        # 3. Sequence length from valid patches only
        current_max = max(m.sum().item() for m in patch_masks)
        if current_max == 0:
            raise ValueError('All patches in this batch were filtered out; check the quality masks.')
        max_seq_len = current_max if self.max_seq_len is None else min(self.max_seq_len, current_max)

        # 4. Allocate output tensors
        P = self.patch_size
        patches = torch.zeros((batch_size, max_seq_len, P), dtype=torch.float32)
        patch_valid = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
        norm_vals = torch.zeros(batch_size, dtype=torch.float32)
        std_vals = torch.zeros(batch_size, dtype=torch.float32)
        meta_outputs: Dict[str, torch.Tensor] = {
            key: (torch.ones if key == 'spectrum_mask' else torch.zeros)((batch_size, max_seq_len, P))
            for key in self.collate_keys
        }
        # Per-pixel validity from the processed bad-pixel mask (survey mask, NaN, ivar<=0,
        # sigma clip). The emitted `spectrum_mask` is only the raw survey mask.
        pixel_valid = torch.zeros((batch_size, max_seq_len, P), dtype=torch.bool)
        # Inverse variance of the target pixels (after normalization + compression), used
        # by the chi^2 loss.
        has_target_ivar = all(p.target_ivar is not None for p in processed)
        if has_target_ivar:
            target_ivar = torch.zeros((batch_size, max_seq_len, P), dtype=torch.float32)

        # 5. Fill the batch
        for i, (item, p) in enumerate(zip(batch, processed)):
            valid_indices = torch.where(patch_masks[i])[0]
            valid_count = min(len(valid_indices), max_seq_len)
            idx = valid_indices[:valid_count]

            patches[i, :valid_count] = patch_dicts[i]['patches'][idx]
            patch_valid[i, :valid_count] = True
            norm_vals[i] = p.norm_val
            std_vals[i] = p.std_val

            for key in meta_outputs:
                if key in item:
                    val = item[key]
                    if val.dtype == torch.bool:
                        val = val.float()
                    if key != 'spectrum_mask':
                        val = torch.nan_to_num(val, nan=0.0)
                    pad_val = 1.0 if key == 'spectrum_mask' else 0.0
                    meta_outputs[key][i, :valid_count] = self.patchify(
                        val, include_info=False, pad_value=pad_val)[idx]
                elif key == 'spectrum_mask':
                    meta_outputs[key][i, :valid_count] = 0.0

            mask_patches = self.patchify(p.mask, include_info=False, pad_value=1.0)
            pixel_valid[i, :valid_count] = ~mask_patches[idx].bool()
            if has_target_ivar:
                target_ivar[i, :valid_count] = self.patchify(
                    p.target_ivar, include_info=False, pad_value=0.0)[idx]

        output = {
            'patches': patches.unsqueeze(-1),   # (B, T, P, 1)
            'patch_valid': patch_valid,
            'pixel_valid': pixel_valid,
            'norm_val': norm_vals,
            'std_val': std_vals,
            **meta_outputs,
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
