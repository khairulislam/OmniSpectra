---
license: mit
library_name: pytorch
pipeline_tag: feature-extraction
tags:
  - astronomy
  - spectroscopy
  - masked-autoencoder
  - foundation-model
---

# OmniSpectra

OmniSpectra is a masked autoencoder for astronomical spectra from instruments with different wavelength grids and resolutions. It anchors the positional code and the reconstruction query to physical wavelength, so each spectrum is used on its native pixel grid without resampling. The encoder returns one 384-dimensional token per 32 pixels and their mean as a spectrum embedding.

- Code: [github.com/khairulislam/OmniSpectra](https://github.com/khairulislam/OmniSpectra)
- Paper: [arXiv:2601.15351](https://arxiv.org/abs/2601.15351)

## Files

| File | Content |
|---|---|
| `config.json` | Constructor arguments of `OmniSpectra` |
| `model.safetensors` | Encoder and decoder weights |
| `model.ckpt` | The same weights as a Lightning checkpoint, for `downstream.embed` |

## Usage

The model code is in the GitHub repository. Run the following from its root.

```bash
git clone https://github.com/khairulislam/OmniSpectra.git
cd OmniSpectra
pip install -r requirements.txt huggingface_hub safetensors pyarrow
```

This example embeds real DESI and SDSS spectra from [Multimodal Universe](https://huggingface.co/MultimodalUniverse), which differ in pixel count and wavelength range, in one batch.

```python
import json

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem, hf_hub_download
from safetensors.torch import load_file

from downstream.embed import build_collator
from models.omnispectra import OmniSpectra

repo_id = "{repo_id}"
with open(hf_hub_download(repo_id, "config.json")) as f:
    model = OmniSpectra(**json.load(f))
model.load_state_dict(load_file(hf_hub_download(repo_id, "model.safetensors")))
model.eval()


def read_spectra(path, n=2):
    """First n spectra of a Multimodal Universe parquet file, as the collator expects them."""
    with HfFileSystem().open(f"datasets/MultimodalUniverse/{path}") as f:
        rows = next(pq.ParquetFile(f).iter_batches(batch_size=n, columns=["spectrum"])).to_pylist()
    return [
        {f"spectrum_{key}": torch.tensor(value, dtype=torch.bool if key == "mask" else torch.float32).unsqueeze(1)
         for key, value in row["spectrum"].items()}
        for row in rows
    ]


desi = read_spectra("desi/edr_sv3/train-00000-of-00007.parquet")
sdss = read_spectra("sdss/all/train-00000-of-00004.parquet")

batch = build_collator()(desi + sdss)
with torch.no_grad():
    out = model(batch)

for name, spectrum, valid in zip(["DESI", "DESI", "SDSS", "SDSS"], desi + sdss, out["valid"]):
    print(name, len(spectrum["spectrum_flux"]), "pixels ->", int(valid.sum()), "tokens")
print(out["embedding"].shape)  # (4, 384), one embedding per spectrum
```

For your own data, pass one dict per spectrum, every tensor of shape `(L, 1)` with `L` native pixels:

| Key | Type | Content |
|---|---|---|
| `spectrum_flux` | float32 | Flux |
| `spectrum_lambda` | float32 | Observed-frame wavelength in Angstrom |
| `spectrum_ivar` | float32 | Inverse variance of the flux |
| `spectrum_mask` | bool | True marks a bad pixel |
| `spectrum_lsf_sigma` | float32 | Line-spread-function sigma in Angstrom |

`out["tokens"]` has shape `(B, T, 384)`, and `out["valid"]` is False on padding tokens.

To cache tokens for a labelled HDF5 file and train a probe on them, download `model.ckpt` and follow the [reproduction guide](https://github.com/khairulislam/OmniSpectra/blob/main/docs/reproduce.md#downstream-probes):

```bash
hf download {repo_id} model.ckpt --local-dir pretrained
python -m downstream.embed --checkpoint pretrained/model.ckpt --targets Z_HP \
    --input train.hdf5 --output cache/train.hdf5
```

## Preprocessing

`build_collator()` applies the preprocessing used in pretraining. Use it, because the weights expect this input scale.

1. Mark pixels as bad if they are masked, NaN or have `ivar <= 0`, then apply iterative 5-sigma clipping.
2. Divide by the mean flux of the good pixels (floored at 0.1), subtract 1 and apply `arcsinh`.
3. Split into non-overlapping patches of 32 pixels. An incomplete last patch is dropped, as is any patch with at least 30% bad pixels.
4. Keep at most 800 patches.

Because of the floor in step 2, pass flux in the units of the [Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse) files. For DESI and SDSS these are 10^-17 erg/s/cm^2/Angstrom. Flux in erg/s/cm^2/Angstrom would fall entirely below the floor.

## Training

Self-supervised masked reconstruction with 50% of valid patches masked and an inverse-variance-weighted chi-squared loss (systematic noise floor 0.05), for 100,000 optimizer steps. Surveys were sampled in proportion to their size. No labels were used.

| Survey | Spectra | Wavelength (Angstrom) |
|---|---|---|
| DESI EDR | 1.0M | 3600-9824 |
| SDSS Legacy | 806K | 3788-9222 |
| BOSS | 2.0M | 3568-10387 |
| eBOSS | 1.1M | 3583-10370 |
| SEGUE-1 | 213K | 3800-9221 |
| SEGUE-2 | 111K | 3786-9219 |
| GALAH DR3 | 588K | 4714-7887 |
| APOGEE | 620K | 15152-16944 |

## Citation

```bibtex
@inproceedings{islam2027omnispectra,
  title         = {OmniSpectra: A Unified Foundation Model for Universal
                   Spectra Representation Learning},
  author        = {Islam, Md Khairul and Xia, Zeyu and Bolton, Adam S.
                   and Fox, Judy},
  booktitle     = {Proceedings of the AAAI Conference on Artificial
                   Intelligence},
  year          = {2027},
  eprint        = {2601.15351},
  archivePrefix = {arXiv}
}
```
