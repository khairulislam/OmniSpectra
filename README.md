# OmniSpectra

Code for OmniSpectra, a masked-autoencoder foundation model for astronomical spectra from instruments with different wavelength grids and resolutions. The model anchors both the positional code and the reconstruction query to physical wavelength $\lambda$ instead of pixel or patch index.

This repository is released in phases. It currently contains the model, the data pipeline and the pretraining entry point. Downstream evaluation code will follow.

## Model

OmniSpectra has three components, each of which the paper's ablation swaps for a conventional alternative.

| Component | Reported setting | Ablation setting (config override) |
|---|---|---|
| Tokenizer | Attention-pooled patches of $P=32$ pixels (`patcher_mode=wavelength_anchored`) | Mean pooling of linearly projected pixels (`patcher_mode=linear`) |
| Positional code | Sinusoid of $\log\lambda - \log\lambda_0$ added to each token, plus rotary rotation of attention queries and keys by the same coordinate (`pos_encoding=log_lambda_hybrid`) | Learned embedding of patch index (`pos_encoding=index`) |
| Decoder | Implicit Fourier decoder queried at every native wavelength (`use_implicit_decoder=true`) | One value per patch, broadcast over its pixels (`use_implicit_decoder=false`) |
| LSF gate | Fourier basis attenuated above the instrument line-spread-function (LSF) resolution (`use_lsf_bandlimited_decoder=true`) | No gate (`use_lsf_bandlimited_decoder=false`) |

The encoder has 6 layers of width 384 and the decoder has 4 layers of width 128. Pretraining masks 50% of the valid patches and minimizes an inverse-variance-weighted $\chi^2$ on the masked pixels.

## Setup

```bash
pip install -r requirements.txt
```

## Data

Set `paths.data_dir` (or the `OMNISPECTRA_DATA_DIR` environment variable) to a directory with one sub-folder per survey: `desi`, `sdss`, `apogee_sdss_ii` and `galah`. Each sub-folder holds HDF5 files that the readers in `data/dataset.py` load. Each spectrum provides flux, wavelength, inverse variance, a pixel mask and the LSF width.

`data/collator.py` normalizes each spectrum, applies arcsinh compression, and splits it into patches of $P$ native pixels, so sequence length varies by survey. `GroupedSpectrumloader` draws every training batch from a single survey, with survey $s$ chosen with probability proportional to $n_s^{\alpha}$ (`sampling_alpha`).

## Pretraining

```bash
# all four surveys: 40K steps, global batch 192 (96 x 2 accumulation steps x 1 GPU)
python train.py experiment=omnispectra

# SDSS only, for the cross-survey generalization test
python train.py experiment=omnispectra_sdss

# one ablation arm
python train.py experiment=omnispectra model.pos_encoding=index
```

When training on more than one GPU, lower `trainer.accumulate_grad_batches` to keep the global batch at 192. Training logs `val_gap`, the mean over surveys of the normalized excess mean squared error, and checkpoints on it. The pixel-pooled `val_loss` is dominated by the noisiest survey.

## Tests

```bash
python -m pytest tests
```

## License

MIT, see `LICENSE`.
