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

Set `paths.data_dir` (or the `OMNISPECTRA_DATA_DIR` environment variable) to a directory with one sub-folder per survey: `desi`, `sdss`, `apogee_sdss_ii` and `galah`. Each sub-folder holds HDF5 files that the readers in `data/dataset.py` load. Each spectrum provides flux, wavelength, inverse variance, a pixel mask and the LSF width. The GALAH reader expects the HDF5 layout written by the GALAH DR3 builder of the [Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse) project.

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

## Downstream probes

A downstream task freezes the pretrained encoder and trains a small head on its tokens. Two steps:

1. `downstream.embed` runs the encoder over labelled HDF5 files and caches the tokens. Each file holds `spectrum_flux`, `spectrum_lambda`, `spectrum_ivar`, `spectrum_mask`, `spectrum_lsf_sigma`, and one array per target.
2. `downstream.probe` trains a learnable-query cross-attention layer and an MLP on the cached tokens. It holds out 10% of the training file for model selection and evaluates the test file once.

```bash
python -m downstream.embed --checkpoint model.ckpt --targets Z_HP \
    --input train.hdf5 test.hdf5 --output cache/train.hdf5 cache/test.hdf5
python -m downstream.probe --train cache/train.hdf5 --test cache/test.hdf5 \
    --targets Z_HP --relative --output results/redshift.json
```

`--relative` reports redshift residuals as $(z_\mathrm{pred} - z_\mathrm{true}) / (1 + z_\mathrm{true})$. Pass several names to `--targets` for multi-output tasks such as stellar parameters.

### Stellar parameters from DESI MWS

`data_prep.merge_desi_mws` pairs DESI spectra with FERRE `TEFF`, `LOGG` and `FEH` from the DESI EDR MWS catalog (`mwsall-pix-fuji.fits`), keeping `RVS_WARN == 0` and physical labels. It writes `desi_mws_train.hdf5` and `desi_mws_test.hdf5`, which `downstream.embed` accepts directly.

```bash
python -m data_prep.merge_desi_mws --desi-root $DATA/desi --mws-fits mwsall-pix-fuji.fits --save-dir $DATA/merged_desi_mws
python -m downstream.embed --checkpoint model.ckpt --targets TEFF LOGG FEH \
    --input $DATA/merged_desi_mws/desi_mws_{train,test}.hdf5 --output cache/mws_train.hdf5 cache/mws_test.hdf5
python -m downstream.probe --train cache/mws_train.hdf5 --test cache/mws_test.hdf5 --targets TEFF LOGG FEH
```

### Stellar parameters from APOGEE

The paper's APOGEE result uses a 12,500-spectrum random sample of APOGEE DR17 (ASPCAP `teff`, `logg`, `fe_h`), split 80/20, and averages five runs. `data_prep.sample_apogee` draws one run's sample; run it with `--seed 43` to `--seed 47`. The probe regresses $\log_{10} T_\mathrm{eff}$, `LOGG` and `FEH`, and reports $R^2$ in that space and $\sigma_\mathrm{MAD}$ in K and dex.

```bash
python -m data_prep.sample_apogee --root $DATA/apogee_sdss_ii --save-dir $DATA/apogee_probe_s43 --seed 43
python -m downstream.embed --checkpoint model.ckpt --targets TEFF LOGG FEH --max-seq-len 400 \
    --input $DATA/apogee_probe_s43/apogee_{train,test}.hdf5 --output cache/apogee_train.hdf5 cache/apogee_test.hdf5
python -m downstream.probe --train cache/apogee_train.hdf5 --test cache/apogee_test.hdf5 \
    --targets TEFF LOGG FEH --log-targets TEFF --seed 43
```

## Tests

```bash
python -m pytest tests
```

## License

MIT, see `LICENSE`.
