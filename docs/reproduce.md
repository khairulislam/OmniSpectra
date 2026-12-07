# Reproducing OmniSpectra

Commands for installing, pretraining and running the downstream probes. Back to the [README](../README.md).

## Model configuration

Each component in the paper's ablation is a config override.

| Component | Reported setting | Ablation setting |
|---|---|---|
| Tokenizer | `patcher_mode=wavelength_anchored` | `patcher_mode=linear` |
| Positional code | `pos_encoding=log_lambda_hybrid` | `pos_encoding=index` |
| Decoder | `use_implicit_decoder=true` | `use_implicit_decoder=false` |
| LSF gate | `use_lsf_bandlimited_decoder=true` | `use_lsf_bandlimited_decoder=false` |

## Setup

```bash
pip install -r requirements.txt
```

## Data

Set `paths.data_dir` (or the `OMNISPECTRA_DATA_DIR` environment variable) to a directory with one sub-folder per survey: `desi`, `sdss`, `apogee_sdss_ii` and `galah`. Each sub-folder holds HDF5 files that the readers in `data/dataset.py` load. Each spectrum provides flux, wavelength, inverse variance, a pixel mask and the LSF width. The GALAH reader expects the HDF5 layout written by the GALAH DR3 builder of the [Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse) project.

`data/collator.py` normalizes each spectrum, applies arcsinh compression, and splits it into patches of $P$ native pixels, so sequence length varies by survey. `GroupedSpectrumloader` draws every training batch from a single survey, with survey $s$ chosen with probability proportional to $n_s^{\alpha}$ (`sampling_alpha`).

## Pretraining

```bash
# all four surveys: 100K steps, global batch 192 (64 per GPU x 3 GPUs)
python train.py experiment=omnispectra

# SDSS only, for the cross-survey generalization test
python train.py experiment=omnispectra_sdss

# one ablation arm
python train.py experiment=omnispectra model.pos_encoding=index
```

On one GPU, add `+trainer.accumulate_grad_batches=3 trainer.limit_train_batches=15000` to keep the global batch at 192 and the epoch length unchanged. Training logs `val_gap`, the mean over surveys of the normalized excess mean squared error, and checkpoints on it. The pixel-pooled `val_loss` is dominated by the noisiest survey.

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

### Stellar parameters from APOGEE and GALAH

The paper's APOGEE result uses a 12,500-spectrum random sample of APOGEE DR17 (ASPCAP `teff`, `logg`, `fe_h`), split 80/20, and averages five runs. `data_prep.sample_stellar` draws one run's sample and split; run it with `--seed 43` to `--seed 47`. GALAH uses the same protocol with `--survey galah`. It keeps stars with `flag_sp == 0` and `flag_fe_h == 0`, and it is not a result in the paper. The probe regresses $\log_{10} T_\mathrm{eff}$, `LOGG` and `FEH`, and reports $R^2$ in that space and $\sigma_\mathrm{MAD}$ in K and dex.

```bash
python -m data_prep.sample_stellar --survey apogee --root $DATA/apogee_sdss_ii --save-dir $DATA/apogee_probe_s43 --seed 43
python -m downstream.embed --checkpoint model.ckpt --targets TEFF LOGG FEH --max-seq-len 400 \
    --input $DATA/apogee_probe_s43/apogee_{train,test}.hdf5 --output cache/apogee_train.hdf5 cache/apogee_test.hdf5
python -m downstream.probe --train cache/apogee_train.hdf5 --test cache/apogee_test.hdf5 \
    --targets TEFF LOGG FEH --log-targets TEFF --seed 43
```

### Redshift and galaxy properties from DESI and PROVABGS

`data_prep.merge_provabgs_desi` matches the PROVABGS catalog to DESI spectra on `TARGETID` and derives the labels from the best-fit SED model (requires `pip install provabgs`): `Z_HP`, `LOG_MSTAR`, `TAGE_MW`, `Z_MW` (natural log of the mass-weighted metallicity) and `sSFR`, defined as $\log_{10}(\mathrm{SFR}/M_\star)$ with $M_\star$ the surviving stellar mass. Redshift uses `--targets Z_HP --relative`. Galaxy properties use `--targets Z_MW LOG_MSTAR TAGE_MW sSFR`.

```bash
python -m data_prep.merge_provabgs_desi --desi-root $DATA/desi --provabgs-path provabgs.hdf5 --save-dir $DATA/provabgs_desi_merged
```

## Reproducibility

Every random step takes a seed: the sample and split in `data_prep`, and the validation split, head initialization and batch order in `downstream.probe`. The same seed gives the same result on the same hardware. GPU kernels can still differ in the last digits across devices.

## Tests

```bash
python -m pytest tests
```
