# OmniSpectra: A Unified Foundation Model for Universal Spectra Representation Learning

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue?style=flat-square)](https://arxiv.org/abs/2601.15351)
[![arXiv](https://img.shields.io/badge/arXiv-2601.15351-b31b1b?style=flat-square)](https://arxiv.org/abs/2601.15351)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-yellow?style=flat-square)](https://huggingface.co/khairulislam/OmniSpectra)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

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

---

## Overview

OmniSpectra is a masked-autoencoder foundation model for astronomical spectra from instruments with different wavelength grids and resolutions. It anchors the positional code and the reconstruction query to physical wavelength $\lambda$ instead of pixel index, so every spectrum is used at its native resolution without resampling. Spectra are 1D signals of flux over wavelength, and different instruments sample them on different grids.

- **11.6M** parameters, against 314M for AION-1 and 370M for AstroCLIP
- **1,387** spectra/s on DESI, against 172 spectra/s for AION-1
- **6 / 6** stellar-parameter tasks and **3 / 3** classification tasks with the best score, against seven baselines

---

## Method

<p align="center">
  <em><strong>Fig. 1. Architecture.</strong> The tokenizer groups every $P=32$ native pixels into one token, so sequence length follows the instrument. The encoder places each token in continuous $\log\lambda$ space with a sinusoidal code and rotary rotation of attention queries and keys. A cross-attention Fourier decoder reconstructs the flux at every native wavelength, and a line-spread-function (LSF) gate attenuates frequencies above the instrument resolution.</em>
  <br><br>
  <img src="docs/figures/architecture.png" alt="OmniSpectra architecture" width="800"/>
</p>

A redshift (a Doppler-like stretch of the spectrum) multiplies every wavelength by the same factor $(1+z)$, which is a constant shift in $\log\lambda$. With rotary embeddings on $\log\lambda$, this shift cancels in relative token distances. Pretraining masks 50% of the valid patches and minimizes an inverse-variance-weighted $\chi^2$ on the masked pixels. The encoder has 6 layers of width 384 and the decoder has 4 layers of width 128.

---

## Experiments

The encoder is frozen and a cross-attention pooling head is trained per task. Results are averaged over 5 seeds.

<p align="center">
  <em><strong>Fig. 2. Inference on identical DESI batches</strong> (batch size 64). Throughput, peak GPU memory and parameters active on spectral input. OmniSpectra reaches the highest throughput of all models. Its native-resolution tokens give shorter sequences than per-pixel and fixed-length baselines, which also lowers peak memory.</em>
  <br><br>
  <img src="docs/figures/inference_benchmark_desi.png" alt="Inference throughput, memory and parameters on DESI" width="600"/>
</p>

<p align="center">
  <em><strong>Fig. 3. Cross-instrument transfer.</strong> Average $R^2$ after pretraining on SDSS only and evaluating on DESI and near-infrared APOGEE. Both wavelength-encoding models stay robust, and OmniSpectra has the higher average. The index-based Perceiver degrades sharply on redshift prediction.</em>
  <br><br>
  <img src="docs/figures/cross_instrument_transfer_avg_equal.png" alt="Cross-instrument transfer" width="380"/>
</p>

---

## Dataset

Pretraining uses eight spectroscopic surveys, about 6.4M spectra in total, obtained from the [Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse) collection. Each survey enters at its own pixel grid, so sequence length varies across sources.

| Survey | Spectra | Pixels | Wavelength (Å) | Resolution $R$ | Targets |
|---|---|---|---|---|---|
| DESI EDR | 1.0M | 7,781 | 3600–9824 | 2K–5.5K | Galaxies, quasars, stars |
| SDSS Legacy | 806K | 3,865 | 3788–9222 | 1.5K–2.5K | Galaxies, quasars |
| BOSS | 2.0M | 4,651 | 3568–10387 | 1.5K–2.6K | Red galaxies, quasars |
| eBOSS | 1.1M | 4,616 | 3583–10370 | 1.5K–2.6K | Quasars, emission-line galaxies |
| SEGUE-1 | 213K | 3,851 | 3800–9221 | 1.5K–2.5K | Stars |
| SEGUE-2 | 111K | 3,866 | 3786–9219 | 1.5K–2.5K | Stars |
| GALAH DR3 | 588K | 16,384 | 4714–7887 | 28K–34K | Stars |
| APOGEE | 620K | 7,514 | 15152–16944 | ~22.5K | Stars |

Pixels is the native pixel count per spectrum. $R=\lambda/\Delta\lambda$ is the nominal spectral resolution (K $=10^3$).

---

## Installation

```bash
git clone https://github.com/khairulislam/OmniSpectra.git
cd OmniSpectra
pip install -r requirements.txt
python train.py experiment=omnispectra
```

Pretrained weights and an example on DESI and SDSS spectra are on [Hugging Face](https://huggingface.co/khairulislam/OmniSpectra).

Data layout, ablation overrides, multi-GPU settings and the downstream probes are in the [reproduction guide](docs/reproduce.md). Run the tests with `python -m pytest tests`.

---

## Acknowledgments

We acknowledge support from the **National Science Foundation** under Cooperative Agreement 2421782, the **Simons Foundation** through award MPS-AI-00010515, and NSF Simons Cosmic AI Seed Grant AWD-006703. We are grateful for the resources and support provided by UVA Research Computing.

<p align="center">
  <img src="docs/logos/uva_logo_primary.png" alt="University of Virginia" height="48"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/NSF-Symbol.png" alt="National Science Foundation" height="72"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/Cosmic-AI-Formal.jpg" alt="Cosmic-AI" height="72"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/Simons-Foundation-Logo_blue.png" alt="Simons Foundation" height="48"/>
</p>

## License

MIT, see `LICENSE`.
