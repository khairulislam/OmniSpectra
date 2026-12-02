"""Cache frozen OmniSpectra encoder tokens for a labelled HDF5 spectra file.

The input file holds per-spectrum arrays `spectrum_flux`, `spectrum_lambda`,
`spectrum_ivar`, `spectrum_mask`, `spectrum_lsf_sigma` (as in the pretraining
data) plus one array per requested target. The output file stores

    embeddings  (N, max_seq_len, D) float16, zero-padded
    n_tokens    (N,) int32, number of valid tokens in each row
    <target>    copied from the input, one dataset per target

Usage:
    python -m downstream.embed --checkpoint model.ckpt --input train.hdf5 \
        --output train_emb.hdf5 --targets Z_HP
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.collator import OmniCollator
from models.omnispectra import OmniSpectra

SPECTRUM_KEYS = ["spectrum_flux", "spectrum_lambda", "spectrum_ivar", "spectrum_mask", "spectrum_lsf_sigma"]
PATCH_SIZE = 32
MAX_SEQ_LEN = 800


def build_collator(max_seq_len: int = MAX_SEQ_LEN) -> OmniCollator:
    """The collator used in pretraining (configs/data/panchromatic.yaml)."""
    return OmniCollator(
        patch_size=PATCH_SIZE,
        max_seq_len=max_seq_len,
        sigma_clip_threshold=5.0,
        mask_noisy_patches_threshold=0.3,
        collate_keys=["spectrum_lambda", "spectrum_lsf_sigma", "spectrum_mask", "spectrum_ivar"],
    )


class SpectraFile(Dataset):
    """Reads one spectrum per item from an HDF5 file, opened lazily per worker."""

    def __init__(self, path: str, keys=SPECTRUM_KEYS):
        self.path, self._file = path, None
        with h5py.File(path, "r") as f:
            self.keys = [k for k in keys if k in f]
            self.length = len(f["spectrum_flux"])
        if "spectrum_flux" not in self.keys:
            raise KeyError(f"{path} has no 'spectrum_flux'")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        item = {}
        for key in self.keys:
            dtype = torch.bool if key == "spectrum_mask" else torch.float32
            item[key] = torch.tensor(self._file[key][idx], dtype=dtype).unsqueeze(1)
        return item


def load_encoder(checkpoint: str, device: str) -> OmniSpectra:
    model = OmniSpectra.load_from_checkpoint(checkpoint, map_location="cpu")
    return model.to(device).eval()


@torch.no_grad()
def embed_file(model, input_path, output_path, targets, batch_size=64, num_workers=4,
               max_seq_len=MAX_SEQ_LEN, device="cuda", progress=True):
    dataset = SpectraFile(input_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=build_collator(max_seq_len))
    n, dim = len(dataset), model.hparams.encoder_embed_dim

    with h5py.File(input_path, "r") as src:
        missing = [t for t in targets if t not in src]
        if missing:
            raise KeyError(f"targets not in {input_path}: {missing}")
        target_values = {t: src[t][:] for t in targets}

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as out:
        # About 4 MB per chunk keeps random row reads cheap for any token count.
        chunk_rows = max(1, min(n, (4 * 1024 * 1024) // (max_seq_len * dim * 2)))
        emb = out.create_dataset("embeddings", shape=(n, max_seq_len, dim), dtype="float16",
                                 chunks=(chunk_rows, max_seq_len, dim), compression="lzf")
        counts = out.create_dataset("n_tokens", shape=(n,), dtype="int32")
        pos = 0
        for batch in tqdm(loader, disable=not progress):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            tokens = model(batch)["tokens"]
            valid = batch["patch_valid"].bool()
            b, t = valid.shape
            padded = torch.zeros(b, max_seq_len, dim, dtype=torch.float16)
            padded[:, :t] = (tokens * valid.unsqueeze(-1)).cpu().half()
            emb[pos:pos + b] = padded.numpy()
            counts[pos:pos + b] = valid.sum(1).cpu().numpy()
            pos += b
        for name, values in target_values.items():
            out.create_dataset(name, data=values)
    return output_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, nargs="+", help="HDF5 files, e.g. train and test")
    p.add_argument("--output", required=True, nargs="+", help="One output path per input")
    p.add_argument("--targets", required=True, nargs="+")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN,
                   help="patch cap per spectrum; also the stored token length (APOGEE has ~375 patches)")
    args = p.parse_args()
    if len(args.input) != len(args.output):
        p.error("--input and --output must have the same length")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_encoder(args.checkpoint, device)
    for src, dst in zip(args.input, args.output):
        embed_file(model, src, dst, args.targets, args.batch_size, args.num_workers,
                   max_seq_len=args.max_seq_len, device=device)


if __name__ == "__main__":
    main()
