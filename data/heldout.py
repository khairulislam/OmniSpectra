"""Downstream test sets drawn from the pretraining held-out spectra.

GroupedSpectrumloader.setup holds out a seed-42 random 10% of every pretraining survey. A downstream
spectrum is eligible as a test item when it is in that held-out split and no spectrum within RADIUS
arcsec (other surveys, repeat observations) is in the pretraining train split. Applies to checkpoints
pretrained with that split.

Build the eligibility mask once (about 10 min, writes outputs/heldout_eligible.npy):
    python -m data.heldout
"""
from pathlib import Path

import h5py
import numpy as np
import torch

from data.dataset import list_hdf5_files, SDSSRegression, SDSSClassification, APOGEEParameters, GALAHParameters

DATA = Path('../Datasets')
PRETRAIN = ['desi', 'sdss', 'apogee_sdss_ii', 'galah']  # configs/data/omnicollator_panchromatic_grouped.yaml
RADIUS_ARCSEC = 3.0
ELIGIBLE_PATH = Path('outputs/heldout_eligible.npy')


def real(p):
    return str(Path(p).resolve())


def pretrain_layout():
    """Per survey: file -> (global offset, length); survey start offsets; lengths; 'in train split' over the corpus."""
    files, lengths = {}, []
    for s in PRETRAIN:
        offs, n = {}, 0
        for p in list_hdf5_files(DATA / s):
            with h5py.File(p, 'r') as f:
                m = len(f['object_id'])
            offs[real(p)] = (n, m)
            n += m
        files[s] = offs
        lengths.append(n)
    # replicates GroupedSpectrumloader.setup: n_val = int(0.1 * len), randperm per survey after one manual_seed
    torch.manual_seed(42)
    in_train = np.ones(sum(lengths), dtype=bool)
    off = 0
    for length in lengths:
        perm = torch.randperm(length) + off
        in_train[perm[:max(1, int(length * 0.1))].numpy()] = False
        off += length
    starts = np.concatenate([[0], np.cumsum(lengths)])
    return files, dict(zip(PRETRAIN, starts[:-1])), lengths, in_train


def corpus_xyz():
    """Unit vectors of every pretraining spectrum, in global index order."""
    ra, dec = [], []
    for s in PRETRAIN:
        for p in list_hdf5_files(DATA / s):
            with h5py.File(p, 'r') as f:
                ra.append(f['ra'][:].astype(np.float64))
                dec.append(f['dec'][:].astype(np.float64))
    ra, dec = np.deg2rad(np.concatenate(ra)), np.deg2rad(np.concatenate(dec))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)


def build_eligible(radius=RADIUS_ARCSEC):
    from scipy.spatial import cKDTree
    _, _, lengths, in_train = pretrain_layout()
    xyz = corpus_xyz()
    assert len(xyz) == sum(lengths)
    tree = cKDTree(xyz)
    r = 2 * np.sin(np.deg2rad(radius / 3600) / 2)  # chord length on the unit sphere
    held = np.flatnonzero(~in_train)
    eligible = np.zeros(len(in_train), dtype=bool)
    for i in range(0, len(held), 50000):
        chunk = held[i:i + 50000]
        nbrs = tree.query_ball_point(xyz[chunk], r)
        eligible[chunk] = [not in_train[nb].any() for nb in nbrs]
    return eligible


def load_eligible():
    if not ELIGIBLE_PATH.exists():
        raise FileNotFoundError(f'{ELIGIBLE_PATH} missing; build it with `python -m data.heldout`')
    return np.load(ELIGIBLE_PATH)


def dataset_eligible(dataset):
    """Boolean mask over a downstream dataset: item i may be a test item (held out, no train counterpart)."""
    files, start, _, _ = pretrain_layout()
    if isinstance(dataset, (SDSSRegression, SDSSClassification)):
        survey = 'sdss'
        if isinstance(dataset, SDSSRegression):
            local = list(dataset.true_indices)
        else:
            local = [(fi, j) for fi, m in enumerate(dataset._lengths) for j in range(m)]
    elif isinstance(dataset, APOGEEParameters):
        survey, local = 'apogee_sdss_ii', list(dataset._valid_indices)
    elif isinstance(dataset, GALAHParameters):
        survey, local = 'galah', [(fi, j) for _, fi, j in dataset._valid_indices]
    else:
        raise TypeError(f'no pretraining held-out mapping for {type(dataset).__name__}')
    gidx = np.array([start[survey] + files[survey][real(dataset.file_paths[fi])][0] + row for fi, row in local])
    return load_eligible()[gidx]


_state = {'heldout': False}


def heldout_split(dataset, eligible, n_total, test_split, seed):
    """(train, test) subsets: test from eligible items only, train from the remaining items.

    The test draw is the first n_test of one seeded permutation of the eligible items, so for a fixed
    seed the test set is the same across train sizes.
    """
    from torch.utils.data import Subset
    g = torch.Generator().manual_seed(seed)
    n_test = int(round(n_total * test_split))
    elig = np.flatnonzero(eligible)
    if n_test > len(elig):
        raise ValueError(f'{n_test} test items requested, only {len(elig)} eligible held-out items')
    test = elig[torch.randperm(len(elig), generator=g).numpy()[:n_test]]
    rest = np.setdiff1d(np.arange(len(eligible)), test)
    train = rest[torch.randperm(len(rest), generator=g).numpy()[:n_total - n_test]]
    return Subset(dataset, train.tolist()), Subset(dataset, test.tolist())


if __name__ == '__main__':
    el = build_eligible()
    ELIGIBLE_PATH.parent.mkdir(exist_ok=True)
    np.save(ELIGIBLE_PATH, el)
    print(f'eligible {el.sum():,} of {len(el):,} corpus spectra -> {ELIGIBLE_PATH}')
