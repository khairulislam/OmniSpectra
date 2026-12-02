from torch.utils.data import Dataset
import lightning as L
import torch, os
from data.dataset import MixedHDF5Spectra, DatasetGroupedBatchSampler
from data.heldout import heldout_split
from torch.utils.data import random_split

def running_on_windows():
    return os.name == 'nt'

def _split_generator(seed):
    """Seeded generator for random_split / samplers; None keeps the global RNG."""
    return None if seed is None else torch.Generator().manual_seed(seed)


class Spectrumloader(L.LightningDataModule):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = True,
        collate_fn = None,
        max_size: int=None,
        prefetch_factor: int = None,
        test_split=0.1,
        data_limit:int = None,
        seed: int = None,
        test_mask=None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=['dataset', 'test_mask'])
        self.dataset = dataset
        self.test_mask = test_mask  # optional bool array: items eligible as test (pretraining held-out)
        # save_hyperparameters converts collate_fn to a dict, which is not callable
        self.collate_fn = collate_fn
        
        # windows does not support multiprocessing
        if running_on_windows():
            self.num_workers = 0
            self.persistent_workers = False
            self.prefetch_factor = None
        else:
            self.num_workers = num_workers
            self.persistent_workers = True
            if prefetch_factor is not None:
                self.prefetch_factor = min(prefetch_factor, num_workers)
            else: self.prefetch_factor = None

    def setup(self, stage: str) -> None:
        dataset = self.dataset
        # seed: same split on every setup() call (Trainer.fit calls it again) and across models
        generator = _split_generator(self.hparams.seed)
        if self.test_mask is not None:
            n = self.hparams.data_limit if self.hparams.data_limit is not None else len(dataset)
            self.train_dataset, self.test_dataset = heldout_split(
                dataset, self.test_mask, n, self.hparams.test_split, self.hparams.seed)
        else:
            if self.hparams.data_limit is not None:
                n = self.hparams.data_limit
                dataset, _ = random_split(dataset, [n, len(dataset) - n], generator=generator)

            # randomly split into train and test
            self.train_dataset, self.test_dataset = torch.utils.data.random_split(
                dataset, [1-self.hparams.test_split, self.hparams.test_split], generator=generator
            )
        print(f'Train size: {len(self.train_dataset)}')
        print(f'Test size: {len(self.test_dataset)}')

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.num_workers,  # NOTE: disable for debugging
            drop_last=True,
            collate_fn=self.collate_fn,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=self.prefetch_factor
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.num_workers,  # NOTE: disable for debugging
            shuffle=False,
            drop_last=True,
            collate_fn=self.collate_fn,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=self.prefetch_factor
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.num_workers,  # NOTE: disable for debugging
            shuffle=False,
            drop_last=True,
            collate_fn=self.collate_fn,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=self.prefetch_factor
        )

class GroupedSpectrumloader(L.LightningDataModule):
    """Like Spectrumloader but each training batch comes from a single sub-dataset.

    Splits each sub-dataset's indices independently so group membership is
    preserved after the train/val split. sampling_alpha < 1 up-weights small
    surveys (see DatasetGroupedBatchSampler). Validation uses a flat mixed loader
    (padding waste there is acceptable).
    """

    def __init__(
        self,
        dataset: MixedHDF5Spectra,
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        collate_fn=None,
        prefetch_factor: int = 2,
        test_split: float = 0.1,
        data_limit: int = None,
        drop_last: bool = True,
        sampling_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["dataset"])
        self.dataset = dataset
        self.collate_fn = collate_fn

        if running_on_windows():
            self.num_workers = 0
            self.prefetch_factor = None
            self.persistent_workers = False
        else:
            self.num_workers = num_workers
            self.prefetch_factor = min(prefetch_factor, num_workers) if prefetch_factor and num_workers else None
            self.persistent_workers = num_workers > 0

    def setup(self, stage: str) -> None:
        # We shard groups manually in this method, so Lightning must not replace our BatchSampler.
        if self.trainer is not None:
            self.trainer.use_distributed_sampler = False

        train_global, val_global = [], []
        offset = 0
        # Seed with fixed value to ensure deterministic train/val split across all DDP ranks
        torch.manual_seed(42)
        for length in self.dataset.lengths:
            perm = torch.randperm(length) + offset
            if self.hparams.data_limit is not None:
                per_ds = self.hparams.data_limit // len(self.dataset.lengths)
                perm = perm[:per_ds]
            n_val = max(1, int(len(perm) * self.hparams.test_split))
            val_global.extend(perm[:n_val].tolist())
            train_global.extend(perm[n_val:].tolist())
            offset += length

        # Groups preserve sub-dataset membership for the train sampler
        self.train_groups = self.dataset.make_groups(train_global)

        # val_global is concatenated survey by survey; shuffle it once (same seed on every
        # rank and epoch) so limit_val_batches draws a fixed sample covering all surveys.
        val_global = [val_global[i] for i in torch.randperm(len(val_global)).tolist()]

        # Shard groups across DDP ranks (Lightning won't replace our BatchSampler).
        if self.trainer is not None and self.trainer.world_size > 1:
            rank = self.trainer.global_rank
            world_size = self.trainer.world_size
            self.train_groups = [g[rank::world_size] for g in self.train_groups]
            # Filter out empty groups to prevent DatasetGroupedBatchSampler from hanging
            self.train_groups = [g for g in self.train_groups if len(g) > 0]
            if len(self.train_groups) == 0:
                print(f"WARNING: rank {rank} has no training data after sharding!")
            val_global = val_global[rank::world_size]

        # Flat subset for validation (no grouping needed)
        self.val_subset = torch.utils.data.Subset(self.dataset, val_global)

        n_train = sum(len(g) for g in self.train_groups)
        print(f"Train size: {n_train}  Val size (this rank): {len(val_global)}")
        for i, g in enumerate(self.train_groups):
            print(f"  sub-dataset {i}: {len(g)} train samples")

    def train_dataloader(self):
        sampler = DatasetGroupedBatchSampler(
            self.train_groups, self.hparams.batch_size, drop_last=self.hparams.drop_last,
            alpha=self.hparams.sampling_alpha,
        )
        return torch.utils.data.DataLoader(
            self.dataset,
            batch_sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_subset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            collate_fn=self.collate_fn,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )
