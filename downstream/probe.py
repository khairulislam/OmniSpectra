"""Train a cross-attention probe on cached, frozen OmniSpectra tokens.

A learnable query attends over the encoder tokens, then an MLP regresses the
targets. Targets are standardized with training-set statistics. A fraction of the
training file is held out for model selection; the test file is used once, at the
end. Redshift targets (`--relative`) report residuals as (pred - true) / (1 + true).

Usage:
    python -m downstream.probe --train train_emb.hdf5 --test test_emb.hdf5 \
        --targets Z_HP --relative --output results/redshift.json
"""

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from downstream.metrics import regression_metrics
from models.modules import Mlp


class CachedTokens(Dataset):
    """Rows of a file written by `downstream.embed`; targets are standardized."""

    def __init__(self, path, targets, log_targets=(), mean=None, std=None):
        self.path, self._file = path, None
        with h5py.File(path, "r") as f:
            raw = np.stack([f[t][:].reshape(len(f[t]), -1)[:, 0] for t in targets], axis=1).astype(np.float32)
            self.n_tokens = f["n_tokens"][:]
        self.log_cols = [i for i, t in enumerate(targets) if t in log_targets]
        with np.errstate(invalid="ignore", divide="ignore"):
            transformed = raw.copy()
            transformed[:, self.log_cols] = np.log10(transformed[:, self.log_cols])
        self.valid = np.where(np.isfinite(transformed).all(1) & (self.n_tokens > 0))[0]
        self.raw, transformed = raw[self.valid], transformed[self.valid]
        self.mean = transformed.mean(0) if mean is None else mean
        self.std = np.maximum(transformed.std(0), 1e-8) if std is None else std
        self.transformed = transformed
        self.targets = torch.from_numpy((transformed - self.mean) / self.std)

    def __len__(self):
        return len(self.valid)

    def _rows(self, idx):
        if self._file is None:
            self._file = h5py.File(self.path, "r", rdcc_nbytes=256 * 1024 * 1024)
        rows = self.valid[idx]
        order = np.argsort(rows)
        emb = self._file["embeddings"][rows[order].tolist()]
        return torch.from_numpy(emb[np.argsort(order)].astype(np.float32))

    def __getitem__(self, i):
        return self._rows([i])[0], int(self.n_tokens[self.valid[i]]), self.targets[i]

    def __getitems__(self, idx):
        emb = self._rows(list(idx))
        return [(emb[k], int(self.n_tokens[self.valid[i]]), self.targets[i]) for k, i in enumerate(idx)]


def collate(batch):
    emb, n, y = zip(*batch)
    return torch.stack(emb), torch.tensor(n), torch.stack(y)


class CrossAttentionPool(nn.Module):
    """One learnable query attends over the tokens; padded tokens are ignored."""

    def __init__(self, embed_dim, n_head, dropout):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.attn = nn.MultiheadAttention(embed_dim, n_head, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, key_padding_mask):
        q = self.query.expand(tokens.size(0), -1, -1)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False)
        return self.norm(self.dropout(out))


class Probe(L.LightningModule):
    def __init__(self, embed_dim, n_targets, learning_rate=1e-4, n_head=8, dropout=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.attn = CrossAttentionPool(embed_dim, n_head, dropout)
        self.head = Mlp(embed_dim, embed_dim * 2, n_targets, act_layer=nn.GELU, drop=dropout)

    def forward(self, tokens, n_tokens):
        pad = torch.arange(tokens.size(1), device=tokens.device)[None] >= n_tokens[:, None]
        pooled = self.attn(tokens, pad)
        return self.head(pooled.squeeze(1))

    def _step(self, batch, split):
        tokens, n, y = batch
        loss = nn.functional.mse_loss(self(tokens, n), y)
        self.log(f"{split}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        return self._step(batch, "val")

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-6)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val_loss"}}


@torch.no_grad()
def predict(model, loader, device):
    model.eval().to(device)
    return torch.cat([model(t.to(device), n.to(device)).cpu() for t, n, _ in loader]).numpy()


def run(train_path, test_path, targets, relative=False, log_targets=(), epochs=10, batch_size=64, lr=1e-4,
        val_fraction=0.1, seed=42, num_workers=3, device=None):
    L.seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train = CachedTokens(train_path, targets, log_targets)
    test = CachedTokens(test_path, targets, log_targets, train.mean, train.std)
    perm = np.random.default_rng(seed).permutation(len(train))
    n_val = max(1, int(val_fraction * len(train)))
    val_set, fit_set = Subset(train, perm[:n_val].tolist()), Subset(train, perm[n_val:].tolist())

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                          collate_fn=collate, persistent_workers=num_workers > 0)

    dim = train._rows([0]).shape[-1]
    model = Probe(dim, len(targets), learning_rate=lr)
    with tempfile.TemporaryDirectory() as ckpt_dir:
        ckpt = L.pytorch.callbacks.ModelCheckpoint(dirpath=ckpt_dir, monitor="val_loss", mode="min", save_top_k=1)
        trainer = L.Trainer(max_epochs=epochs, accelerator="auto", devices=1, logger=False,
                            callbacks=[ckpt], enable_progress_bar=False)
        trainer.fit(model, loader(fit_set, True), loader(val_set, False))
        model = Probe.load_from_checkpoint(ckpt.best_model_path)

    pred_t = predict(model, loader(test, False), device) * train.std + train.mean
    pred = pred_t.copy()
    pred[:, test.log_cols] = 10.0 ** pred[:, test.log_cols]
    results = {}
    for i, t in enumerate(targets):
        results[t] = regression_metrics(test.raw[:, i], pred[:, i], relative=relative)
        if i in test.log_cols:
            # R^2 in the space the head was trained in; the other metrics stay in physical units.
            results[t]["r2"] = regression_metrics(test.transformed[:, i], pred_t[:, i])["r2"]
    return results, pred, test.raw


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--targets", required=True, nargs="+")
    p.add_argument("--log-targets", nargs="*", default=[], help="targets regressed in log10 space (e.g. TEFF)")
    p.add_argument("--relative", action="store_true", help="redshift: use (pred - true) / (1 + true)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=3)
    p.add_argument("--output", help="write metrics as JSON")
    a = p.parse_args()

    results, _, _ = run(a.train, a.test, a.targets, a.relative, a.log_targets, a.epochs, a.batch_size, a.lr,
                        seed=a.seed, num_workers=a.num_workers)
    print(json.dumps(results, indent=2))
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
