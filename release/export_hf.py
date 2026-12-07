"""Export a pretraining checkpoint to the files of a Hugging Face model repository.

Writes `config.json`, `model.safetensors`, `model.ckpt` (weights and hyperparameters only,
for `downstream.embed`) and `README.md` (from `release/model_card.md`).

Requires `pip install safetensors`. Usage, from the repository root:
    python -m release.export_hf --checkpoint omnispectra.ckpt \
        --repo-id <user>/OmniSpectra --output outputs/hf_release
"""

import argparse
import inspect
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from models.omnispectra import OmniSpectra

# Hyperparameters that the training checkpoint stores and OmniSpectra does not take.
# These select behavior that the code now fixes, so the stored value must match it.
FIXED = {
    "patcher_pool_mode": "gated",
    "pooling_mode": "mean",
    "decoder_block_type": "transformer",
    "decoder_head_type": "mlp",
    "decoder_hard_cutoff": False,
    "use_chi2_loss": True,
    "pad_as_data": False,
    "patcher_pool_position_aware": False,
    "patcher_pool_position_freeze": False,
}
# Optimizer settings and options of tokenizers that this checkpoint does not use.
UNUSED = {"lr", "weight_decay", "intra_patch_fourier_features", "flatten_patch_size"}


def model_config(hparams: dict) -> dict:
    accepted = set(inspect.signature(OmniSpectra.__init__).parameters)
    config = {}
    for key, value in hparams.items():
        if key in accepted:
            config[key] = value
        elif key in FIXED:
            if value != FIXED[key]:
                raise ValueError(f"checkpoint has {key}={value!r}, the code implements {FIXED[key]!r}")
        elif key not in UNUSED:
            raise ValueError(f"unknown hyperparameter in checkpoint: {key}={value!r}")
    return config


def export(checkpoint: str, repo_id: str, output: str) -> None:
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")

    # A training checkpoint holds pickled objects: only load files you trust.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = model_config(ckpt["hyper_parameters"])
    model = OmniSpectra(**config)
    model.load_state_dict(ckpt["state_dict"])
    state = model.state_dict()

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(state, out / "model.safetensors", metadata={"format": "pt"})
    torch.save({
        "state_dict": state,
        "hyper_parameters": config,
        "global_step": ckpt["global_step"],
        "pytorch-lightning_version": ckpt["pytorch-lightning_version"],
    }, out / "model.ckpt")
    card = (Path(__file__).parent / "model_card.md").read_text()
    (out / "README.md").write_text(card.replace("{repo_id}", repo_id))

    # Both released weight files must load back to the exported tensors.
    for loaded in (load_file(out / "model.safetensors"),
                   OmniSpectra.load_from_checkpoint(out / "model.ckpt", map_location="cpu").state_dict()):
        if loaded.keys() != state.keys() or not all(torch.equal(loaded[k], state[k]) for k in state):
            raise RuntimeError("reloaded weights differ from the checkpoint")

    n_params = sum(p.numel() for p in model.parameters())
    n_encoder = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("decoder"))
    print(f"wrote {out} at step {ckpt['global_step']}: {n_params:,} parameters, {n_encoder:,} outside the decoder")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-id", required=True, help="Hugging Face model repository, <user>/<name>")
    p.add_argument("--output", required=True, help="New or empty directory")
    args = p.parse_args()
    export(args.checkpoint, args.repo_id, args.output)


if __name__ == "__main__":
    main()
