"""train.py adapted for training on a team member's own machine (Apple GPU, NVIDIA GPU or CPU).

Normally started through run_local.py. Optional environment switches:
  LOW_MEMORY=1/0   gradient checkpointing (default: on for Apple GPU, off otherwise)
  MPS_CAP_GB=4.7   Apple GPU memory cap
  SMOKE=1          only a few batches, to test the setup
  EXPORT_ONLY=1    no training, just write best_model.pth from the best checkpoint
"""
import argparse
import builtins
import json
import os
from pathlib import Path
from pprint import pprint as print

import pytorch_lightning as pl
import torch
import yaml
from asteroid.engine.system import System
from asteroid.utils import parse_args_as_dict, prepare_parser_from_dict
from local import (
    Compose,
    ConvTasNetStereo,
    RebalanceMusicDataset,
    augment_channelswap,
    augment_gain,
    RhythmMap,
    RhythmRegularizer
)
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import shutil

# Keys which are not in the conf.yml file can be added here.
# In the hierarchical dictionary created when parsing, the key `key` can be
# found at dic['main_args'][key]
# By default train.py will use all available GPUs. The `id` option in run.sh
# will limit the number of available GPUs for train.py .
parser = argparse.ArgumentParser()
parser.add_argument(
    "--exp_dir", default="exp/tmp", help="Full path to save best validation model"
)
parser.add_argument(
    "--drive_ckpt_dir",
    default=None,
    help="Optional Drive directory to save per-epoch checkpoints and final model",
)
parser.add_argument(
    "--ckpt_path",
    default=None,
    help="Path to a .ckpt file to resume training from",
)

def pad_collate(batch):
    max_len = max(item[0].shape[-1] for item in batch)
    mixes, sources = [], []
    for mix, src in batch:
        pad_amt = max_len - mix.shape[-1]
        if pad_amt > 0:
            mix = torch.nn.functional.pad(mix, (0, pad_amt))
            src = torch.nn.functional.pad(src, (0, pad_amt))
        mixes.append(mix)
        sources.append(src)
    return torch.stack(mixes, dim=0), torch.stack(sources, dim=0)

from torch.utils.checkpoint import checkpoint as _ckpt
from local.tasnet import TemporalBlock

_orig_block_forward = TemporalBlock.forward


def _ckpt_block_forward(self, x):
    # Gradient checkpointing: recompute block activations in backward to save memory.
    # Same maths and same weights, only slower (~30%).
    if self.training and torch.is_grad_enabled():
        return _ckpt(_orig_block_forward, self, x, use_reentrant=False)
    return _orig_block_forward(self, x)


DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
if os.environ.get("LOW_MEMORY", "1" if DEVICE == "mps" else "0") == "1":
    TemporalBlock.forward = _ckpt_block_forward

# rubberband (seen with Homebrew 4.0) sometimes crashes (SIGTRAP) on a segment: retry once, then fall back to librosa.
import subprocess as _sp
import numpy as _np
import librosa as _librosa
import pyrubberband as _pyrb

_orig_time_stretch = _pyrb.time_stretch


def _safe_time_stretch(y, sr, rate, rbargs=None):
    for _ in range(2):
        try:
            return _orig_time_stretch(y, sr, rate, rbargs)
        except _sp.CalledProcessError:
            pass
    return _librosa.effects.time_stretch(_np.asarray(y, dtype=_np.float32), rate=rate)


_pyrb.time_stretch = _safe_time_stretch


import gc
from pytorch_lightning.callbacks import Callback as _Callback


class FreeMemory(_Callback):
    """Release cached memory every few batches so memory does not creep up."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % 8 == 0:
            gc.collect()
            torch.mps.empty_cache()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        gc.collect()
        torch.mps.empty_cache()


class FP32ValSystem(System):
    """Validation in full precision: 16-mixed gives NaN on full-length tracks."""

    def validation_step(self, batch, batch_nb, *args, **kwargs):
        with torch.autocast(device_type=DEVICE, enabled=False):
            return super().validation_step(batch, batch_nb, *args, **kwargs)


def find_best_checkpoint(drive_ckpt_dir):
    """Lowest val_loss among the saved best checkpoints (works across machines and resumed sessions)."""
    scored = []
    for path in Path(drive_ckpt_dir, "best").glob("*.ckpt"):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for key, state in ckpt.get("callbacks", {}).items():
            score = state.get("best_model_score") if isinstance(state, dict) else None
            if "ModelCheckpoint" in key and "val_loss" in key and score is not None:
                scored.append((float(score), str(path)))
    if not scored:
        return None
    score, path = min(scored)
    builtins.print(f"Best checkpoint: {path} (val_loss {score:.5f})")
    return path


def main(conf):
    if DEVICE == "mps":
        cap = float(os.environ.get("MPS_CAP_GB", "4.7")) * 2**30
        torch.mps.set_per_process_memory_fraction(min(0.9, cap / torch.mps.recommended_max_memory()))
    source_augmentations = Compose([augment_gain, augment_channelswap])

    regularizer = RhythmRegularizer(
            target_bpm=conf.get("rhythm", {}).get("target_bpm", 120.0),
            min_rate=conf.get("rhythm", {}).get("min_rate", 0.5),
            max_rate=conf.get("rhythm", {}).get("max_rate", 2.0),
        )

    dataset_kwargs = {
        "root_path": Path(conf["data"]["root_path"]),
        "sample_rate": conf["data"]["sample_rate"],
        "target": conf["data"]["target"],
        "regularizer": regularizer,
        "cache_dir":Path(os.environ.get("RHYREG_CACHE", "/content/cadenza_data/cad2/task2/rhyreg_cache")),
    }
    
    train_set = RebalanceMusicDataset(
        split="train",
        music_tracks_file=f"{conf['data']['music_tracks_file']}/music.train.json",
        samples_per_track=conf["data"]["samples_per_track"],
        segment_length=conf["data"]["segment_length"],
        random_segments=True,
        random_track_mix=True,
        source_augmentations=source_augmentations,
        **dataset_kwargs,
    )

    val_set = RebalanceMusicDataset(
        music_tracks_file=f"{conf['data']['music_tracks_file']}/music.valid.json",
        split="valid",
        segment_length=None,
        **dataset_kwargs,
    )

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        batch_size=conf["training"]["batch_size"],
        num_workers=conf["training"]["num_workers"],
        drop_last=True,
        pin_memory=True,
        collate_fn=pad_collate
    )

    val_loader = DataLoader(
        val_set,
        shuffle=False,
        batch_size=1,
        num_workers=conf["training"]["num_workers"],
        pin_memory=True,
        drop_last=False,
    )

    model = ConvTasNetStereo(
        **conf["convtasnet"], samplerate=conf["data"]["sample_rate"]
    )

    optimizer = torch.optim.Adam(model.parameters(), conf["optim"]["lr"])

    # Define scheduler
    scheduler = None
    if conf["training"]["half_lr"]:
        scheduler = ReduceLROnPlateau(optimizer=optimizer, factor=0.5, patience=5)
    # Just after instantiating, save the args. Easy loading in the future.
    exp_dir = conf["main_args"]["exp_dir"]
    os.makedirs(exp_dir, exist_ok=True)
    conf_path = os.path.join(exp_dir, "conf.yml")
    with open(conf_path, "w") as outfile:
        yaml.safe_dump(conf, outfile)

    # Define Loss function.
    loss_func = torch.nn.L1Loss()
    # loss_func = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx")
    system_class = FP32ValSystem if DEVICE == "cuda" else System
    system = system_class(
        model=model,
        loss_func=loss_func,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        scheduler=scheduler,
        config=conf,
    )

    # Define callbacks
    callbacks = []
    # The best checkpoint goes on Drive when one is given, so a resumed session
    # (new VM, empty local disk) can still load it at the end of training.
    drive_ckpt_dir = conf["main_args"].get("drive_ckpt_dir")
    if drive_ckpt_dir:
        checkpoint_dir = os.path.join(drive_ckpt_dir, "best")
    else:
        checkpoint_dir = os.path.join(exp_dir, "checkpoints/")
    checkpoint = ModelCheckpoint(
        checkpoint_dir, monitor="val_loss", mode="min", save_top_k=1, verbose=True
    )
    callbacks.append(checkpoint)
    if conf["training"]["early_stop"]:
        callbacks.append(
            EarlyStopping(monitor="val_loss", mode="min", patience=20, verbose=True)
        )

    epoch_ckpt_dir = (
        conf["main_args"]["drive_ckpt_dir"]
        if conf["main_args"].get("drive_ckpt_dir")
        else os.path.join(checkpoint_dir, "epochs")
    )
    os.makedirs(epoch_ckpt_dir, exist_ok=True)
    every_epoch_ckpt = ModelCheckpoint(
        dirpath=epoch_ckpt_dir,
        filename="epoch-{epoch:03d}",
        every_n_epochs=1,
        save_top_k=-1,
        save_last=True,
        verbose=False,
    )
    callbacks.append(every_epoch_ckpt)
    if DEVICE == "mps":
        callbacks.append(FreeMemory())

    trainer = pl.Trainer(
        max_epochs=conf["training"]["epochs"],
        callbacks=callbacks,
        default_root_dir=exp_dir,
        accelerator={"cuda": "gpu", "mps": "mps", "cpu": "cpu"}[DEVICE],
        strategy="auto",
        devices="auto",
        gradient_clip_val=5.0,
        accumulate_grad_batches=conf["training"]["aggregate"],
        precision="16-mixed" if DEVICE == "cuda" else "32-true",
        **({"limit_train_batches": 4, "limit_val_batches": 2} if os.environ.get("SMOKE") == "1" else {}),
    )
    export_only = os.environ.get("EXPORT_ONLY") == "1"
    if not export_only:
        trainer.fit(system, ckpt_path=conf["main_args"].get("ckpt_path"))

        best_k = {k: v.item() for k, v in checkpoint.best_k_models.items()}
        with open(os.path.join(exp_dir, "best_k_models.json"), "w") as f:
            json.dump(best_k, f, indent=0)

    best_path = find_best_checkpoint(drive_ckpt_dir) if drive_ckpt_dir else checkpoint.best_model_path
    if export_only and not best_path:
        raise SystemExit("No best checkpoint found, nothing to export.")
    if best_path:
        state_dict = torch.load(best_path, map_location="cpu", weights_only=False)
        system.load_state_dict(state_dict=state_dict["state_dict"])
    system.cpu()

    to_save = system.model.serialize()
    to_save.update(train_set.get_infos())
    # torch.save(to_save, os.path.join(exp_dir, "best_model.pth"))
    best_model_file = os.path.join(exp_dir, "best_model.pth")
    torch.save(to_save, best_model_file)
    if conf["main_args"].get("drive_ckpt_dir"):
        drive_exp_dir = os.path.dirname(conf["main_args"]["drive_ckpt_dir"].rstrip("/"))
        os.makedirs(drive_exp_dir, exist_ok=True)
        shutil.copy2(best_model_file, os.path.join(drive_exp_dir, "best_model.pth"))
        shutil.copy2(conf_path, os.path.join(drive_exp_dir, "conf.yml"))


if __name__ == "__main__":
    # We start with opening the config file conf.yml as a dictionary from
    # which we can create parsers. Each top level key in the dictionary defined
    # by the YAML file creates a group in the parser.
    with open("local/conf.yml") as f:
        def_conf = yaml.safe_load(f)
    parser = prepare_parser_from_dict(def_conf, parser=parser)
    # Arguments are then parsed into a hierarchical dictionary (instead of
    # flat, as returned by argparse) to facilitate calls to the different
    # asteroid methods (see in main).
    # plain_args is the direct output of parser.parse_args() and contains all
    # the attributes in an non-hierarchical structure. It can be useful to also
    # have it so we included it here but it is not used.
    arg_dic, plain_args = parse_args_as_dict(parser, return_plain_args=True)
    print(arg_dic)
    main(arg_dic)
