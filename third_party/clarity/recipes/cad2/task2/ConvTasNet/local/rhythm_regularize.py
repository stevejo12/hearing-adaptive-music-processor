"""Module for regularizing the beat of a piece of music with varying beats.
1. fit_and_regularize(audio, sample_rate, target_bpm) (or regularize(..., rhythm_map=None)): detects onset strength via librosa, tracks beats, builds a RhythmMap, and warps audio onto the constant beat grid. Returns (warped_tensor, rhythm_map).
2. regularize_with_map(audio, sample_rate, rhythm_map) (or regularize(..., rhythm_map=mix_map)): warps a training stem or auxiliary signal using an existing RhythmMap (such as the main mix's map) so training targets/signals align with the regularized mix before separation or loss computation.
3. unregularize(warped_audio, rhythm_map, sample_rate): warps separated sources back from regularized time τ to original time t using the inverse anchor mapping (tau -> t), restoring original timing and duration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import librosa
import numpy as np
import pyrubberband as pyrb

@dataclass
class RhythmMap():
    """Stores original-to-regularized beat timing anchors and stretch ratios."""

    sample_rate:int
    target_bpm:float
    orig_duration:float
    reg_duration:float
    orig_anchors:torch.Tensor # shape (N + 1,), seconds in original signal
    reg_anchors:torch.Tensor # shape (N + 1,), seconds in regularized signal
    stretch_factors:torch.Tensor # shape (N,), reg_dt/orig_dt
    beat_times:torch.Tensor # shape (M,) decected beat times in seconds

    def to(self, device:torch.device | str) -> RhythmMap:
        dev = torch.device(device)
        return RhythmMap(
            sample_rate=self.sample_rate,
            target_bpm=self.target_bpm,
            orig_duration=self.orig_duration,
            reg_duration=self.reg_duration,
            orig_anchors=self.orig_anchors.to(dev),
            reg_anchors=self.reg_anchors.to(dev),
            stretch_factors=self.stretch_factors.to(dev),
            beat_times=self.beat_times.to(dev)
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "target_bpm": self.target_bpm,
            "orig_duration": self.orig_duration,
            "reg_duration": self.reg_duration,
            "orig_anchors": self.orig_anchors.detach().cpu(),
            "reg_anchors": self.reg_anchors.detach().cpu(),
            "stretch_factors": self.stretch_factors.detach().cpu(),
            "beat_times": self.beat_times.detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], device: torch.device | str | None = None) -> RhythmMap:
        r_map = cls(
            sample_rate=int(state["sample_rate"]),
            target_bpm=float(state["target_bpm"]),
            orig_duration=float(state["orig_duration"]),
            reg_duration=float(state["reg_duration"]),
            orig_anchors=torch.as_tensor(state["orig_anchors"], dtype=torch.float64),
            reg_anchors=torch.as_tensor(state["reg_anchors"], dtype=torch.float64),
            stretch_factors=torch.as_tensor(state["stretch_factors"], dtype=torch.float64),
            beat_times=torch.as_tensor(state["beat_times"], dtype=torch.float64),
        )
        return r_map.to(device) if device is not None else r_map

class RhythmRegularizer(torch.nn.Module):
    """
    Regularizes and Un-Regularizes PyTorch audio tensors using OSS beat tracking and piecewise-linear anchor warping.
    """
    def __init__(
            self,
            target_bpm: float = 360.0,
            min_rate: float = 0.5,
            max_rate: float = 2.0,
            crossfade_ms: float = 10.0,
            hop_length: int = 512,
        ) -> None:
        super().__init__()
        if target_bpm <= 0:
            raise ValueError("target_bpm must be positive.")
        if not (0.0 < min_rate <= 1.0 <= max_rate):
            raise ValueError("Require 0 < min_rate <= 1.0 <= max_rate.")
        self.target_bpm = float(target_bpm)
        self.min_rate = float(min_rate)
        self.max_rate = float(max_rate)
        self.crossfade_ms = float(crossfade_ms)
        self.hop_length = int(hop_length)

    def build_rhythm_map(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        target_bpm: float | None = None,
        device: torch.device | str | None = None,
    ) -> RhythmMap:
        """Detect onsets from Onset Signal Strength on `audio` (..., time) and build a RhythmMap."""
        out_device = torch.device(device) if device is not None else audio.device
        mono = audio.detach().to(torch.float32).cpu()
        if mono.ndim > 1:
            mono = mono.reshape(-1, mono.shape[-1]).mean(dim=0)
        y_np = np.ascontiguousarray(mono.numpy(), dtype=np.float32)

        orig_duration = len(y_np) / float(sample_rate)
        bpm = float(self.target_bpm if target_bpm is None else target_bpm)
        target_dt = 60.0 / bpm

        onset_env = librosa.onset.onset_strength(
            y=y_np,
            sr=sample_rate,
            hop_length=self.hop_length,
        )
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sample_rate,
            hop_length=self.hop_length,
            units="frames",
        )
        onset_times_np = librosa.frames_to_time(
            onset_frames,
            sr=sample_rate,
            hop_length=self.hop_length,
        )
        onset_times_np = np.unique(np.clip(onset_times_np, 0.0, orig_duration))

        if len(onset_times_np) >= 2:
            raw_anchors = np.concatenate(([0.0], onset_times_np, [orig_duration]))
        else:
            # Fallback if fewer than 2 onsets are detected
            raw_anchors = np.array([0.0, orig_duration], dtype=np.float64)

        # Merge near-duplicate anchors (< 5 ms) to prevent zero-length intervals
        orig_anchors_list = [float(raw_anchors[0])]
        for t in raw_anchors[1:]:
            if t - orig_anchors_list[-1] >= 0.005:
                orig_anchors_list.append(float(t))
        orig_anchors_list[-1] = float(orig_duration)
        orig_anchors_np = np.asarray(orig_anchors_list, dtype=np.float64)

        # Build regularized anchor times: interior intervals -> target_dt, edge tails -> original dt
        reg_anchors_list = [0.0]
        stretch_list = []
        first_onset = onset_times_np[0] if len(onset_times_np) > 0 else orig_duration
        last_onset = onset_times_np[-1] if len(onset_times_np) > 0 else 0.0

        for k in range(len(orig_anchors_np) - 1):
            t0, t1 = orig_anchors_np[k], orig_anchors_np[k + 1]
            orig_dt = t1 - t0
            is_regularized_interval = (
                len(onset_times_np) >= 2
                and (t0 >= first_onset - 1e-6)
                and (t1 <= last_onset + 1e-6)
            )
            desired_dt = target_dt if is_regularized_interval else orig_dt

            # pyrubberband `rate` > 1 compresses (shortens), < 1 stretches (lengthens)
            pyrb_rate = float(
                np.clip(orig_dt / max(desired_dt, 1e-6), self.min_rate, self.max_rate)
            )
            actual_reg_dt = orig_dt / pyrb_rate
            stretch_factor = actual_reg_dt / max(orig_dt, 1e-6)

            stretch_list.append(stretch_factor)
            reg_anchors_list.append(reg_anchors_list[-1] + actual_reg_dt)

        reg_anchors_np = np.asarray(reg_anchors_list, dtype=np.float64)
        stretch_np = np.asarray(stretch_list, dtype=np.float64)

        return RhythmMap(
            sample_rate=int(sample_rate),
            target_bpm=bpm,
            orig_duration=float(orig_duration),
            reg_duration=float(reg_anchors_np[-1]),
            orig_anchors=torch.tensor(orig_anchors_np, dtype=torch.float64, device=out_device),
            reg_anchors=torch.tensor(reg_anchors_np, dtype=torch.float64, device=out_device),
            stretch_factors=torch.tensor(stretch_np, dtype=torch.float64, device=out_device),
            beat_times=torch.tensor(onset_times_np, dtype=torch.float64, device=out_device),
        )

    def regularize(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        rhythm_map: RhythmMap | None = None,
        target_bpm: float | None = None,
    ) -> tuple[torch.Tensor, RhythmMap]:
        """
        Warp `audio` of shape (..., time) to regularized beat spacing.
        If `rhythm_map` is None, computes a new map from `audio`.
        If `rhythm_map` is provided (e.g., from the main mix), warps `audio`
        according to that map so training stems/signals align with the mix.
        """
        orig_dtype = audio.dtype
        orig_device = audio.device
        x = torch.as_tensor(audio, dtype=torch.float32, device=orig_device)

        if rhythm_map is None:
            r_map = self.build_rhythm_map(x, sample_rate=sample_rate, target_bpm=target_bpm, device=orig_device)
        else:
            r_map = rhythm_map.to(orig_device)

        warped = self._warp_along_anchors(
            x,
            sample_rate=sample_rate,
            src_anchors=r_map.orig_anchors,
            dst_anchors=r_map.reg_anchors,
        )
        return warped.to(dtype=orig_dtype, device=orig_device), r_map

    def unregularize(
        self,
        audio: torch.Tensor,
        rhythm_map: RhythmMap,
        sample_rate: int | None = None,
    ) -> torch.Tensor:
        """
        Map regularized `audio` of shape (..., time) back to the original
        piece's rhythm and timing using `rhythm_map`.
        """
        sr = rhythm_map.sample_rate if sample_rate is None else int(sample_rate)
        orig_dtype = audio.dtype
        orig_device = audio.device
        x = torch.as_tensor(audio, dtype=torch.float32, device=orig_device)
        r_map = rhythm_map.to(orig_device)

        # Scale regularized anchor times if `audio` length differs slightly from `r_map.reg_duration`
        actual_reg_dur = x.shape[-1] / float(sr)
        if r_map.reg_duration > 0 and abs(actual_reg_dur - r_map.reg_duration) > 1e-4:
            scale = actual_reg_dur / r_map.reg_duration
            src_anchors = r_map.reg_anchors * scale
        else:
            src_anchors = r_map.reg_anchors

        restored = self._warp_along_anchors(
            x,
            sample_rate=sr,
            src_anchors=src_anchors,
            dst_anchors=r_map.orig_anchors,
        )
        return restored.to(dtype=orig_dtype, device=orig_device)

    def _warp_along_anchors(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        src_anchors: torch.Tensor,
        dst_anchors: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stretch/compress `audio` (..., time) interval-by-interval from `src_anchors`
        to `dst_anchors` using `pyrubberband` and linear crossfades.
        """
        leading_shape = audio.shape[:-1]
        num_samples = audio.shape[-1]
        flat = audio.reshape(-1, num_samples)  # (B_flat, T)

        src_np = src_anchors.detach().cpu().numpy()
        dst_np = dst_anchors.detach().cpu().numpy()
        fade_samples = int(round((self.crossfade_ms / 1000.0) * sample_rate))

        out_batches: list[torch.Tensor] = []
        for row in flat:
            row_np = row.detach().cpu().numpy()
            segments: list[np.ndarray] = []

            for k in range(len(src_np) - 1):
                s0, s1 = src_np[k], src_np[k + 1]
                d0, d1 = dst_np[k], dst_np[k + 1]
                src_dt = s1 - s0
                dst_dt = d1 - d0
                if src_dt <= 1e-4 or dst_dt <= 1e-4:
                    continue

                idx0 = int(np.clip(round(s0 * sample_rate), 0, num_samples))
                idx1 = int(np.clip(round(s1 * sample_rate), idx0, num_samples))
                if idx1 - idx0 < 2:
                    continue

                seg = row_np[idx0:idx1]
                target_len = max(1, int(round(dst_dt * sample_rate)))
                actual_src_len = len(seg)
                pyrb_rate = float(np.clip(actual_src_len / float(target_len), self.min_rate, self.max_rate))

                stretched = pyrb.time_stretch(seg, sample_rate, rate=pyrb_rate)
                # Adjust minor rounding drift so segment matches `target_len` cleanly
                if len(stretched) > target_len:
                    stretched = stretched[:target_len]
                elif len(stretched) < target_len:
                    stretched = np.pad(stretched, (0, target_len - len(stretched)))

                segments.append(stretched)

            if not segments:
                out_batches.append(row.clone())
                continue

            merged = segments[0].astype(np.float32, copy=True)
            for seg in segments[1:]:
                ov = min(fade_samples, len(merged), len(seg))
                if ov > 1:
                    fade_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)
                    fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                    merged[-ov:] = merged[-ov:] * fade_out + seg[:ov] * fade_in
                    merged = np.concatenate((merged, seg[ov:]))
                else:
                    merged = np.concatenate((merged, seg))

            out_batches.append(torch.from_numpy(merged).to(device=audio.device, dtype=torch.float32))

        max_len = max(t.shape[-1] for t in out_batches)
        padded = torch.stack(
            [
                torch.nn.functional.pad(t, (0, max_len - t.shape[-1])) if t.shape[-1] < max_len else t
                for t in out_batches
            ],
            dim=0,
        )
        return padded.reshape(*leading_shape, max_len)