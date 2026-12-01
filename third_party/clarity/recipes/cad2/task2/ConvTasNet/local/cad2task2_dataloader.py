
from __future__ import annotations

import json
from pathlib import Path
import hashlib
import os

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils import data
from .rhythm_regularize import RhythmRegularizer, RhythmMap

def _match_time_length(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
    curr_len = tensor.shape[-1]
    if curr_len > target_len:
        return tensor[..., :target_len]
    if curr_len < target_len:
        return torch.nn.functional.pad(tensor, (0, target_len - curr_len))
    return tensor

class Compose:
    """Composes several augmentation transforms.
    Args:
        augmentations: list of augmentations to compose.
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, audio):
        for transform in self.transforms:
            audio = transform(audio)
        return audio


def augment_gain(audio, low=0.25, high=1.25):
    """Applies a random gain to each source between `low` and `high`"""
    if torch.FloatTensor(1).uniform_() < 0.5:
        gain_1 = low + torch.rand(1) * (high - low)
        gain_2 = low + torch.rand(1) * (high - low)
        return torch.stack([audio[0] * gain_1, audio[1] * gain_2])

    return audio


def augment_channelswap(audio):
    """Randomly swap channels of stereo sources"""
    if audio.shape[0] == 2 and torch.FloatTensor(1).uniform_() < 0.5:
        return torch.flip(audio, [0])

    return audio


def get_audio_durations(track_path: Path | str) -> float:
    if isinstance(track_path, str):
        track_path = Path(track_path)
    return librosa.get_duration(path=track_path.as_posix())


class RebalanceMusicDataset(data.Dataset):
    """
    Dataset to process EnsembleSet and CadenzaWoodwind datasets for CAD2 Task2 baseline
    The dataset is composed of a target source and a random number of
    accompaniment sources.

    Args:
        root_path (str): Path to the root directory of the dataset
        music_tracks_file (str): Path to the json file containing the music tracks
        target (str): Target source to be extracted
        samples_per_track (int): Number of samples to extract from each track
        segment_length (float): Length of the segment to extract
        random_segments (bool): If True, extract random segments from the tracks
        random_track_mix (bool): If True, mix random accompaniment tracks
        split (str): Split of the dataset to use
        sample_rate (int): Sample rate of the audio files

    """

    dataset_name = "EnsembleSet & CadenzaWoodwind"

    def __init__(
        self,
        root_path: Path | str,
        music_tracks_file: Path | str,
        target: str,
        cache_dir: Path,
        samples_per_track: int = 1,
        segment_length: float | None = 5.0,
        random_segments=False,
        random_track_mix=False,
        split: str = "train",
        source_augmentations=lambda audio: audio,
        sample_rate: int = 44100,
        regularizer: RhythmRegularizer | None = None,
    ):
        self.instruments = [
            "Bassoon",
            "Cello",
            "Clarinet",
            "Flute",
            "Oboe",
            "Sax",
            "Viola",
            "Violin",
        ]
        self.repeated_instruments: list[str] = []  # ["Violin", "Viola", "Flute", "Sax"]

        if isinstance(root_path, str):
            root_path = Path(root_path)

        self.root_path: Path = root_path
        if split == "train":
            self.root_path = root_path / "train"

        self.music_tracks_file = Path(music_tracks_file)

        self.target = target

        self.regularizer = regularizer
        self.regularizer = regularizer
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else self.root_path.parent / "rhyreg_cache"
        )
        if self.regularizer is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.samples_per_track = samples_per_track
        self.segment_length = segment_length
        self.random_segments = random_segments
        self.random_track_mix = random_track_mix
        self.split = split
        self.sample_rate = sample_rate
        self.source_augmentations = source_augmentations

        with open(self.music_tracks_file) as f:
            self.tracks = json.load(f)
        self.tracks_list = list(self.tracks.keys())

        self.target_tracks = []
        for k, v in self.tracks.items():
            for type_source, source in v.items():
                if type_source == "mixture":
                    continue

                if self.target in source["instrument"]:
                    self.target_tracks.append(k)

        if self.split == "train":
            self.min_src = 1
            self.max_src = 3

            self.accompaniment_tracks: dict = {
                i: [] for i in self.instruments if i != self.target
            }
            inst_lookup = {k.lower(): k for k in self.accompaniment_tracks}
            for k, v in self.tracks.items():
                for type_source, source in v.items():
                    if type_source == "mixture":
                        continue

                    if self.target not in source["instrument"]:
                        raw_inst = source["instrument"].split("_")[0]
                        canonical_inst = inst_lookup.get(raw_inst.lower())
                        if canonical_inst is not None:
                            self.accompaniment_tracks[canonical_inst].append(k)
                        else:
                            # Fallback if an instrument outside self.instruments appears
                            canonical_inst = raw_inst.capitalize()
                            inst_lookup[raw_inst.lower()] = canonical_inst
                            self.accompaniment_tracks.setdefault(canonical_inst, []).append(k)

    def __len__(self):
        return len(self.target_tracks) * self.samples_per_track

    def _stem_cache_path(self, track_rel_path: str) -> Path:
        reg = self.regularizer
        key_str = "|".join([
            track_rel_path,
            str(self.sample_rate),
            str(getattr(reg, "target_bpm", None)),
            str(getattr(reg, "min_rate", None)),
            str(getattr(reg, "max_rate", None)),
            str(getattr(reg, "crossfade_ms", None)),
            str(getattr(reg, "hop_length", None)),
        ])
        digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
        stem_name = Path(track_rel_path).stem
        return self.cache_dir / f"{stem_name}_{digest}.pt"

    def _load_regularized_stem(self, track_info: dict) -> torch.Tensor:
        """Load a stem from disk, regularize full length if enabled, and cache to disk."""
        rel_track = track_info["track"]
        cache_path = self._stem_cache_path(rel_track)

        if self.regularizer is not None and cache_path.exists():
            return torch.load(cache_path, map_location="cpu")

        raw_audio, _ = sf.read(
            self.root_path / rel_track,
            always_2d=True,
        )
        stem_tensor = torch.tensor(raw_audio.T, dtype=torch.float32)

        if self.regularizer is not None:
            stem_tensor, _ = self.regularizer.regularize(
                stem_tensor, sample_rate=self.sample_rate
            )
            stem_tensor = stem_tensor.detach().cpu().to(torch.float32)
            tmp_path = cache_path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save(stem_tensor, tmp_path)
            os.replace(tmp_path, cache_path)

        return stem_tensor

    def __getitem__(self, idx):
        track_idx = idx // self.samples_per_track
        target_name = self.target_tracks[track_idx]

        if self.split == "test":
            self.track_name = target_name

        accompaniment_tracks = []
        target_track = None
        for type_source, source in self.tracks[target_name].items():
            if type_source == "mixture":
                continue
            if self.target in source["instrument"]:
                target_track = source
            else:
                accompaniment_tracks.append(source)

        # 1. Load (or cache-load) full regularized target stem & apply augmentations
        target_full = self._load_regularized_stem(target_track)
        target_full = self.source_augmentations(target_full)

        # 2. Select accompaniment tracks
        if self.random_track_mix:
            num_accomp = np.random.randint(self.min_src, self.max_src + 1)
            accompaniment_instruments = np.random.choice(
                [
                    x
                    for x in self.instruments + self.repeated_instruments
                    if self.target not in x
                ],
                num_accomp,
                replace=False,
            )
            accompaniment_tracks = []
            for accomp_instrument in accompaniment_instruments:
                a_t = np.random.choice(self.accompaniment_tracks[accomp_instrument])
                for item in self.tracks[a_t].values():
                    if accomp_instrument in item["instrument"]:
                        accompaniment_tracks.append(item)

        # 3. Load (or cache-load) full regularized accompaniment stems & sum
        accomp_full = torch.zeros_like(target_full)
        for accomp_track in accompaniment_tracks:
            try:
                accomp_tensor = self._load_regularized_stem(accomp_track)
                accomp_tensor = self.source_augmentations(accomp_tensor)
                accomp_tensor = _match_time_length(accomp_tensor, target_full.shape[-1])
                accomp_full = accomp_full + accomp_tensor
            except Exception as err:
                print(accomp_track, flush=True)
                print(err, flush=True)

        mix_full = target_full + accomp_full

        # 4. Slice segment after regularization
        if self.segment_length is None:
            audio_mix = mix_full
            reg_target = target_full
            reg_accomp = accomp_full
        else:
            full_len = mix_full.shape[-1]
            reg_duration = full_len / float(self.sample_rate)
            win_len = int(round(self.segment_length * self.sample_rate))
            max_start_sec = max(0.0, reg_duration - self.segment_length)

            if self.random_segments and max_start_sec > 0.0:
                start_sec = float(np.floor(np.random.uniform(0.0, max_start_sec)))
            else:
                start_sec = float(np.clip(target_track.get("start", 0.0), 0.0, max_start_sec))

            start_sample = int(round(start_sec * self.sample_rate))
            stop_sample = start_sample + win_len

            audio_mix = _match_time_length(mix_full[..., start_sample:stop_sample], win_len)
            reg_target = _match_time_length(target_full[..., start_sample:stop_sample], win_len)
            reg_accomp = _match_time_length(accomp_full[..., start_sample:stop_sample], win_len)

        audio_sources = torch.stack([reg_target, reg_accomp], dim=0)
        return audio_mix, audio_sources

    # def __getitem__(self, idx):
    #     # assemble the mixture of target and interferers
    #     audio_sources = {}
    #     track_idx = idx // self.samples_per_track

    #     # Load the target source
    #     target_name = self.target_tracks[track_idx]

    #     if self.split == "test":
    #         self.track_name = target_name

    #     accompaniment_tracks = []
    #     target_track = None
    #     for type_source, source in self.tracks[target_name].items():
    #         if type_source == "mixture":
    #             continue

    #         if self.target in source["instrument"]:
    #             target_track = source
    #         else:
    #             accompaniment_tracks.append(source)

    #     segment_length = self.segment_length
    #     if self.segment_length is None:
    #         segment_length = target_track["duration"]

    #     target_duration = target_track["duration"]
    #     start = target_track["start"]

    #     if self.random_segments:
    #         start = np.floor(
    #             np.random.uniform(0, int(target_duration) - segment_length)
    #         )

    #     segment_length = self.segment_length
    #     if self.segment_length is None:
    #         segment_length = target_track["duration"]

    #     start_sample = int(start * self.sample_rate)
    #     stop_sample = int((start + segment_length) * self.sample_rate)

    #     target_signal, _ = sf.read(
    #         self.root_path / target_track["track"],
    #         always_2d=True,
    #         start=start_sample,
    #         stop=stop_sample,
    #     )

    #     # convert to torch tensor
    #     target_signal = torch.tensor(target_signal.T, dtype=torch.float)
    #     # target_signal = F.pad(target_signal, (target_len - target_signal.size(1), 0))
    #     target_signal = self.source_augmentations(target_signal)
    #     target_len = int(segment_length * self.sample_rate)
    #     audio_sources["target"] = torch.zeros(2, target_len)
    #     audio_sources["target"] = target_signal
    #     audio_sources["accompaniment"] = torch.zeros_like(target_signal)

    #     # ***************************************
    #     # Load accompaniments
    #     # If random mixture, change `accompaniment_tracks` variable with
    #     # random instruments and tracks

    #     if self.random_track_mix:
    #         num_accomp = np.random.randint(self.min_src, self.max_src + 1)
    #         accompaniment_instruments = np.random.choice(
    #             [
    #                 x
    #                 for x in self.instruments + self.repeated_instruments
    #                 if self.target not in x
    #             ],
    #             num_accomp,
    #             replace=False,
    #         )
    #         accompaniment_tracks = []
    #         for accomp_instrument in accompaniment_instruments:
    #             a_t = np.random.choice(self.accompaniment_tracks[accomp_instrument])
    #             for item in self.tracks[a_t].values():
    #                 if accomp_instrument in item["instrument"]:
    #                     accompaniment_tracks.append(item)

    #     # Load accompaniment files
    #     for accomp_track in accompaniment_tracks:
    #         accomp_duration = accomp_track["duration"]

    #         # new random segment
    #         start = accomp_track["start"]
    #         if self.random_segments:
    #             start = np.floor(np.random.uniform(0, accomp_duration - segment_length))

    #         start_sample = int(start * self.sample_rate)
    #         stop_sample = int((start + segment_length) * self.sample_rate)

    #         try:
    #             accomp_signal, _ = sf.read(
    #                 self.root_path / accomp_track["track"],
    #                 always_2d=True,
    #                 start=start_sample,
    #                 stop=stop_sample,
    #             )

    #             accomp_signal = torch.tensor(accomp_signal.T, dtype=torch.float)

    #             accomp_signal = self.source_augmentations(accomp_signal)

    #             audio_sources["accompaniment"] += accomp_signal
    #         except Exception as err:
    #             print(accomp_track, flush=True)
    #             print(f"start {start}", flush=True)
    #             print(f"len {segment_length}", flush=True)
    #             print(err)

    #     # prepare mixture
    #     audio_mix = torch.stack(list(audio_sources.values())).sum(0)
    #     if self.regularizer is not None:
    #         reg_mix, mix_map = self.regularizer.regularize(
    #             audio_mix, sample_rate=self.sample_rate
    #         )
    #         reg_target, _ = self.regularizer.regularize(
    #             audio_sources["target"],
    #             sample_rate=self.sample_rate,
    #             rhythm_map=mix_map,
    #         )
    #         reg_accomp, _ = self.regularizer.regularize(
    #             audio_sources["accompaniment"],
    #             sample_rate=self.sample_rate,
    #             rhythm_map=mix_map,
    #         )

    #         target_samples = reg_mix.shape[-1]
    #         reg_target = _match_time_length(reg_target, target_samples)
    #         reg_accomp = _match_time_length(reg_accomp, target_samples)

    #         audio_mix = reg_mix
    #         audio_sources = torch.stack([reg_target, reg_accomp], dim=0)
    #     else:
    #         audio_sources = torch.stack(
    #             [audio_sources["target"], audio_sources["accompaniment"]],
    #             dim=0,
    #         )

    #     return audio_mix, audio_sources
        #Original Clarity:
#         audio_sources = torch.stack(
#             [audio_sources["target"], audio_sources["accompaniment"]],
#             dim=0,
#         )
# ##Actually this loader might be a better place to call the rhythm standardization so that everything that loads the data automatically uses it.
#         return audio_mix, audio_sources

    def get_infos(self):
        """Get dataset infos (for publishing models).

        Returns:
            dict, dataset infos with keys `dataset`, `task` and `licences`.
        """
        infos = dict()
        infos["dataset"] = self.dataset_name
        infos["task"] = "separation"
        infos["licenses"] = [ensembleset_license, woodwing_licence]
        return infos


ensembleset_license = dict(
    title="EnsembleSet",
    title_link="https://zenodo.org/records/6519024",
    author="Saurjya Sarkar, Emmanouil Benetos, Mark Sandler",
    licence="CC BY-NC 4.0",
    licence_link="https://creativecommons.org/licenses/by-nc/4.0/",
    non_commercial=False,
)

woodwing_licence = dict(
    title="CadenzaWoodwind",
    title_link="",
    author="Alex Miller, Trevor Cox, Gerardo Roa Dabike",
    licence="CC NC 4.0",
    licence_link="https://creativecommons.org/licenses/by/4.0/",
    non_commercial=False,
)


if __name__ == "__main__":
    _root_path = Path(
        "/media/gerardoroadabike/Extreme"
        " SSD1/Challenges/CAD2/cadenza_data/cad2/task2/audio"
    )
    _music_tracks_file = Path(
        "/media/gerardoroadabike/Extreme"
        " SSD1/Challenges/CAD2/cadenza_data/cad2/task2/metadata/music.valid.json"
    )
    for target_source in [
        "Bassoon",
        # "Cello",
        # "Clarinet",
        # "Flute",
        # "Oboe",
        # "Sax",
        # "Viola",
        # "Violin",
    ]:
        dataset = RebalanceMusicDataset(
            _root_path,
            _music_tracks_file,
            target_source,
            split="valid",
            random_track_mix=False,
            random_segments=False,
            segment_length=None,
        )
        for x, y in dataset:
            print(x.shape, y.shape)
