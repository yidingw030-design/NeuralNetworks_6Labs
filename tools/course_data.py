"""Reader for the supplied AVDBParser metadata and teacher split lists."""
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(os.environ.get(
    "NEURAL_NETWORKS_DATA", Path(__file__).resolve().parents[1] / "shared_datasets" / "extracted",
)).resolve()
LABELS = {"ravdess": [2, 3, 4, 5, 6, 7, 8], "omg": list(range(7))}
NAMES = {
    "ravdess": ["calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"],
    "omg": ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
}


@dataclass
class Clip:
    name: str
    frames: list
    labels: np.ndarray
    targets: np.ndarray
    landmarks: np.ndarray
    audio: Path

    @property
    def label(self):
        return int(np.median(self.labels))

    @property
    def target(self):
        return self.targets.mean(0)


def locate(dataset, split):
    prefixes = {"ravdess": "ryerson", "omg": "omgemotionchallenge", "afew": "afew-va"}
    names = {"train": "train", "validation": "valid", "test": "test"}
    target = names[split] + "_data_with_landmarks.txt"
    candidates = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d.casefold() not in {"frames", "wave", "video", "audio"}]
        base = Path(folder)
        if target in files and any(
            part.casefold().startswith(prefixes[dataset]) for part in base.relative_to(ROOT).parts
        ):
            candidates.append(base / target)
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one {dataset}/{split} list, found {candidates} in {ROOT}")
    return candidates[0]


def read_clips(dataset, split):
    """Use AVDBParser's row format, label convention and clip aggregation."""
    listing = locate(dataset, split)
    return AVDBParser(dataset, listing).get_data()


class AVDBParser:
    """Compact Windows adaptation of the supplied grouped-metadata reader."""

    def __init__(self, dataset, listing, media_root=None, blind=False):
        self.dataset = dataset
        self.listing = Path(listing)
        self.media_root = media_root
        self.blind = blind

    def get_data(self):
        return read_groups(self.dataset, self.listing, media_root=self.media_root, blind=self.blind)


def read_groups(dataset, listing, *, media_root=None, blind=False):
    parent = listing.parent if media_root is None else Path(media_root)
    media_folder = {"ravdess": "Video", "omg": "frames", "afew": "crop"}
    frame_root = parent / media_folder[dataset]
    if not frame_root.is_dir() and dataset != "ravdess":
        frame_root = parent
    groups = {}
    with listing.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            row = line.split()
            if not row:
                continue
            if len(row) not in ((137, 139, 140) if blind else (139, 140)):
                raise ValueError(f"{listing}:{line_no}: invalid row length {len(row)}")
            relative = PurePosixPath(row[0].replace(chr(92), "/"))
            if relative.is_absolute() or ".." in relative.parts or any(":" in p for p in relative.parts):
                raise ValueError(f"{listing}:{line_no}: expected a dataset-relative image path")
            label = int(row[3]) if len(row) == 140 and not blind else -1
            if dataset == "ravdess" and label == 1:
                continue
            if not blind and dataset in LABELS and label not in LABELS[dataset]:
                raise ValueError(f"{listing}:{line_no}: invalid class label {label}")
            values = np.array(row[-136:], dtype=np.float32)
            clip_key = relative.parent.as_posix()
            group = groups.setdefault(clip_key, ([], [], [], []))
            group[0].append(frame_root.joinpath(*relative.parts))
            group[1].append(label)
            group[2].append((0., 0.) if blind else (float(row[1]), float(row[2])))  # OMG order: arousal, valence
            group[3].append(values.reshape(68, 2))
    if not groups:
        raise ValueError(f"No retained clips in {listing}")
    clips = []
    for key, (frames, labels, targets, points) in groups.items():
        order = np.arange(len(frames))
        if all(frame.stem.isdecimal() for frame in frames):
            order = np.asarray(sorted(order, key=lambda i: int(frames[i].stem)))
        clips.append(Clip(
            key, [frames[i] for i in order], np.asarray(labels)[order],
            np.asarray(targets, dtype=np.float32)[order], np.asarray(points)[order],
            audio_path(parent, dataset, key),
        ))
    return clips


def audio_path(parent, dataset, key):
    relative = PurePosixPath(key)
    if dataset == "ravdess":
        name = relative.with_suffix(".wav").name
        name = "03" + name[2:] if name.startswith("01-") else name
        return (parent / "Audio").joinpath(*relative.parts[:-1], name)
    return (parent / "wave").joinpath(*relative.parts[:-1], relative.name + ".wav")


def aligned_landmarks(points):
    eyes = points[:, 42:48].mean(1) - points[:, 36:42].mean(1)
    size = np.maximum(np.linalg.norm(eyes, axis=1), 1e-6)
    x_axis = eyes / size[:, None]
    y_axis = np.stack((-x_axis[:, 1], x_axis[:, 0]), axis=1)
    centered = points - points[:, 30:31]
    axes = np.stack((x_axis, y_axis), axis=-1)
    return (centered @ axes) / size[:, None, None]


def geometry(points):
    aligned = aligned_landmarks(points)
    left = [37, 38, 43, 44, 48, 51, 62, 19, 24, 21, 22, 48, 54, 31, 35, 8]
    right = [41, 40, 47, 46, 54, 57, 66, 37, 44, 39, 42, 30, 30, 48, 54, 57]
    distances = np.linalg.norm(aligned[:, left] - aligned[:, right], axis=2)
    return np.concatenate((aligned.reshape(len(points), -1), distances), axis=1)


def official_eval(dataset):
    return "test" if dataset == "ravdess" else "validation"
