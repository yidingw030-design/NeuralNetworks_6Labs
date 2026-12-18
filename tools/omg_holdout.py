"""Build the course's local OMG holdout from the original labelled data."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf
if __package__:
    from .course_data import ROOT, NAMES, AVDBParser
else:
    from course_data import ROOT, NAMES, AVDBParser

SOURCE = ROOT / "OMGEmotionChallenge"
OUT = Path(__file__).resolve().parents[1] / "shared_datasets" / "OMG_holdout_v1"
TEST = OUT / "omg_TestVideos"
MEDIA = {"train": SOURCE / "omg_TrainVideos", "validation": SOURCE / "omg_ValidVideos", "test": TEST}
LISTS = {"train": OUT / "train_data_with_landmarks.txt",
         "validation": OUT / "valid_data_with_landmarks.txt",
         "test": TEST / "test_data_with_landmarks.txt"}
ORIG = {s: MEDIA[s] / LISTS[s].name for s in ("train", "validation")}
SEED = 1234
SIZE = 218

def read_split(split):
    """Load the new split without changing any default lab run or checkpoint."""
    return AVDBParser("omg", LISTS[split], media_root=MEDIA[split]).get_data()

def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()

def prefix(key):
    return key.split("/")[0].split("_")[0]

def frame_path(line):
    path = line.split(None, 1)[0].decode("utf-8-sig").replace("\\", "/")
    if len(path.split("/")) != 3 or ":" in path or any(p in {"", ".", ".."} for p in path.split("/")):
        raise ValueError(path)
    return path

def collect(path):
    groups = defaultdict(list)
    with path.open("rb") as f:
        for line in f:
            name = frame_path(line)
            key, jpg = name.rsplit("/", 1)
            _, x, y, label, _ = line.split(None, 4)
            groups[key].append((jpg, float(x), float(y), int(label)))
    return groups

def stats(rows):
    a = np.array([r[1:3] for r in rows]).mean(axis=0)
    return [int(median(r[3] for r in rows)), len(rows), *a]

def choose(train, valid):
    # Balance the seven classes, total frames and two regression means.
    # Never inspect model results. Preserve all groups that overlap validation in train.
    blocked = {prefix(k) for k in valid}
    # Different identifiers can refer to the same material. Keep duplicate
    # audio or matching first/middle/last images out of the holdout.
    matches = defaultdict(list)
    for split, clips in (("train", train), ("validation", valid)):
        for key, rows in clips.items():
            pcm, _ = sf.read(MEDIA[split] / "wave" / (key + ".wav"), dtype="float32")
            matches[hashlib.sha256(pcm.tobytes()).digest()].append(prefix(key))
            images = MEDIA[split] / "frames" / key
            matches[tuple(sha(images / rows[i][0]) for i in (0,len(rows)//2,-1))].append(prefix(key))
    for ids in matches.values():
        if len(ids) > 1:
            blocked.update(ids)
    groups = defaultdict(lambda: np.zeros(10))
    for key, rows in train.items():
        label, frames, x, y = stats(rows)
        vec = groups[prefix(key)]
        vec[label] += 1
        vec[7:] += [frames, x, y]
    target = sum(groups.values()) * (SIZE / len(train))
    # Limit any single source prefix to 15% of the test clips.
    available = sorted(k for k,v in groups.items() if k not in blocked and v[:7].sum() <= .15 * SIZE)
    features = np.stack([groups[g] for g in available])
    counts = features[:, :7].sum(axis=1).astype(int)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(100):
        order = rng.random((4096, len(available))).argsort(axis=1)
        idx, ends = np.where(counts[order].cumsum(axis=1) == SIZE)
        for i, last in zip(idx, ends):
            chosen = order[i, :last + 1]
            totals = features[chosen].sum(axis=0)
            if len(chosen) < 16 or min((features[chosen,:7] > 0).sum(axis=0)) < 2:
                continue
            scale = np.r_[np.sqrt(target[:7]), .06 * target[7], .025 * SIZE, .04 * SIZE]
            cost = np.sum(((totals - target) / scale) ** 2)
            if best is None or cost < best[0]:
                best = cost, {available[j] for j in chosen}
    if best is None:
        raise RuntimeError("Could not allocate a balanced grouped test set")
    return best[1]

def copy_clip(item):
    key, rows = item
    src = MEDIA["train"]
    (TEST / "frames" / key).mkdir(parents=True, exist_ok=True)
    audio = Path("wave") / (key + ".wav")
    (TEST / audio).parent.mkdir(parents=True, exist_ok=True)
    for rel in [audio] + [Path("frames") / key / row[0] for row in rows]:
        with (TEST / rel).open("xb") as out:
            out.write((src / rel).read_bytes())

def build():
    if TEST.exists() or LISTS["train"].exists() or LISTS["validation"].exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    train, valid = [collect(ORIG[s]) for s in ("train", "validation")]
    if (len(train), len(valid)) != (1954, 226) or train.keys() & valid.keys():
        raise ValueError("Unexpected original split")
    selected = choose(train, valid)
    parts = {"train": {k:v for k,v in train.items() if prefix(k) not in selected},
             "validation": valid, "test": {k:v for k,v in train.items() if prefix(k) in selected}}
    TEST.mkdir(parents=True)
    shutil.copyfile(ORIG["validation"], LISTS["validation"])
    with ORIG["train"].open("rb") as src, LISTS["train"].open("xb") as a, LISTS["test"].open("xb") as b:
        for line in src:
            (b if prefix(frame_path(line)) in selected else a).write(line)
    with (OUT / "clips.generated.csv").open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["split", "group_prefix", "clip", "label", "emotion", "frames", "arousal", "valence"])
        for split, data in parts.items():
            print(split, len(data), sum(map(len, data.values())), flush=True)
            for key, rows in data.items():
                label, n, x, y = stats(rows)
                writer.writerow([split, prefix(key), key, label, NAMES["omg"][label], n, x, y])
    generated = OUT / "clips.generated.csv"
    manifest = OUT / "clips.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig") as a, generated.open(encoding="utf-8-sig") as b:
            expected, actual = list(csv.reader(a)), list(csv.reader(b))
        if not expected or expected[0] != actual[0] or len(expected) != len(actual) or any(x[:6] != y[:6] or not np.allclose(
                list(map(float, x[6:])), list(map(float, y[6:])), atol=1e-10)
                for x, y in zip(expected[1:], actual[1:])):
            raise ValueError("The local split differs from the published clip manifest")
        generated.unlink()
    else:
        generated.rename(manifest)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(copy_clip, parts["test"].items()))
    print("Test media copied.", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        parser.print_help()
