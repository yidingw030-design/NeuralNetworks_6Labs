"""Prepare the course datasets. Uses only local archives unless --imagenet is set."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request

BASE = Path(__file__).resolve().parents[1]
DATA = BASE/"shared_datasets"
WEIGHT = BASE/"shared_models/resnet18-f37072fd.pth"
DIGEST = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def imagenet():
    if not WEIGHT.is_file():
        WEIGHT.parent.mkdir(exist_ok=True)
        part = WEIGHT.with_suffix(".part")
        with urllib.request.urlopen("https://download.pytorch.org/models/"+WEIGHT.name, timeout=120) as src:
            with part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if digest(part) != DIGEST:
            raise ValueError("Unexpected ImageNet checkpoint digest")
        part.replace(WEIGHT)
    if digest(WEIGHT) != DIGEST:
        raise ValueError(f"Unexpected weights: {WEIGHT}")


def archives(folder):
    for filename, expected in json.loads((BASE/"course/archives.json").read_text()).items():
        path = folder/filename
        if path.stat().st_size != expected["size"] or digest(path, "sha1") != expected["sha1"]:
            raise ValueError(f"Incomplete or different course archive: {path}")
        print("OK", filename, flush=True)


def extract(folder, dest, unrar):
    exe = shutil.which(unrar)
    if not exe:
        raise FileNotFoundError("Set --unrar to the installed UnRAR executable.")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Choose an empty destination: {dest}")
    def expand(file, target):
        target.mkdir(exist_ok=True, parents=True)
        subprocess.run([exe, "x", "-o-", "-p-", "-idq", "-ol-", str(file.resolve()),
                        str(target.resolve())+os.sep], check=True)
    expand(folder/"data.part1.rar", dest)
    for name in ("Ryerson", "OMGEmotionChallenge/omg_TrainVideos", "OMGEmotionChallenge/omg_ValidVideos"):
        expand(dest/(name+".rar"), dest/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Directory with the six RAR volumes")
    parser.add_argument("--check-archives", action="store_true", help="Check volumes only")
    parser.add_argument("--unrar", default="unrar")
    parser.add_argument("--imagenet", action="store_true", help="Also fetch/check the initial weights for training")
    args = parser.parse_args()
    root = Path(os.getenv("NEURAL_NETWORKS_DATA", DATA/"extracted")).resolve()
    if args.archives:
        archives(args.archives)
        if args.check_archives:
            return
        extract(args.archives, root, args.unrar)
    elif args.check_archives:
        parser.error("--check-archives requires --archives")
    if args.imagenet:
        imagenet()
    if not (root/"Ryerson/train_data_with_landmarks.txt").is_file():
        raise FileNotFoundError(f"Expected Ryerson/ under {root}")
    holdout = DATA/"OMG_holdout_v1"
    if not (holdout/"train_data_with_landmarks.txt").exists():
        subprocess.run([sys.executable, "-B", str(BASE/"tools/omg_holdout.py"), "--build"], check=True)
    subprocess.run([sys.executable, "-B", str(BASE/"tools/verify_omg_holdout.py")], check=True)


if __name__ == "__main__":
    main()

