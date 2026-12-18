"""Run the published checks, inference, or a clean experiment in a separate directory."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"shared_datasets"
WEIGHTS = ROOT/"shared_models/resnet18-f37072fd.pth"
SPLIT = DATA/"OMG_holdout_v1"
TRAIN = [
    ["Lab_01/code/dataviz.py"],
    ["Lab_02/code/main.py"], ["Lab_03/code/main.py"],
    ["OMG_retrain/classical.py", "2"], ["OMG_retrain/classical.py", "3"],
    ["OMG_retrain/deep.py", "4"], ["OMG_retrain/overfit.py"], ["OMG_retrain/paired_check.py"],
    ["OMG_retrain/deep.py", "5"], ["OMG_retrain/deep.py", "6"],
    ["OMG_retrain/verify_results.py", "--models"], ["OMG_retrain/figures.py"],
    ["OMG_lab04_round2/train.py"], ["OMG_lab04_round2/verify.py", "--models"],
    ["tools/export_models.py"],
]


def run(cwd, *args):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=cwd, check=True)


def init_workspace(work):
    import torch
    from tools.prepare_data import digest, DIGEST
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to train the neural models.")
    if not WEIGHTS.exists() or digest(WEIGHTS) != DIGEST:
        raise ValueError("Run tools/prepare_data.py --imagenet first.")
    src = Path(os.environ.get("NEURAL_NETWORKS_DATA", DATA/"extracted")).resolve()
    if not (src/"Ryerson/train_data_with_landmarks.txt").is_file():
        raise FileNotFoundError(f"Missing training data in {src}")
    os.environ["NEURAL_NETWORKS_DATA"] = str(src)
    if not (SPLIT/"omg_TestVideos/test_data_with_landmarks.txt").exists():
        raise FileNotFoundError("Run tools/prepare_data.py first.")
    work.mkdir(parents=True, exist_ok=False)
    for folder in ["tools", "course", "OMG_retrain", "OMG_lab04_round2",
                   *(f"Lab_{n:02}" for n in range(1, 7))]:
        for p in (ROOT/folder).rglob("*"):
            if not p.is_file() or not (p.suffix in (".py", ".yml") or p.name == "experiment.json"):
                continue
            target = work/p.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, target)
    for name in ("evaluate.py", "requirements.txt"):
        shutil.copyfile(ROOT/name, work/name)
    (work/"shared_models").mkdir()
    shutil.copyfile(WEIGHTS, work/"shared_models"/WEIGHTS.name)
    # Reuse the verified split, including its test media, without modifying it.
    shutil.copytree(SPLIT, work/"shared_datasets"/SPLIT.name)
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "plan", "replay", "train"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.mode == "verify":
        run(ROOT, "verify.py")
    elif args.mode == "plan":
        for cmd in TRAIN:
            if not (ROOT/cmd[0]).is_file():
                raise FileNotFoundError(cmd[0])
            print("python", " ".join(cmd))
    elif args.mode == "replay":
        out = (args.out or ROOT/"runs_local/replay").resolve()
        out.mkdir(parents=True, exist_ok=False)
        flags = ["--device", args.device] if args.device else []
        for dataset in ("ravdess", "omg"):
            run(ROOT, "evaluate.py", "--dataset", dataset, "--all", "--output", out/dataset, *flags)
            run(ROOT, "tools/compare.py", out/dataset, "--dataset", dataset, "--complete")
    else:
        work = init_workspace((args.out or ROOT/"runs_local/training").resolve())
        for cmd in TRAIN:
            run(work, *cmd)
        print("New run:", work)

