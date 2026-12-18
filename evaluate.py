"""Run saved models on a course test list. No fitting or model selection."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import os
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"OMG_retrain"), str(ROOT/"tools")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache"/"matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/".cache"/"numba"))
import numpy as np
import torch
from torch import nn
from course_data import AVDBParser, locate, LABELS, NAMES
from evaluation import classification_metrics, regression_metrics
from portable import predict
from course.accuracy import AccuracyRegression
from Lab_02.code import main as face
from Lab_03.code import main as audio
from Lab_04.code.image_processor import face_image
from Lab_04.code.pretrained_net import build_model as resnet
from Lab_05.code.model import build_model as video
from Lab_06.code.stp_net import STPNet
from Lab_06.code.audio_processor import LogMel
from av_batches import EmotionSamples
from data import inputs


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["omg", "ravdess"], default="omg")
    p.add_argument("--list", type=Path, help="Course list with paths and 68 landmarks")
    p.add_argument("--media", type=Path, help="Root containing frames/ and wave/")
    p.add_argument("--labs", type=int, choices=range(2, 7), nargs="+")
    p.add_argument("--all", action="store_true", help="Include alternatives from the first cycle")
    p.add_argument("--blind", action="store_true", help="Ignore labels and export only predictions")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    a = p.parse_args()
    if a.dataset == "ravdess" and (a.blind or any(n > 3 for n in a.labs or [])):
        p.error("RAVDESS uses labelled clips in labs 2 and 3")
    if a.output.exists():
        p.error("Choose a new --output directory")
    if a.list is None:
        a.list = locate("ravdess", "test") if a.dataset == "ravdess" else (
            ROOT/"shared_datasets/OMG_holdout_v1/omg_TestVideos/test_data_with_landmarks.txt")
    if not a.list.is_file():
        p.error("Missing list. Prepare data first, or set --list and --media.")
    a.labs = a.labs or ([2, 3] if a.dataset == "ravdess" else list(range(2, 7)))
    return a


def classify(n, name, features, model, clips):
    result, labels = predict(model, features)
    if labels is None:
        return None, face.summarize_regression(clips, result) if n == 2 else result
    if n == 2:
        frames, pooled, _ = face.summarize_predictions(clips, result, labels)
    else:
        pooled = labels[result.argmax(1)]
        frames = np.repeat(pooled, [len(c.frames) for c in clips])
    return frames, pooled


def classical(n, clips, args, lab, output):
    source = ROOT/"models"/args.dataset/lab
    if args.dataset == "omg":
        select = read(ROOT/"OMG_retrain"/lab/"selection.json")
        variants = {key: r["family"] for key, r in select["validation"].items()
                    if args.all or key in (select["selected_classifier"], select["selected_regressor"])}
    else:
        variants = {key: key.split("_")[0] if n == 2 else key
                    for key in read(ROOT/lab/"results/metrics.json")["ravdess"]["experiments"]}
    for family in dict.fromkeys(variants.values()):
        if n == 2:
            features = face.calc_features(clips, family)
        else:
            features = audio.calc_features(clips, family, output/f"{family}_features.npz")
        for name, group in variants.items():
            if group == family:
                frames, pooled = classify(n, name, features, source/(name+".npz"), clips)
                yield name, frames, pooled


def image_batches(n, clips, cfg):
    size, batch = cfg["image_size"], cfg["batch_size"]
    stride = cfg.get("anchor_stride", 1)
    buf = []
    with ThreadPoolExecutor(4) as pool:
        for c in clips:
            def load(i):
                return face_image(c.frames[i], c.landmarks[i], size, False).transpose(1, 2, 0)
            frames = np.stack(list(pool.map(load, range(len(c.frames)))))
            for anchor in range(0, len(frames), stride):
                if n == 4:
                    buf.append(frames[anchor])
                else:
                    offsets = (np.arange(cfg["depth"])-(cfg["depth"]-1)//2)*cfg["temporal_step"]
                    buf.append(frames[np.clip(anchor+offsets, 0, len(frames)-1)])
                if len(buf) == batch:
                    yield torch.from_numpy(np.stack(buf)), []
                    buf = []
    if buf:
        yield torch.from_numpy(np.stack(buf)), []


def batches(n, clips, cfg, output):
    if n != 6:
        yield from image_batches(n, clips, cfg)
        return
    sound = LogMel(output/"spectrograms", cfg)
    data = EmotionSamples(clips, cfg, audio_processor=sound)
    for x, _, extra in data.batches(np.arange(len(clips)), cfg["batch_size"], cfg["decode_workers"], False):
        yield x, extra


@torch.inference_mode()
def deep(n, name, clips, args, lab, output):
    folder = ROOT/"OMG_retrain"/lab/name
    state = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    if state["spec"] != read(folder/"spec.json"):
        raise ValueError(f"Wrong architecture or split in {folder}")
    cfg = state["spec"]["config"]
    model = {4: resnet, 5: video, 6: STPNet}[n]()
    if cfg.get("transfer"):
        model.fc = nn.Sequential(nn.Dropout(cfg["dropout"]), model.fc)
    model.load_state_dict(state["model"])
    model.to(args.device).eval()
    if cfg.get("layout") != "contiguous":
        model.to(memory_format=torch.channels_last)
    parts = []
    for x, extra in batches(n, clips, cfg, output):
        features = inputs(x.to(args.device), False, cfg)
        with torch.autocast("cuda", enabled=args.device == "cuda", dtype=torch.float16):
            pred = model(features, *(t.to(args.device) for t in extra))
        parts.append(pred.float().cpu().numpy())
    y = np.concatenate(parts)
    stride = cfg.get("anchor_stride", 1)
    counts = np.array([1 if n == 6 else (len(c.frames)+stride-1)//stride for c in clips])
    assert counts.sum() == len(y)
    pooled = np.add.reduceat(y, counts.cumsum()-counts, axis=0)/counts[:, None]
    return (y, counts), pooled


def run():
    args = arguments()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    clips = AVDBParser(args.dataset, args.list, args.media or args.list.parent, args.blind).get_data()
    args.output.mkdir(parents=True)
    ids = [c.name for c in clips]
    summary = {}
    for n in args.labs:
        lab = f"Lab_{n:02}"
        folder = args.output/lab
        folder.mkdir()
        if n <= 3:
            results = classical(n, clips, args, lab, folder)
        else:
            chosen = read(ROOT/"OMG_retrain"/lab/"selection.json")
            keys = list(chosen["variants"]) if args.all else [chosen["selected"]]
            results = ((key, *deep(n, key, clips, args, lab, folder)) for key in keys)
        for name, frames, pred in results:
            if len(pred) != len(ids) or not np.isfinite(pred).all():
                raise ValueError(name)
            classification = pred.ndim == 1
            row = {"clips": len(ids)}
            with (folder/f"{name}.csv").open("w", newline="", encoding="utf8") as stream:
                w = csv.writer(stream)
                w.writerow(["clip", "label"] if classification else ["clip", "arousal", "valence"])
                for key, val in zip(ids, pred):
                    w.writerow([key, *np.atleast_1d(val)])
            if n >= 4:
                np.savez_compressed(folder/f"{name}.npz", clip_ids=ids, prediction=frames[0],
                                    counts=frames[1], clip_prediction=pred)
            if classification:
                np.savez_compressed(folder/f"{name}.npz", clip_ids=ids, frame_prediction=frames,
                                    counts=[len(c.frames) for c in clips], clip_prediction=pred)
            if not args.blind:
                if classification:
                    for unit, truth, guess in [("frames", np.concatenate([c.labels for c in clips]), frames),
                                               ("clips", [c.label for c in clips], pred)]:
                        row[unit] = classification_metrics(np.array(truth), guess, LABELS[args.dataset], NAMES[args.dataset])
                else:
                    truth = np.stack([c.target for c in clips])
                    row["regression"] = regression_metrics(truth, pred)
                    if n == 2:
                        course = AccuracyRegression([SimpleNamespace(arousal=a, valence=v) for a,v in truth])
                        row["course_accuracy_percent_V_A"] = course.by_clips(None, pred[:, ::-1].copy())
            summary[f"{lab}/{name}"] = row
            print(lab, name, len(ids), "clips", flush=True)
    (args.output/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    run()

