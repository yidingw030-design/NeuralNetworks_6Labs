"""Compare a replay with the submitted test predictions, in the same clip order."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(folder, dataset, complete=False):
    metrics = json.loads((folder/"metrics.json").read_text(encoding="utf8"))
    if complete:
        expected = set()
        for n in ((2, 3) if dataset == "ravdess" else range(2, 7)):
            lab = f"Lab_{n:02}"
            if dataset == "ravdess":
                variants = json.loads((ROOT/lab/"results/metrics.json").read_text())["ravdess"]["experiments"]
            else:
                record = json.loads((ROOT/"OMG_retrain"/lab/"metrics.json").read_text())
                variants = record["test"] if n < 4 else record["variants"]
            expected.update(lab+"/"+name for name in variants)
        if set(metrics) != expected:
            raise ValueError(f"Unexpected or missing variants: {expected ^ set(metrics)}")
    report = {}
    for key in metrics:
        lab, name = key.split("/")
        rows = read(folder/(key+".csv"))
        ids = [r["clip"] for r in rows]
        classes = "label" in rows[0]
        if dataset == "ravdess":
            base = ROOT/lab/"results"
            if lab == "Lab_03":
                ref = read(base/f"ravdess_{name}_classification.csv")
                target_ids = [r["clip"] for r in ref]
                reference = np.array([int(r["prediction"]) for r in ref])
                with np.load(base/f"ravdess_{name}_frame_predictions.npz") as z:
                    frames = z["prediction"]
            else:
                with np.load(base/f"ravdess_{name}_predictions.npz") as z:
                    target_ids, reference, frames = z["clip_ids"].tolist(), z["clip_prediction"], z["frame_prediction"]
        else:
            base = ROOT/"OMG_retrain"/lab
            file = base/(name+"_test.npz") if lab in ("Lab_02", "Lab_03") else base/name/"test.npz"
            with np.load(file) as z:
                target_ids = z["clip_ids"].tolist()
                reference = z["clip_prediction"] if "clip_prediction" in z else z["prediction"]
                frames = z["frame_prediction"] if classes else z["prediction"]
        if ids != target_ids:
            raise ValueError(f"Unexpected clip IDs or order: {key}")
        if classes:
            values = np.array([int(r["label"]) for r in rows])
            with np.load(folder/(key+".npz")) as z:
                np.testing.assert_array_equal(z["frame_prediction"], frames)
            np.testing.assert_array_equal(values, reference)
        else:
            values = np.array([[float(r["arousal"]), float(r["valence"])] for r in rows])
            np.testing.assert_allclose(values, reference, atol=0.002, rtol=0)
            if lab not in ("Lab_02", "Lab_03"):
                with np.load(folder/(key+".npz")) as z:
                    np.testing.assert_allclose(z["prediction"], frames, atol=0.01, rtol=0)
        report[key] = float(np.max(np.abs(values-reference)))
        print(key, len(ids), "max clip difference:", report[key])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dataset", choices=("ravdess", "omg"), default="omg")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.dataset, args.complete)

