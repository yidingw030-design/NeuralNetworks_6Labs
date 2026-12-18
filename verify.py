"""Check the submitted predictions and report tables. No model fitting or network access."""
from pathlib import Path
import csv
import hashlib
from sklearn.manifold import trustworthiness
import json
import re
import subprocess
import sys
import numpy as np
from sklearn.metrics import f1_score, silhouette_score

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_weights():
    manifest = read_json(ROOT/"models/manifest.json")
    for rel, expected in manifest.items():
        p = ROOT/rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or corrupt model: {rel}")
    print(f"Checked {len(manifest)} model files.", flush=True)


def check_embeddings():
    folder = ROOT / "Lab_01/results"
    history = read_csv(folder / "optimization.csv")
    metrics = read_json(folder / "metrics.json")
    assert len(history) == 600
    for family, result in metrics["features"].items():
        rows = read_csv(folder / f"{family}_embedding.csv")
        assert len({r["clip"] for r in rows}) == len(rows) == metrics["clips"]
        labels = [int(r["emotion"]) for r in rows]
        with np.load(folder/"features.npz") as data:
            assert data["clip_ids"].tolist() == [r["clip"] for r in rows]
            features = data[family]
        np.testing.assert_allclose(silhouette_score(features, labels), result["input_silhouette"], atol=1e-6)
        for prefix, name in [("pca", "PCA"), ("tsne", "t-SNE")]:
            xy = np.array([[r[prefix+"_1"], r[prefix+"_2"]] for r in rows], dtype=np.float32)
            np.testing.assert_allclose(trustworthiness(features, xy, n_neighbors=10),
                                       result[name]["trustworthiness_10"], atol=1e-6)
            np.testing.assert_allclose(silhouette_score(xy, labels), result[name]["silhouette"], atol=1e-6)
        np.testing.assert_allclose(float(history[-1][family]), result["tsne_kl"])
    print("Lab 01: six projections and three final KL divergences verified.", flush=True)


def check_ravdess(n):
    folder = ROOT / f"Lab_{n:02}/results"
    runs = read_json(folder / "metrics.json")["ravdess"]["experiments"]
    for name, run in runs.items():
        stem = "ravdess_" + name
        if n == 2:
            with np.load(folder / (stem + "_predictions.npz")) as d:
                sets = {"clips": (d["clip_target"], d["clip_prediction"]),
                        "frames": (d["frame_target"], d["frame_prediction"]),
                        "clips_mean_probability": (d["clip_target"], d["clip_mean_probability"])}
        else:
            rows = read_csv(folder / (stem + "_classification.csv"))
            clips = tuple(np.array([int(r[k]) for r in rows]) for k in ("class", "prediction"))
            with np.load(folder / (stem + "_frame_predictions.npz")) as d:
                sets = {"clips": clips, "frames": (d["target"], d["prediction"])}
        for unit, (truth, pred) in sets.items():
            assert len(truth) == len(pred) == run[unit]["n"]
            np.testing.assert_allclose(f1_score(truth, pred, average="macro"), run[unit]["macro_f1"])
            np.testing.assert_allclose(np.mean(truth == pred), run[unit]["accuracy"])
    print(f"Lab {n:02}: {len(runs)} RAVDESS classifiers verified.", flush=True)


def check_tables(n):
    folder = ROOT / f"Lab_{n:02}/report"
    source = (folder / f"Lab_{n:02}_Report_RU.tex").read_text(encoding="utf8")
    runs = ROOT / "OMG_retrain" / folder.parent.name
    count = 0
    for line in source.splitlines():
        if not re.search(r" & [AV] & ", line):
            continue
        desc, axis, *cells = (t.strip() for t in line.split("\\\\")[0].split("&"))
        split = "test" if "тест" in desc.lower() else "validation"
        if n == 2:
            file = runs / f"geometry_ridge_{split}.npz"
        elif n == 3:
            family = "ComParE_2016" if "ComParE" in desc else "eGeMAPSv02"
            file = runs / f"{family}_ridge_{split}.npz"
        else:
            variant = {4: "transfer_ccc", 5: "step"+desc[0], 6: "statistics_pooling"}[n]
            file = runs / variant / (split+".npz")
        prefix = "clip_" if n >= 4 and not any(x in desc for x in ("кадр", "окно")) else ""
        col = {"A": 0, "V": 1}[axis]
        with np.load(file) as z:
            y, p = (z[prefix+k][:, col].astype(float) for k in ("target", "prediction"))
        error = np.abs(y-p)
        if len(cells) == 4:
            cov = np.mean((y-y.mean())*(p-p.mean()))
            ccc = 2*cov / (y.var()+p.var()+(y.mean()-p.mean())**2)
            values = [(error**2).mean(), error.mean(), np.corrcoef(y,p)[0,1], ccc]
        else:
            excess = error[error > .1] - .1
            values = [(error < .1).mean(), excess.mean(), excess.std(ddof=1)]
        observed = [float(v.replace(",", ".").replace("−", "-")) for v in cells]
        np.testing.assert_allclose(observed, values, atol=0.00005001, rtol=0, err_msg=line)
        count += 1
    assert count == {2: 8, 3: 16, 4: 16, 5: 32, 6: 8}[n]
    print(f"Lab {n:02}: {count} regression table rows verified.", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    check_weights()
    check_embeddings()
    for number in (2, 3):
        check_ravdess(number)
    for number in range(2, 7):
        check_tables(number)
    for script in ("OMG_retrain/verify_results.py", "OMG_lab04_round2/verify.py"):
        subprocess.run([sys.executable, "-B", str(ROOT / script), "--check"], cwd=ROOT, check=True)
    print("All checks passed.")

