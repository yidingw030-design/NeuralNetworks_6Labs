import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

LAB = Path(__file__).resolve().parents[1]
packaged_tools = Path(__file__).with_name("_course_common")
sys.path.insert(0, str(packaged_tools if packaged_tools.is_dir() else LAB.parent / "tools"))
from course_data import LABELS, NAMES, geometry, official_eval, read_clips
from evaluation import classification_metrics, plot_confusion


def calc_features(clips, family):
    arrays = []
    for clip in tqdm(clips, desc=f"Landmarks: {family}", mininterval=4):
        points = clip.landmarks
        if family == "distance":
            array = np.linalg.norm(points - points[:, 30:31], axis=2)
        else:
            array = geometry(points)
            if family == "motion":
                delta = np.diff(array, axis=0, prepend=array[:1])
                array = np.concatenate((array, delta), axis=1)
        arrays.append(array)
    return np.concatenate(arrays)


def classification(train_x, train_y, val_x, train_clips, experiment, config):
    counts = np.array([len(c.labels) for c in train_clips])
    weights = np.repeat(1 / counts, counts)
    weights /= weights.mean()
    if experiment == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=config["forest_trees"], min_samples_leaf=4,
                                     n_jobs=4, random_state=config["seed"], class_weight="balanced")
        model.fit(train_x, train_y, sample_weight=weights)
    else:
        transforms = [StandardScaler()]
        if experiment == "logistic_pca":
            transforms.append(PCA(config["pca_components"], random_state=config["seed"]))
        model = make_pipeline(*transforms, LogisticRegression(
            C=config["logistic_c"], max_iter=500, class_weight="balanced", random_state=config["seed"],
        ))
        model.fit(train_x, train_y, logisticregression__sample_weight=weights)
    return model, model.predict_proba(val_x)


def summarize_predictions(clips, probabilities, classes):
    split = np.cumsum([len(c.labels) for c in clips])[:-1]
    frame_classes = classes[probabilities.argmax(1)]
    clip_classes = np.asarray([int(np.median(p)) for p in np.split(frame_classes, split)])
    clip_probability = np.stack([p.mean(0) for p in np.split(probabilities, split)])
    return frame_classes, clip_classes, classes[clip_probability.argmax(1)]


def summarize_regression(clips, predictions):
    split = np.cumsum([len(c.labels) for c in clips])[:-1]
    return np.stack([p.mean(0) for p in np.split(predictions, split)])


def main():
    config = json.loads((LAB / "configs" / "experiment.json").read_text())
    results = LAB / "results"
    figures = LAB / "figures"
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    (LAB / "checkpoints").mkdir(exist_ok=True)
    all_metrics = {}
    for data in ("ravdess",):
        train_clips = read_clips(data, "train")
        test_clips = read_clips(data, official_eval(data))
        if set(c.name for c in train_clips) & set(c.name for c in test_clips):
            raise ValueError(f"{data}: teacher lists share clip IDs")
        train_y = np.concatenate([clip.labels for clip in train_clips])
        frame_y = np.concatenate([clip.labels for clip in test_clips])
        clip_y = np.array([clip.label for clip in test_clips])
        labels, names = LABELS[data], NAMES[data]
        experiments = {}
        all_metrics[data] = {"evaluation_split": official_eval(data),
                             "train_clips": len(train_clips), "train_frames": len(train_y),
                             "experiments": experiments}
        for family in ("distance", "geometry", "motion"):
            train_x = calc_features(train_clips, family)
            eval_x = calc_features(test_clips, family)
            for estimator in ("logistic", "logistic_pca", "extra_trees") if family == "geometry" else ("logistic",):
                name = f"{family}_{estimator}"
                start = perf_counter()
                model, proba = classification(train_x, train_y, eval_x, train_clips, estimator, config)
                frame_p, clip_p, pooled_p = summarize_predictions(test_clips, proba, model.classes_)
                joblib.dump(model, LAB / "checkpoints" / f"{data}_{name}.joblib", compress=3)
                report = {
                    "features": train_x.shape[1],
                    "seconds": perf_counter() - start,
                    "frames": classification_metrics(frame_y, frame_p, labels, names),
                    "clips": classification_metrics(clip_y, clip_p, labels, names),
                    "clips_mean_probability": classification_metrics(clip_y, pooled_p, labels, names),
                }
                experiments[name] = report
                for level, title in (("frames", "кадры"), ("clips", "клипы")):
                    plot_confusion(figures / f"{data}_{name}_{level}.png", f"{data.upper()} — {title}",
                                   report[level], names)
                np.savez_compressed(results / f"{data}_{name}_predictions.npz",
                                    clip_ids=[c.name for c in test_clips],
                                    frame_counts=[len(c.labels) for c in test_clips],
                                    clip_target=clip_y, clip_prediction=clip_p, clip_mean_probability=pooled_p,
                                    frame_target=frame_y, frame_prediction=frame_p)
                print(data, name, report["frames"]["macro_f1"], report["clips"]["macro_f1"], flush=True)
        (results / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
