import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import opensmile
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

LAB = Path(__file__).resolve().parents[1]
packaged_tools = Path(__file__).with_name("_course_common")
sys.path.insert(0, str(packaged_tools if packaged_tools.is_dir() else LAB.parent / "tools"))
from course_data import LABELS, NAMES, official_eval, read_clips
from evaluation import classification_metrics, plot_confusion


def calc_features(clips, family, cache_path):
    smile = opensmile.Smile(
        feature_set=getattr(opensmile.FeatureSet, family),
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    signature = [f"{clip.name}:{clip.audio.stat().st_size}:{clip.audio.stat().st_mtime_ns}" for clip in clips]
    if cache_path.exists():
        with np.load(cache_path) as stored:
            if stored["signature"].tolist() == signature:
                return stored["features"]
    vectors = []
    for clip in tqdm(clips, desc=family, mininterval=4):
        features = smile.process_file(str(clip.audio)).to_numpy()
        if len(features) != 1:
            raise ValueError(f"Expected one vector for {clip.audio}, got {len(features)}")
        vectors.append(features[0])
    matrix = np.stack(vectors)
    matrix[~np.isfinite(matrix)] = np.nan
    temporary = cache_path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, signature=signature, features=matrix)
    temporary.replace(cache_path)
    return matrix


def classification(train_x, train_y, eval_x, config):
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1000, C=config["logistic_c"], class_weight="balanced",
                           random_state=config["seed"]),
    )
    pipeline.fit(train_x, train_y)
    return pipeline, pipeline.predict(eval_x)


def main():
    config = json.loads((LAB / "configs" / "experiment.json").read_text())
    results = LAB / "results"
    figures = LAB / "figures"
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    features_dir = LAB / "checkpoints" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for dataset in ("ravdess",):
        train_clips = read_clips(dataset, "train")
        eval_clips = read_clips(dataset, official_eval(dataset))
        if {clip.audio for clip in train_clips} & {clip.audio for clip in eval_clips}:
            raise ValueError(f"{dataset}: audio path overlap between training and evaluation")
        retained = {}
        for split, clips in (("train", train_clips), ("evaluation", eval_clips)):
            missing = [clip.name for clip in clips if not clip.audio.is_file()]
            retained[split] = [clip for clip in clips if clip.audio.is_file()]
            with (results / f"{dataset}_{split}_missing_audio.json").open("w", encoding="utf-8") as output:
                json.dump(missing, output, indent=2)
            if not retained[split]:
                raise FileNotFoundError(f"{dataset}/{split}: no audio using recorded paths")
        train_clips, eval_clips = retained["train"], retained["evaluation"]
        train_y = np.array([clip.label for clip in train_clips])
        clip_y = np.array([clip.label for clip in eval_clips])
        frame_y = np.concatenate([clip.labels for clip in eval_clips])
        frame_counts = [len(clip.labels) for clip in eval_clips]
        names, labels = NAMES[dataset], LABELS[dataset]
        metrics = {"evaluation_split": official_eval(dataset), "train_clips": len(train_clips),
                   "eval_clips": len(eval_clips), "experiments": {}}
        all_metrics[dataset] = metrics
        for family in config["smile_feature_sets"]:
            train = calc_features(train_clips, family, features_dir / f"{dataset}_train_{family}.npz")
            evaluation = calc_features(eval_clips, family, features_dir / f"{dataset}_eval_{family}.npz")
            estimator, clip_p = classification(train, train_y, evaluation, config)
            joblib.dump(estimator, LAB / "checkpoints" / f"{dataset}_{family}_classifier.joblib", compress=3)
            frame_p = np.repeat(clip_p, frame_counts)
            row = {"dimensions": train.shape[1], "training_nonfinite": int(np.isnan(train).sum()),
                   "clips": classification_metrics(clip_y, clip_p, labels, names),
                   "frames": classification_metrics(frame_y, frame_p, labels, names)}
            metrics["experiments"][family] = row
            for level, title in (("clips", "клипы"), ("frames", "кадры")):
                plot_confusion(figures / f"{dataset}_{family}_{level}.png",
                               f"{dataset.upper()} — {family} / {title}", row[level], names)
            with (results / f"{dataset}_{family}_classification.csv").open(
                "w", newline="", encoding="utf-8",
            ) as output:
                writer = csv.writer(output)
                writer.writerow(["clip", "video_frames", "class", "prediction"])
                writer.writerows((clip.name, n, y, p) for clip, n, y, p in
                                 zip(eval_clips, frame_counts, clip_y, clip_p))
            np.savez_compressed(results / f"{dataset}_{family}_frame_predictions.npz",
                                frame_counts=frame_counts, target=frame_y, prediction=frame_p)
        (results / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")


def classification_pca(train_x, train_y, eval_x, config, pca_dim):
    """Optional PCA experiment from the course template, outside the two reported runs."""
    from sklearn.decomposition import PCA
    if not pca_dim:
        return classification(train_x, train_y, eval_x, config)
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PCA(n_components=pca_dim, random_state=config["seed"]),
                             LogisticRegression(max_iter=1000, C=config["logistic_c"],
                                                class_weight="balanced", random_state=config["seed"]))
    pipeline.fit(train_x, train_y)
    return pipeline, pipeline.predict(eval_x)


if __name__ == "__main__":
    main()
