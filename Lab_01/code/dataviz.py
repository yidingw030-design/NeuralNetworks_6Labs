import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import torch

LAB = Path(__file__).resolve().parents[1]
packaged_tools = Path(__file__).with_name("_course_common")
sys.path.insert(0, str(packaged_tools if packaged_tools.is_dir() else LAB.parent / "tools"))
from course_data import NAMES, geometry, read_clips
from wrapper import fit

FEATURE_TITLES = {
    "baseline": "Расстояния до носа",
    "temporal": "Динамика геометрии",
    "expression": "Динамика мимики по актёрам",
}


def calc_features(clips, family):
    features = []
    for clip in clips:
        if family == "baseline":
            distances = np.linalg.norm(clip.landmarks - clip.landmarks[:, 30:31], axis=2)
            features.append(distances.mean(0))
        else:
            frame_features = geometry(clip.landmarks)
            if family == "expression":
                regional_distances = frame_features[:, -16:]
                features.append(np.concatenate((regional_distances.mean(0), regional_distances.std(0))))
            else:
                velocity = np.diff(frame_features, axis=0)
                motion = np.abs(velocity).mean(0) if len(velocity) else np.zeros(frame_features.shape[1])
                features.append(np.concatenate((frame_features.mean(0), frame_features.std(0), motion)))
    matrix = np.stack(features)
    if family == "expression":
        actors = np.array([clip.name.partition("/")[0] for clip in clips])
        for actor in np.unique(actors):
            matches = actors == actor
            matrix[matches] -= matrix[matches].mean(axis=0)
    return StandardScaler().fit_transform(matrix).astype(np.float32)


def main():
    config = json.loads((LAB / "configs" / "experiment.json").read_text())
    clips = read_clips("ravdess", "train")
    labels = np.array([clip.label for clip in clips])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = {"device": device, "clips": len(clips), "frames": sum(len(c.frames) for c in clips),
               "counts": {name: int((labels == label).sum())
                          for label, name in zip(range(2, 9), NAMES["ravdess"])}, "features": {}}
    results = LAB / "results"
    figures = LAB / "figures"
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(FEATURE_TITLES), 2, figsize=(10, 10.5), constrained_layout=True)
    histories, matrices = {}, {}
    for row, (family, descriptor) in enumerate(FEATURE_TITLES.items()):
        features = matrices[family] = calc_features(clips, family)
        principal = PCA(n_components=2).fit(features)
        pca = principal.transform(features)
        embedding, history = fit(features, device=device, **config)
        histories[family] = history
        scores = {"dimensions": features.shape[1], "input_silhouette": float(silhouette_score(features, labels)),
                  "pca_variance": principal.explained_variance_ratio_.tolist(), "tsne_kl": history[-1]}
        for column, (method, coords) in enumerate((("PCA", pca), ("t-SNE", embedding))):
            scores[method] = {"silhouette": float(silhouette_score(coords, labels)),
                              "trustworthiness_10": float(trustworthiness(features, coords, n_neighbors=10))}
            ax = axes[row, column]
            for label, name in zip(range(2, 9), NAMES["ravdess"]):
                x, y = coords[labels == label].T
                ax.scatter(x, y, s=13, alpha=0.75, label=name)
            ax.set_title(f"{descriptor} — {method}")
            ax.set_xlabel("Координата 1")
            ax.set_ylabel("Координата 2")
            ax.grid(alpha=0.15)
        metrics["features"][family] = scores
        with (results / f"{family}_embedding.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["clip", "emotion", "pca_1", "pca_2", "tsne_1", "tsne_2"])
            writer.writerows((c.name, c.label, *a, *b) for c, a, b in zip(clips, pca, embedding))
    np.savez_compressed(results / "features.npz", clip_ids=[c.name for c in clips], **matrices)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.savefig(figures / "embeddings.png", dpi=185)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
    for family, history in histories.items():
        ax.plot(np.arange(1, len(history) + 1), history, label=FEATURE_TITLES[family])
    ax.axvline(config["exaggeration_steps"], ls="--", color="0.5", lw=1)
    ax.set(xlabel="Шаг оптимизации", ylabel="KL-дивергенция")
    ax.legend()
    fig.savefig(figures / "optimization.png", dpi=185)
    plt.close(fig)
    with (results / "optimization.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["step", *histories])
        writer.writerows(zip(range(1, config["steps"] + 1), *histories.values()))
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
