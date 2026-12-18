import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def classification_metrics(target, prediction, labels, names):
    report = classification_report(
        target, prediction, labels=labels, target_names=names, output_dict=True, zero_division=0,
    )
    return {
        "n": len(target), "accuracy": float(np.mean(np.asarray(target) == prediction)),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "by_class": {name: report[name] for name in names},
        "confusion": confusion_matrix(target, prediction, labels=labels).tolist(),
    }


def regression_metrics(target, prediction):
    metrics = {}
    for i, name in enumerate(("arousal", "valence")):
        a = np.asarray(target[:, i], dtype=np.float64)
        b = np.asarray(prediction[:, i], dtype=np.float64)
        delta = b - a
        covariance = np.mean((a - a.mean()) * (b - b.mean()))
        denominator = a.var() + b.var() + (a.mean() - b.mean()) ** 2
        excess = abs(delta)[abs(delta) > .1] - .1
        metrics[name] = {
            "n": len(a), "mse": float(np.mean(delta ** 2)), "mae": float(np.mean(abs(delta))),
            "pearson": float(pearsonr(a, b).statistic) if a.std() and b.std() else None,
            "ccc": float(2 * covariance / denominator) if denominator > 0 else None,
            "within_0_1": float(np.mean(abs(delta) < .1)),
            "excess_over_0_1_mean": float(excess.mean()) if len(excess) else None,
            "excess_over_0_1_std": float(excess.std(ddof=1)) if len(excess) > 1 else None,
        }
    return metrics


def plot_confusion(path, title, data, names):
    matrix = np.asarray(data["confusion"])
    normalized = matrix / np.maximum(1, matrix.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if normalized[i, j] > .58 else "#172245", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(title=title, xlabel="Предсказанные классы", ylabel="Истинные классы")
    fig.colorbar(image, ax=ax, label="Доля внутри истинного класса", shrink=.75)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_regression(path, target, prediction, title):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), constrained_layout=True)
    for axis, name, x, y in zip(axes, ("Активация", "Валентность"), target.T, prediction.T):
        lower = min(x.min(), y.min())
        upper = max(x.max(), y.max())
        axis.scatter(x, y, s=9, alpha=.28)
        axis.plot([lower, upper], [lower, upper], "--", color="0.5", lw=1)
        axis.set(title=name, xlabel="Разметка", ylabel="Предсказание")
        axis.grid(alpha=.15)
    fig.suptitle(title)
    fig.savefig(path, dpi=170)
    plt.close(fig)
