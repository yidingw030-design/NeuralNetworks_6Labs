"""Numeric, pickle-free snapshots of the fitted sklearn predictors."""
from pathlib import Path
import numpy as np
from scipy.special import softmax


def export_model(estimator, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if hasattr(estimator, "estimators_"):
        # Keep thresholds and leaf probabilities in float64. Internal class
        # distributions and training-only node statistics are not used at inference.
        trees = estimator.estimators_
        for start in range(0, len(trees), 10):
            arrays = {}
            for i, child in enumerate(trees[start:start+10]):
                t = child.tree_
                leaf = t.children_left == -1
                assert np.array_equal(t.children_left[~leaf], np.flatnonzero(~leaf)+1)
                assert np.max(t.feature) < 32767
                arrays[f"f{i}"] = t.feature.astype(np.int16)
                arrays[f"t{i}"] = t.threshold
                right = t.children_right.astype(np.int32)
                right[leaf] = -1 - np.arange(leaf.sum())
                arrays[f"r{i}"] = right
                arrays[f"v{i}"] = t.value[leaf, 0]
                arrays[f"d{i}"] = t.max_depth
            np.savez_compressed(path.with_name(f"{path.name}_trees_{start:03}.npz"), **arrays)
        np.savez_compressed(path.with_suffix(".npz"), classes=estimator.classes_, count=len(trees))
        return
    steps = estimator.named_steps
    scale = steps["standardscaler"]
    reg = estimator.steps[-1][1]
    values = dict(mean=scale.mean_, scale=scale.scale_, coef=reg.coef_, intercept=reg.intercept_)
    if hasattr(reg, "classes_"):
        values["classes"] = reg.classes_
    if "simpleimputer" in steps:
        values["impute"] = steps["simpleimputer"].statistics_
    if "pca" in steps:
        values.update(center=steps["pca"].mean_, components=steps["pca"].components_)
    np.savez_compressed(path.with_suffix(".npz"), **values)


def forest(path, x, count, nclasses):
    if not np.isfinite(x).all():
        raise ValueError("Missing or invalid facial landmarks")
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros((len(x), nclasses))
    for start in range(0, count, 10):
        with np.load(path.with_name(f"{path.stem}_trees_{start:03}.npz")) as part:
            for i in range(min(10, count-start)):
                feat, threshold, right, probs, depth = (part[f"{k}{i}"] for k in "ftrvd")
                node = np.zeros(len(x), dtype=np.int32)
                for _ in range(int(depth)):
                    rows = np.flatnonzero(feat[node] >= 0)
                    if not len(rows):
                        break
                    idx = node[rows]
                    left = x[rows, feat[idx]] <= threshold[idx]
                    node[rows] = np.where(left, idx+1, right[idx])
                if np.any(feat[node] >= 0):
                    raise ValueError("Corrupt tree")
                out += probs[-1-right[node]]
    return out/count


def predict(path, features):
    """Return (class probabilities, class IDs) or (continuous predictions, None)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        labels = z["classes"] if "classes" in z else None
        if "count" in z:
            return forest(path, features, int(z["count"]), len(labels)), labels
        x = np.array(features, copy=True)
        if "impute" in z:
            finite = np.isfinite(z["impute"])
            x = np.where(np.isnan(x), z["impute"].astype(x.dtype), x)
            if not finite.all():
                x = x[:, finite]
        x -= z["mean"]
        x /= z["scale"]
        if "components" in z:
            x = x @ z["components"].T
            x -= z["center"] @ z["components"].T
        y = x @ z["coef"].T + z["intercept"]
        return (softmax(y, axis=1), labels) if labels is not None else (y, None)

