"""Export numerical parameters from locally trained joblib models. Use only trusted local outputs."""
from pathlib import Path
import joblib
from portable import export_model


def main():
    root = Path(__file__).resolve().parents[1]
    for lab in ("Lab_02", "Lab_03"):
        for dataset in ("ravdess", "omg"):
            source = root/lab/"checkpoints" if dataset == "ravdess" else root/"OMG_retrain"/lab
            paths = sorted(source.glob("ravdess_*.joblib" if dataset == "ravdess" else "*.joblib"))
            if not paths:
                raise FileNotFoundError(source)
            for path in paths:
                name = path.stem.removeprefix("ravdess_").removesuffix("_classifier")
                export_model(joblib.load(path), root/"models"/dataset/lab/name)


if __name__ == "__main__":
    main()

