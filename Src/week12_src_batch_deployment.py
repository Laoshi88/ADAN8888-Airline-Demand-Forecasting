"""Package the retained Week 10 model and score pre-engineered, unlabeled batches."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "Models/week10/week10_selected_enhanced_mlp_bundle.joblib"
SOURCE_SHA = "ad730e6241cb079ece28a3d3edbcbc73730c7250bc11d2669567f45bcc79f56b"
PACKAGE = ROOT / "Models/week12/week12_model.pkl"
MANIFEST = PACKAGE.with_name("week12_manifest.json")
INPUT = ROOT / "Data/processed/week12/week12_replay_inputs.csv"
OUTPUT = ROOT / "Reports/week12/tables/week12_replay_predictions.csv"
KEY = ["UniqueCarrier", "Origin", "Dest", "TargetPeriod"]
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
            "nbformat", "nbconvert", "ipykernel"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        tmp.write(data)
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def environment():
    return {"OS": platform.platform(), "Python": platform.python_version(),
            "packages": {p: version(p) for p in PACKAGES}}


def package():
    """Serialize the complete trusted bundle, including fitted preprocessing state."""
    if version("scikit-learn") != "1.9.0":
        raise RuntimeError("Use the original scikit-learn release, 1.9.0.")
    if digest(ORIGINAL.read_bytes()) != SOURCE_SHA:
        raise ValueError("Week 10 artifact differs from the audited source.")
    bundle = joblib.load(ORIGINAL)
    payload = pickle.dumps(bundle, protocol=5)
    manifest = {"model": "MLP_B_temporal", "source_sha256": SOURCE_SHA,
                "pickle_sha256": digest(payload), "features": bundle["feature_order"],
                "environment": environment(), "protocol": 5}
    atomic_write(PACKAGE, payload)
    atomic_write(MANIFEST, json.dumps(manifest, indent=2).encode())
    return bundle


def load_package():
    # Use only the project-controlled pickle and manifest in a trusted checkout.
    manifest = json.loads(MANIFEST.read_text())
    payload = PACKAGE.read_bytes()
    if digest(payload) != manifest["pickle_sha256"]:
        raise ValueError("Package digest mismatch.")
    if version("scikit-learn") != manifest["environment"]["packages"]["scikit-learn"]:
        raise RuntimeError("Estimator runtime differs from export.")
    return pickle.loads(payload)


def predict(bundle, frame):
    columns = list(bundle["feature_order"])
    if set(frame.columns) != set(KEY + columns) or not frame.columns.is_unique:
        raise ValueError("Expected four keys and exactly the 16 model features.")
    if frame.empty or frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Empty batch, missing key, or duplicate forecast key.")
    months = pd.to_datetime(frame["TargetPeriod"], format="%Y-%m-%d", errors="raise")
    if not months.dt.is_month_start.all():
        raise ValueError("TargetPeriod must be a month start.")
    x = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Inputs must be finite after frozen preprocessing.")
    for col in columns:
        if col.endswith("Missing") and not frame[col].isin([0, 1]).all():
            raise ValueError(f"Invalid missing-history flag: {col}")
    y = np.maximum(0, bundle["model"].predict(x))
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite forecast.")
    return frame[KEY].assign(ForecastPassengers=y)


def score_file(source, destination):
    frame = pd.read_csv(source, dtype={key: str for key in KEY})
    result = predict(load_package(), frame)
    atomic_write(destination, result.to_csv(index=False).encode())
    return result


def replay():
    original = package()
    # Week 11 provides five historical cases with independent saved predictions.
    cases = pd.read_csv(ROOT / "Data/processed/week11/five_random_test_rows.csv")
    features = cases[KEY + list(original["feature_order"])]
    atomic_write(INPUT, features.to_csv(index=False).encode())
    predictions = score_file(INPUT, OUTPUT)
    reference = pd.read_csv(ROOT / "Reports/week11/tables/cases.csv")
    reference = reference.assign(UniqueCarrier=reference.Carrier,
                                 Origin=reference.Route.str.split("–").str[0],
                                 Dest=reference.Route.str.split("–").str[1],
                                 TargetPeriod=reference.Month + "-01")
    joined = predictions.merge(reference[KEY + ["Forecast"]], on=KEY, validate="one_to_one")
    assert len(joined) == len(reference) == len(features) == 5
    np.testing.assert_allclose(joined.ForecastPassengers, joined.Forecast, rtol=0, atol=1e-7)
    return joined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Specify both --input and --output for batch scoring.")
    if args.input and args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path.")
    print((score_file(args.input, args.output) if args.input else replay()).to_string(index=False))
