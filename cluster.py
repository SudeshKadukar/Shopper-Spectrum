"""Customer segmentation using synthetic or user-provided tabular data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = ["income", "score"]


def sample_customers():
    """Generate reproducible synthetic income and spending scores."""
    rng = np.random.default_rng(17)
    centers = np.array([[30, 25], [58, 72], [88, 42]])
    values = centers[np.arange(36) % len(centers)] + rng.normal(0, [5, 7], (36, 2))
    values[:, 1] = np.clip(values[:, 1], 0, 100)
    return pd.DataFrame(values.round(1), columns=FEATURES)


def segment_customers(frame, clusters=3):
    """Return a labeled copy and cluster centers in original units."""
    if not isinstance(clusters, int) or clusters < 1 or len(frame) < clusters:
        raise ValueError("Cluster count must be between 1 and the number of rows.")
    if not set(FEATURES).issubset(frame.columns):
        raise ValueError("Input must contain income and score columns.")
    features = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Features must be finite and contain no missing values.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=clusters, n_init=10, random_state=42)
    labels = model.fit_predict(scaled)
    result = frame.copy()
    result["segment"] = labels + 1
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    centers.index = pd.Index(range(1, len(centers) + 1), name="segment")
    return result, centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="CSV with income and score columns")
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("customer_segments.csv"))
    args = parser.parse_args()
    if args.input and args.input.resolve() == args.output.resolve():
        parser.error("Output must be different from input.")
    frame = pd.read_csv(args.input) if args.input else sample_customers()
    try:
        result, centers = segment_customers(frame, args.clusters)
    except ValueError as exc:
        parser.error(str(exc))
    result.to_csv(args.output, index=False)
    print("Cluster centers:")
    print(centers.round(2).to_string())
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
