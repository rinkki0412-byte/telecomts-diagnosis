"""Initial feature and decision-tree pipeline; synthetic smoke demo only.

Input windows use shape (N, T, K). A future MindTS adapter must supply
observed and reconstructed windows in identical, training-fitted scale.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier


def build_features(raw, observed, reconstructed, kpis, mode="per_kpi"):
    """Return window-level features and corresponding names."""
    raw, observed, reconstructed = (
        np.asarray(x, dtype=float) for x in (raw, observed, reconstructed)
    )
    if raw.ndim != 3 or raw.shape[1] < 2:
        raise ValueError("Expected (samples, time >= 2, indicators)")
    if observed.shape != raw.shape or reconstructed.shape != raw.shape:
        raise ValueError("Window and reconstruction shapes must match")
    if raw.shape[2] != len(kpis):
        raise ValueError("KPI names must match the indicator axis")
    if not all(np.isfinite(x).all() for x in (raw, observed, reconstructed)):
        raise ValueError("Handle missing or non-finite values before extraction")
    columns, names = [], []
    for index, name in enumerate(kpis):
        values = raw[:, :, index]
        for stat, vector in (
            ("mean", values.mean(axis=1)),
            ("std", values.std(axis=1)),
            ("min", values.min(axis=1)),
            ("max", values.max(axis=1)),
            ("mean_abs_delta", np.abs(np.diff(values, axis=1)).mean(axis=1)),
        ):
            columns.append(vector)
            names.append(f"{name}.{stat}")
    error = np.square(observed - reconstructed)
    if mode == "global":
        by_time = error.mean(axis=2)
        columns.extend([by_time.mean(axis=1), np.quantile(by_time, .95, axis=1)])
        names.extend(["global.error_mean", "global.error_p95"])
    elif mode == "per_kpi":
        for index, name in enumerate(kpis):
            channel = error[:, :, index]
            columns.extend([channel.mean(axis=1), np.quantile(channel, .95, axis=1)])
            names.extend([f"{name}.error_mean", f"{name}.error_p95"])
    elif mode != "raw":
        raise ValueError(f"Unknown feature mode: {mode}")
    return np.column_stack(columns), names


def sample_explanation(tree, row, feature_names):
    """Report the decision path for a single feature vector."""
    row = np.asarray(row, dtype=float).reshape(1, -1)
    nodes = tree.decision_path(row).indices
    rules = []
    for node in nodes:
        feature = tree.tree_.feature[node]
        if feature < 0:
            continue
        threshold = tree.tree_.threshold[node]
        value = row[0, feature]
        relation = "<=" if value <= threshold else ">"
        rules.append(f"{feature_names[feature]}: {value:.4f} {relation} {threshold:.4f}")
    return tree.predict(row)[0], rules


def grouped_split(groups, rng=42):
    """Source-disjoint train/validation/test indices."""
    groups = np.asarray(groups)
    outer = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=rng)
    train_val, test = next(outer.split(groups, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=rng)
    train_rel, val_rel = next(inner.split(train_val, groups=groups[train_val]))
    return train_val[train_rel], train_val[val_rel], test


def synthetic_demo():
    print("SYNTHETIC DEMO: not TelecomTS or a MindTS evaluation")
    rng = np.random.default_rng(42)
    kpis = ["RSRP", "UL_MCS", "UL_BLER"]
    # Each source contains two artificial observations of each class.
    labels = np.tile(np.repeat(["interference_demo", "congestion_demo"], 2), 30)
    groups = np.repeat(np.arange(30), 4)
    normal_center = np.array([-80., 15., .025])
    normal_scale = np.array([2., 1.2, .008])
    windows = rng.normal(normal_center, normal_scale, size=(len(labels), 128, 3))
    windows[labels == "interference_demo", 40:88, 0] -= 10
    windows[labels == "congestion_demo", 40:88, 2] += .08
    train, val, test = grouped_split(groups)
    # Independent artificial normal windows from training sources only.
    normal = rng.normal(normal_center, normal_scale, size=(len(train), 128, 3))
    center = np.median(normal, axis=(0, 1))
    scale = np.maximum(normal.std(axis=(0, 1)), 1e-8)
    observed = (windows - center) / scale
    # Median reconstruction is a demonstration stand-in for future MindTS output.
    reconstructed = np.zeros_like(observed)
    for mode in ("raw", "global", "per_kpi"):
        features, names = build_features(windows, observed, reconstructed, kpis, mode)
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=42)
        tree.fit(features[train], labels[train])
        val_pred = tree.predict(features[val])
        pred = tree.predict(features[test])
        print(f"\n{mode} | validation macro-F1={f1_score(labels[val], val_pred, average='macro'):.3f}")
        print(classification_report(labels[test], pred, zero_division=0))
        print("Confusion matrix:", confusion_matrix(labels[test], pred).tolist())
        label, rules = sample_explanation(tree, features[test[0]], names)
        print("Example diagnosis:", label, "|", " AND ".join(rules))


if __name__ == "__main__":
    synthetic_demo()

