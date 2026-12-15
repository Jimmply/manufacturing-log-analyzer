"""
Classical ML baseline for failure-mode classification.

Before trusting an LLM's classification accuracy, compare it with a plain
model trained on the same failure windows. This module turns each failure
window into a row of numeric features (per-sensor mean/min/max and the
largest anomaly Z-score from the rolling baseline) and fits a random forest
to predict the window's failure category.

By default the features use sensor data only, and operator notes are never
used. Pass `use_error_codes=True` to add error code families. In the default
(realistic) synthetic data codes are shared between failure types, often
generic (E-1xx) or missing, so they help without giving the answer away. In
the legacy data each family maps to exactly one category (E-2xx is always
THERMAL), so a model that sees codes there is a lookup table.

Needs scikit-learn (`pip install scikit-learn`).
"""

from collections import Counter

import numpy as np
import pandas as pd

from .parser import SENSOR_COLS

CATEGORIES = ["THERMAL", "OPTICAL", "PNEUMATIC", "MECHANICAL", "MATERIAL", "ELECTRICAL"]


def _window_categories(window: dict) -> list[str]:
    """Ground-truth categories of a window (raw or prepared), blanks removed."""
    if "failure_categories" in window:
        cats = window["failure_categories"]
    else:
        cats = window.get("ground_truth_categories", [])
    return [c for c in cats if c]


def window_label(window: dict) -> str | None:
    """
    Training label for a window: its most common failure category among
    the events, or None if the window has no label. Ties go to the category
    seen first.
    """
    entries = window.get("entries", [])
    cats = [e.get("failure_category", "") for e in entries]
    cats = [c for c in cats if isinstance(c, str) and c]
    if not cats:
        known = _window_categories(window)
        return known[0] if known else None
    return Counter(cats).most_common(1)[0][0]


def window_features(window: dict, use_error_codes: bool = False) -> dict:
    """
    Numeric features for one failure window from get_failure_windows().

    Per sensor: mean, min and max over the window's events, plus the largest
    absolute Z-score (needs flag_anomalies(); NaN if it wasn't run). Also the
    event count and duration. With `use_error_codes`, adds one 0/1 column per
    error code family (the digit after "E-", 1 to 7).
    """
    entries = window["entries"]
    feats = {
        "event_count": float(window.get("event_count", len(entries))),
        "duration_minutes": float(window.get("duration_minutes", 0.0)),
    }
    for col in SENSOR_COLS:
        values = np.array([_num(e.get(col)) for e in entries], dtype=float)
        zs = np.array([_num(e.get(f"{col}_zscore")) for e in entries], dtype=float)
        has_values = not np.all(np.isnan(values))
        feats[f"{col}_mean"] = float(np.nanmean(values)) if has_values else np.nan
        feats[f"{col}_min"] = float(np.nanmin(values)) if has_values else np.nan
        feats[f"{col}_max"] = float(np.nanmax(values)) if has_values else np.nan
        feats[f"{col}_max_z"] = float(np.nanmax(np.abs(zs))) if not np.all(np.isnan(zs)) else np.nan
    if use_error_codes:
        families = {_code_family(e.get("error_code", "")) for e in entries}
        for digit in "1234567":
            feats[f"code_E{digit}xx"] = float(digit in families)
    return feats


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _code_family(code) -> str:
    """'E-201' -> '2'. Anything else -> ''."""
    if isinstance(code, str) and code.upper().startswith("E-") and len(code) > 2:
        return code[2]
    return ""


def build_dataset(
    windows: list[dict],
    use_error_codes: bool = False,
) -> tuple[pd.DataFrame, list[str | None], list[list[str]]]:
    """
    Feature matrix, training labels and full label sets for a list of windows.

    Unlabeled windows are kept (label None) so the rows stay aligned with
    `windows`; filter them before training.
    """
    rows = [window_features(w, use_error_codes) for w in windows]
    X = pd.DataFrame(rows)
    labels = [window_label(w) for w in windows]
    truth = [_window_categories(w) for w in windows]
    return X, labels, truth


def make_model(random_state: int = 0):
    """Median imputation + random forest. Small, robust, no scaling needed."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "The ML baseline needs scikit-learn. Install it with: pip install scikit-learn"
        ) from e
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
        ),
    )


def score_predictions(predictions: list[str], truth: list[list[str]]) -> dict:
    """
    Score predictions the same way evaluate_diagnoses() scores the LLM:
    a prediction is correct when it is one of the window's categories.
    """
    correct = 0
    confusion: Counter = Counter()
    per_class: dict[str, list[int]] = {}
    for pred, cats in zip(predictions, truth):
        hit = pred in cats
        correct += hit
        actual = pred if hit else cats[0]
        confusion[f"{actual} -> {pred}"] += 1
        stats = per_class.setdefault(actual, [0, 0])
        stats[0] += hit
        stats[1] += 1
    scored = len(predictions)
    return {
        "scored": scored,
        "correct": correct,
        "accuracy": (correct / scored) if scored else None,
        "per_class_recall": {k: v[0] / v[1] for k, v in sorted(per_class.items())},
        "confusion": dict(confusion),
    }


def evaluate_baseline(
    windows: list[dict],
    test_fraction: float = 0.3,
    use_error_codes: bool = False,
    random_state: int = 0,
    top_features: int = 8,
) -> dict:
    """
    Train on the earlier windows and test on the later ones (chronological
    split, so the model never learns from the future).

    Returns accuracy on the test windows, a majority-class reference score,
    per-class recall, a confusion count and the most important features.
    Raises ValueError if there are too few labeled windows to split.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")

    labeled = [w for w in windows if window_label(w)]
    labeled.sort(key=lambda w: w["start"])
    n_test = round(len(labeled) * test_fraction)
    n_train = len(labeled) - n_test
    if n_train < 10 or n_test < 1:
        raise ValueError(
            f"Need at least 10 labeled windows to train and 1 to test; "
            f"got {len(labeled)} labeled window(s)."
        )

    X, y, truth = build_dataset(labeled, use_error_codes)
    X_train, y_train = X.iloc[:n_train], y[:n_train]
    X_test, truth_test = X.iloc[n_train:], truth[n_train:]

    model = make_model(random_state).fit(X_train, y_train)
    predictions = list(model.predict(X_test))
    result = score_predictions(predictions, truth_test)

    majority = Counter(y_train).most_common(1)[0][0]
    reference = score_predictions([majority] * len(truth_test), truth_test)

    forest = model[-1]
    importances = sorted(
        zip(X.columns, forest.feature_importances_), key=lambda kv: -kv[1]
    )[:top_features]

    result.update({
        "train_windows": n_train,
        "test_windows": n_test,
        "mixed_windows": sum(len(set(t)) > 1 for t in truth),
        "majority_class": majority,
        "majority_accuracy": reference["accuracy"],
        "use_error_codes": use_error_codes,
        "top_features": [(name, round(float(imp), 3)) for name, imp in importances],
    })
    return result


def predict_windows(
    train_windows: list[dict],
    target_windows: list[dict],
    use_error_codes: bool = False,
    random_state: int = 0,
) -> list[str] | None:
    """
    Fit on `train_windows` (labeled ones only) and predict a category for each
    of `target_windows`. Returns None if there are fewer than 10 labeled
    training windows.

    `target_windows` must carry their raw `entries` (with sensor columns), as
    the windows from get_failure_windows() do.
    """
    train = [w for w in train_windows if window_label(w)]
    if len(train) < 10 or not target_windows:
        return None
    X_train, y_train, _ = build_dataset(train, use_error_codes)
    X_target, _, _ = build_dataset(target_windows, use_error_codes)
    X_target = X_target.reindex(columns=X_train.columns)
    model = make_model(random_state).fit(X_train, y_train)
    return list(model.predict(X_target))


def compare_with_llm(
    llm_windows: list[dict],
    other_windows: list[dict],
    diagnoses: list | None = None,
    use_error_codes: bool = False,
    random_state: int = 0,
) -> dict | None:
    """
    Score the baseline on the exact windows the LLM analyzed, so the two
    accuracies are comparable.

    `llm_windows` are the raw windows sent to the LLM (same order as
    `diagnoses`); the model trains on `other_windows`. Windows without a label,
    and windows whose LLM analysis failed, are skipped, as in
    evaluate_diagnoses(). Returns None if the baseline can't be trained or no
    window can be scored.
    """
    predictions = predict_windows(other_windows, llm_windows, use_error_codes, random_state)
    if predictions is None:
        return None
    preds, truth = [], []
    for i, (pred, window) in enumerate(zip(predictions, llm_windows)):
        cats = _window_categories(window)
        if not cats:
            continue
        if diagnoses is not None and i < len(diagnoses) and getattr(diagnoses[i], "failed", False):
            continue
        preds.append(pred)
        truth.append(cats)
    if not preds:
        return None
    result = score_predictions(preds, truth)
    result["train_windows"] = sum(1 for w in other_windows if window_label(w))
    result["use_error_codes"] = use_error_codes
    return result
