"""Small, dependency-light evaluation helpers shared by FeedRank trainers."""

from __future__ import annotations

from datetime import datetime, timezone
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

import numpy as np


TRAINING_SOURCE_GROUPS = {
    "synthetic": ("synthetic_seed", "synthetic_simulation"),
    "observed": ("observed",),
}


def interaction_sources(data_source: str) -> tuple[str, ...]:
    """Resolve one explicit training cohort; never silently mix unknown rows."""
    try:
        return TRAINING_SOURCE_GROUPS[data_source]
    except KeyError as exc:
        raise ValueError(f"Unsupported data_source: {data_source}") from exc


def source_counts(rows: Iterable[Any]) -> dict[str, int]:
    """Count interaction provenance for joined (interaction, ...) rows."""
    return dict(Counter(getattr(row[0], "source", "legacy_unknown") or "legacy_unknown"
                        for row in rows))


def _timestamp_value(value: Any) -> Any:
    if value is None:
        raise ValueError("missing timestamp")
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    return value


def _ordered_timestamp_groups(
    rows: Sequence[Any], timestamp_getter: Callable[[Any], Any] | None
) -> tuple[list[Any], list[list[Any]], str, list[Any]]:
    getter = timestamp_getter or (lambda row: getattr(row, "created_at", None))
    decorated = []
    try:
        for index, row in enumerate(rows):
            decorated.append((_timestamp_value(getter(row)), index, row))
        decorated.sort(key=lambda item: (item[0], item[1]))
    except (TypeError, ValueError, OverflowError):
        ordered = list(rows)
        return ordered, [[row] for row in ordered], "chronological_input_order_fallback", [None] * len(ordered)

    ordered: list[Any] = []
    groups: list[list[Any]] = []
    keys: list[Any] = []
    for timestamp, _, row in decorated:
        if not keys or timestamp != keys[-1]:
            keys.append(timestamp)
            groups.append([])
        groups[-1].append(row)
        ordered.append(row)
    return ordered, groups, "chronological_timestamp", keys


def chronological_split(
    rows: Sequence[Any],
    timestamp_getter: Callable[[Any], Any] | None = None,
    test_fraction: float = 0.2,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Return a deterministic chronological train/test split.

    A missing or unusable timestamp falls back to the input order. The fallback
    is intentional for old fixtures, but is reported in the split metadata.
    """
    if not rows:
        return [], [], {"strategy": "chronological", "n_train": 0, "n_test": 0}

    fraction = min(max(float(test_fraction), 0.05), 0.5)
    getter = timestamp_getter or (lambda row: getattr(row, "created_at", None))

    ordered, _, strategy, _ = _ordered_timestamp_groups(rows, getter)
    usable = strategy == "chronological_timestamp"

    split_at = min(max(int(round(len(ordered) * (1.0 - fraction))), 1), len(ordered) - 1)
    train, test = ordered[:split_at], ordered[split_at:]
    return train, test, {
        "strategy": strategy,
        "test_fraction": fraction,
        "n_train": len(train),
        "n_test": len(test),
        "train_start": _iso(getter(train[0])) if usable else None,
        "train_end": _iso(getter(train[-1])) if usable else None,
        "test_start": _iso(getter(test[0])) if usable else None,
        "test_end": _iso(getter(test[-1])) if usable else None,
    }


def chronological_train_validation_test_split(
    rows: Sequence[Any],
    timestamp_getter: Callable[[Any], Any] | None = None,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.2,
) -> tuple[list[Any], list[Any], list[Any], dict[str, Any]]:
    """Split by timestamp groups so equal-time events never cross boundaries."""
    if len(rows) < 3:
        return [], [], [], {"strategy": "chronological_insufficient_rows", "n_train": 0,
                            "n_validation": 0, "n_test": 0}
    validation_fraction = min(max(float(validation_fraction), 0.05), 0.4)
    test_fraction = min(max(float(test_fraction), 0.05), 0.5)
    if validation_fraction + test_fraction >= 0.8:
        raise ValueError("validation_fraction + test_fraction must be below 0.8")

    ordered, groups, strategy, keys = _ordered_timestamp_groups(rows, timestamp_getter)
    if len(groups) < 3:
        return [], [], [], {"strategy": "chronological_insufficient_time_groups",
                            "n_train": 0, "n_validation": 0, "n_test": 0,
                            "n_time_groups": len(groups)}

    cumulative = np.cumsum([len(group) for group in groups]).tolist()
    n = len(ordered)
    train_target = n * (1.0 - validation_fraction - test_fraction)
    train_end = min(range(1, len(groups) - 1), key=lambda i: abs(cumulative[i - 1] - train_target))
    validation_target = n * (1.0 - test_fraction)
    validation_end = min(range(train_end + 1, len(groups)),
                         key=lambda i: abs(cumulative[i - 1] - validation_target))

    train = [row for group in groups[:train_end] for row in group]
    validation = [row for group in groups[train_end:validation_end] for row in group]
    test = [row for group in groups[validation_end:] for row in group]
    getter = timestamp_getter or (lambda row: getattr(row, "created_at", None))
    return train, validation, test, {
        "strategy": strategy,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "n_train": len(train),
        "n_validation": len(validation),
        "n_test": len(test),
        "n_time_groups": len(groups),
        "train_start": _iso(getter(train[0])),
        "train_end": _iso(getter(train[-1])),
        "validation_start": _iso(getter(validation[0])),
        "validation_end": _iso(getter(validation[-1])),
        "test_start": _iso(getter(test[0])),
        "test_end": _iso(getter(test[-1])),
    }


def replay_event_features(
    rows: Sequence[Any],
    state: Any,
    feature_builder: Callable[[Sequence[Any], Any], Sequence[Any]],
    outcome_updater: Callable[[Any, Any], None],
    timestamp_getter: Callable[[Any], Any] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Build pre-outcome features, then apply outcomes one timestamp batch later.

    All rows with the same timestamp observe identical prior state; their outcomes
    are applied only after the complete batch has been featurized.
    """
    ordered, groups, _, _ = _ordered_timestamp_groups(rows, timestamp_getter)
    features: list[Any] = []
    for group in groups:
        batch_features = list(feature_builder(group, state))
        if len(batch_features) != len(group):
            raise ValueError("feature_builder must return one feature row per event")
        features.extend(batch_features)
        for row in group:
            outcome_updater(row, state)
    return ordered, features


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def binary_metrics(y_true: Iterable[int], y_score: Iterable[float]) -> dict[str, float]:
    """Compute honest binary metrics, returning neutral values for one-class data."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(y_score), dtype=float)
    if len(y) == 0:
        return {"auc": 0.5, "pr_auc": 0.0, "brier": 0.0}
    if len(np.unique(y)) < 2:
        return {"auc": 0.5, "pr_auc": float(y.mean()), "brier": float(brier_score_loss(y, p))}
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def grouped_ranking_metrics(
    labels: Iterable[int],
    scores: Iterable[float],
    groups: Iterable[Any],
    k: int = 10,
) -> dict[str, float]:
    """Compute NDCG, MAP, and recall over user/item groups."""
    grouped: dict[Any, list[tuple[float, int]]] = {}
    for label, score, group in zip(labels, scores, groups):
        grouped.setdefault(group, []).append((float(score), int(label)))

    ndcgs: list[float] = []
    maps: list[float] = []
    recalls: list[float] = []
    for values in grouped.values():
        ranked = sorted(values, key=lambda item: item[0], reverse=True)[:k]
        positives = sum(label for _, label in values)
        if positives == 0:
            continue
        dcg = sum(label / np.log2(index + 2) for index, (_, label) in enumerate(ranked))
        ideal = sorted((label for _, label in values), reverse=True)[:k]
        idcg = sum(label / np.log2(index + 2) for index, label in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg else 0.0)

        hits = 0
        precision_sum = 0.0
        for index, (_, label) in enumerate(ranked, start=1):
            if label:
                hits += 1
                precision_sum += hits / index
        maps.append(precision_sum / positives)
        recalls.append(sum(label for _, label in ranked) / positives)

    if not ndcgs:
        return {f"ndcg_at_{k}": 0.0, f"map_at_{k}": 0.0, f"recall_at_{k}": 0.0}
    return {
        f"ndcg_at_{k}": float(np.mean(ndcgs)),
        f"map_at_{k}": float(np.mean(maps)),
        f"recall_at_{k}": float(np.mean(recalls)),
    }
