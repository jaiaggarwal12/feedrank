"""Offline ranking checks on explicit, time-stamped impression slates.

The default fixture is hand-authored synthetic data. Its results validate the
evaluator mechanics only; they are not evidence of product quality or lift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.ranking_service import CATEGORIES, EMACircadianClock


DEFAULT_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "offline_ranking_fixture.json"
FEEDRANK_POLICY = "feedrank_cold_start_fallback"
POLICIES = (FEEDRANK_POLICY, "popularity", "recency")


def parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("timestamp must be an ISO-8601 string")
    if result.tzinfo is not None:
        result = result.astimezone(timezone.utc).replace(tzinfo=None)
    return result


def _time_groups(impressions: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(impressions, key=lambda row: (row["_time"], row["impression_id"]))
    groups: list[list[dict[str, Any]]] = []
    for row in ordered:
        if not groups or row["_time"] != groups[-1][0]["_time"]:
            groups.append([])
        groups[-1].append(row)
    return groups


def _prepare_dataset(dataset: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a JSON object")
    raw_items = dataset.get("items", [])
    raw_impressions = dataset.get("impressions", [])
    if not isinstance(raw_items, list) or not isinstance(raw_impressions, list):
        raise ValueError("items and impressions must be lists")

    items: dict[str, dict[str, Any]] = {}
    for raw in raw_items:
        item_id = str(raw.get("item_id", ""))
        if not item_id or item_id in items:
            raise ValueError(f"missing or duplicate catalog item_id: {item_id!r}")
        category = str(raw.get("category", ""))
        if category not in CATEGORIES:
            raise ValueError(f"unsupported FeedRank category for item {item_id}: {category!r}")
        created = raw.get("created_at")
        items[item_id] = {
            "item_id": item_id,
            "category": category,
            "created_at": parse_timestamp(created) if created else None,
        }

    impressions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicate_candidates_dropped = 0
    for raw in raw_impressions:
        impression_id = str(raw.get("impression_id", ""))
        if not impression_id or impression_id in seen_ids:
            raise ValueError(f"missing or duplicate impression_id: {impression_id!r}")
        seen_ids.add(impression_id)
        timestamp = parse_timestamp(raw.get("timestamp"))
        hour = int(raw.get("hour", timestamp.hour))
        if not 0 <= hour <= 23:
            raise ValueError(f"hour must be in 0..23 for impression {impression_id}")
        candidates: list[dict[str, Any]] = []
        candidate_labels: dict[str, bool] = {}
        for candidate in raw.get("candidates", []):
            item_id = str(candidate.get("item_id", ""))
            if item_id not in items:
                raise ValueError(f"unknown item {item_id!r} in impression {impression_id}")
            clicked = candidate.get("clicked")
            if not isinstance(clicked, bool):
                raise ValueError(f"clicked must be boolean for item {item_id} in {impression_id}")
            if item_id in candidate_labels:
                if candidate_labels[item_id] != clicked:
                    raise ValueError(f"conflicting duplicate candidate labels for item {item_id} in {impression_id}")
                duplicate_candidates_dropped += 1
                continue
            candidate_labels[item_id] = clicked
            created_at = items[item_id]["created_at"]
            if created_at and created_at > timestamp:
                raise ValueError(f"item {item_id} appears before its created_at timestamp")
            candidates.append({"item_id": item_id, "clicked": clicked})
        user_id = str(raw.get("user_id", ""))
        if not user_id:
            raise ValueError(f"missing user_id for impression {impression_id}")
        impressions.append({
            "impression_id": impression_id,
            "user_id": user_id,
            "timestamp": raw["timestamp"],
            "_time": timestamp,
            "hour": hour,
            "candidates": candidates,
        })
    return items, impressions, duplicate_candidates_dropped


def _chronological_holdout(
    impressions: list[dict[str, Any]], test_fraction: float
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    groups = _time_groups(impressions)
    if not groups:
        return [], {"strategy": "empty_dataset", "n_train": 0, "n_test": 0, "n_time_groups": 0}
    if len(groups) < 2:
        return groups, {"strategy": "insufficient_distinct_timestamps", "n_train": 0,
                        "n_test": len(impressions), "n_time_groups": len(groups)}
    fraction = float(test_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    cumulative = []
    total = 0
    for group in groups:
        total += len(group)
        cumulative.append(total)
    target = len(impressions) * (1.0 - fraction)
    cut = min(range(1, len(groups)), key=lambda index: abs(cumulative[index - 1] - target))
    train = [row for group in groups[:cut] for row in group]
    test = [row for group in groups[cut:] for row in group]
    return [groups[:cut], groups[cut:]], {
        "strategy": "chronological_timestamp_groups",
        "test_fraction_requested": fraction,
        "test_fraction_observed": len(test) / len(impressions),
        "n_train": len(train),
        "n_test": len(test),
        "n_time_groups": len(groups),
        "train_end": train[-1]["timestamp"],
        "test_start": test[0]["timestamp"],
    }


def _tie_key(seed: int, impression_id: str, item_id: str) -> bytes:
    payload = f"{seed}:{impression_id}:{item_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def _rank(
    impression: dict[str, Any],
    candidates: list[dict[str, Any]],
    score_fn,
    seed: int,
) -> list[str]:
    scored = [(score_fn(candidate), _tie_key(seed, impression["impression_id"], candidate["item_id"]),
               candidate["item_id"]) for candidate in candidates]
    return [item_id for _, _, item_id in sorted(scored, key=lambda row: (-row[0], row[1], row[2]))]


def _empty_policy_metrics(ks: tuple[int, ...]) -> dict[str, Any]:
    return {f"{metric}@{k}": None for k in ks for metric in ("recall", "ndcg", "catalog_coverage")}


def _policy_metrics(
    rankings: list[tuple[dict[str, Any], list[str]]],
    items: dict[str, dict[str, Any]],
    ks: tuple[int, ...],
) -> dict[str, Any]:
    eligible_catalog: set[str] = set()
    for impression, _ in rankings:
        eligible_catalog.update(
            item_id for item_id, item in items.items()
            if item["created_at"] is None or item["created_at"] <= impression["_time"]
        )
    catalog_size = len(eligible_catalog)
    result: dict[str, Any] = {
        "test_impressions": len(rankings),
        "positive_slates": sum(any(candidate["clicked"] for candidate in row["candidates"])
                                for row, _ in rankings),
        "clicked_candidates": sum(candidate["clicked"] for row, _ in rankings
                                   for candidate in row["candidates"]),
        "catalog_size": catalog_size,
        "catalog_denominator": "union of items available by each evaluated impression time",
    }
    for k in ks:
        hits = 0
        clicks = 0
        ndcg_values = []
        recommended_ids: set[str] = set()
        ages_days: list[float] = []
        total_recommendations = 0
        for impression, ranked_ids in rankings:
            labels = {candidate["item_id"]: int(candidate["clicked"])
                      for candidate in impression["candidates"]}
            top_ids = ranked_ids[:k]
            top_labels = [labels[item_id] for item_id in top_ids]
            slate_clicks = sum(labels.values())
            slate_hits = sum(top_labels)
            hits += slate_hits
            clicks += slate_clicks
            if slate_clicks:
                dcg = sum(label / math.log2(index + 2) for index, label in enumerate(top_labels))
                ideal_hits = min(slate_clicks, k)
                idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
                ndcg_values.append(dcg / idcg if idcg else 0.0)
            recommended_ids.update(top_ids)
            total_recommendations += len(top_ids)
            for item_id in top_ids:
                created_at = items[item_id]["created_at"]
                if created_at is not None:
                    ages_days.append((impression["_time"] - created_at).total_seconds() / 86400.0)
        result[f"recall@{k}"] = round(hits / clicks, 6) if clicks else None
        result[f"ndcg@{k}"] = round(sum(ndcg_values) / len(ndcg_values), 6) if ndcg_values else None
        result[f"catalog_coverage@{k}"] = round(len(recommended_ids & eligible_catalog) / catalog_size, 6) if catalog_size else None
        result[f"unique_recommended_items@{k}"] = len(recommended_ids)
        result[f"freshness_item_age_mean_days@{k}"] = round(sum(ages_days) / len(ages_days), 4) if ages_days else None
        result[f"freshness_within_7d@{k}"] = round(sum(age <= 7.0 for age in ages_days) / len(ages_days), 6) if ages_days else None
        result[f"freshness_timestamp_coverage@{k}"] = round(len(ages_days) / total_recommendations, 6) if total_recommendations else 0.0
    return result


def evaluate_dataset(
    dataset: dict[str, Any],
    *,
    test_fraction: float = 0.25,
    ks: tuple[int, ...] = (1, 3, 5),
    seed: int = 42,
    include_rankings: bool = False,
) -> dict[str, Any]:
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")
    ks = tuple(sorted(set(ks)))
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a JSON object")
    items, impressions, duplicate_drops = _prepare_dataset(dataset)
    source = str(dataset.get("cohort_source", "")).strip()
    if not source:
        raise ValueError("cohort_source is required; label generated, observed, or imported data explicitly")
    total_candidates = sum(len(row["candidates"]) for row in impressions)
    total_clicks = sum(candidate["clicked"] for row in impressions for candidate in row["candidates"])
    source_counts = {source: {
        "impressions": len(impressions),
        "unique_users": len({row["user_id"] for row in impressions}),
        "candidate_exposures": total_candidates,
        "clicked_candidates": total_clicks,
    }}

    groups, split = _chronological_holdout(impressions, test_fraction)
    result: dict[str, Any] = {
        "dataset_id": dataset.get("dataset_id", "unnamed"),
        "cohort_source": source,
        "data_notice": dataset.get("data_notice", "Results describe only this supplied cohort."),
        "claim_limit": "Offline logged-slate metrics are descriptive predictions, not causal lift or production impact.",
        "seed": int(seed),
        "tie_break": "sha256(seed, impression_id, item_id), shared across policies",
        "evaluation_mode": "prequential; score each timestamp batch before applying that batch's outcomes",
        "split": split,
        "source_counts": source_counts,
        "duplicate_candidates_dropped": duplicate_drops,
        "recency_signal": "catalog_created_at when present; otherwise last prior candidate exposure",
        "freshness_definition": "mean item age and fraction no older than 7 days, using catalog created_at only",
        "policies": {},
    }
    if split["strategy"] == "empty_dataset":
        result["status"] = "empty_dataset"
        return result
    if split["strategy"] == "insufficient_distinct_timestamps":
        result["status"] = "insufficient_distinct_timestamps"
        return result

    train_groups, test_groups = groups
    feedrank_clock = EMACircadianClock()
    item_exposures: Counter[str] = Counter()
    item_clicks: Counter[str] = Counter()
    global_exposures = 0
    global_clicks = 0
    last_exposed: dict[str, datetime] = {}
    policy_rankings: dict[str, list[tuple[dict[str, Any], list[str]]]] = {name: [] for name in POLICIES}

    def feedrank_score(row: dict[str, Any], candidate: dict[str, Any]) -> float:
        return feedrank_clock.affinity(row["user_id"], row["hour"], items[candidate["item_id"]]["category"])

    def popularity_score(candidate: dict[str, Any]) -> float:
        item_id = candidate["item_id"]
        prior_rate = global_clicks / global_exposures if global_exposures else 0.0
        smoothing = 2.0
        return (item_clicks[item_id] + smoothing * prior_rate) / (item_exposures[item_id] + smoothing)

    def recency_score(row: dict[str, Any], candidate: dict[str, Any]) -> float:
        item = items[candidate["item_id"]]
        if item["created_at"] is not None:
            return -(row["_time"] - item["created_at"]).total_seconds()
        prior_exposure = last_exposed.get(candidate["item_id"])
        return 1.0e300 if prior_exposure is None else -(row["_time"] - prior_exposure).total_seconds()

    def score_group(group: list[dict[str, Any]], evaluate: bool) -> None:
        nonlocal global_exposures, global_clicks
        # All policies see the exact same pre-event history within this timestamp.
        if evaluate:
            for row in group:
                scores = {
                    FEEDRANK_POLICY: lambda candidate, row=row: feedrank_score(row, candidate),
                    "popularity": popularity_score,
                    "recency": lambda candidate, row=row: recency_score(row, candidate),
                }
                for policy, score_fn in scores.items():
                    ranked = _rank(row, row["candidates"], score_fn, seed)
                    policy_rankings[policy].append((row, ranked))
        # Outcomes/exposures become history only after every impression at this time was scored.
        for row in group:
            for candidate in row["candidates"]:
                item_id = candidate["item_id"]
                item_exposures[item_id] += 1
                global_exposures += 1
                last_exposed[item_id] = row["_time"]
                if candidate["clicked"]:
                    item_clicks[item_id] += 1
                    global_clicks += 1
                    feedrank_clock.update(row["user_id"], row["hour"], items[item_id]["category"], True)

    for group in train_groups:
        score_group(group, evaluate=False)
    for group in test_groups:
        score_group(group, evaluate=True)

    result["status"] = "ok"
    result["policies"] = {
        FEEDRANK_POLICY: {
            "description": "The app's existing no-model category/EMA cold-start fallback; this is not the trained XGBoost or full serving pipeline.",
            **_policy_metrics(policy_rankings[FEEDRANK_POLICY], items, ks),
        },
        "popularity": {
            "description": "Smoothed item click-through rate from prior candidate exposures only.",
            **_policy_metrics(policy_rankings["popularity"], items, ks),
        },
        "recency": {
            "description": "Newest catalog item first when created_at exists; otherwise most recently exposed item, with unseen items first.",
            **_policy_metrics(policy_rankings["recency"], items, ks),
        },
    }
    if include_rankings:
        result["rankings"] = {
            policy: [{"impression_id": row["impression_id"], "top_item_ids": ranked[:max(ks)]}
                     for row, ranked in policy_rankings[policy]]
            for policy in POLICIES
        }
    return result


def _parse_ks(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(token.strip()) for token in value.split(",") if token.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("K values must be comma-separated positive integers") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FeedRank fallback and simple baselines on timestamped impression slates.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_FIXTURE, help="JSON dataset; defaults to the tiny manual fixture")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--ks", type=_parse_ks, default=(1, 3, 5), help="comma-separated K values")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        with args.dataset.open(encoding="utf-8") as handle:
            dataset = json.load(handle)
        result = evaluate_dataset(dataset, test_fraction=args.test_fraction, ks=args.ks, seed=args.seed)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Dataset: {result['dataset_id']} [{result['cohort_source']}]")
        print(f"Status: {result['status']} | {result['data_notice']}")
        print(f"Split: {result['split']}")
        print(f"Source counts: {result['source_counts']}")
        for policy, metrics in result.get("policies", {}).items():
            print(f"\n{policy}: {metrics['description']}")
            for k in args.ks:
                print(f"  K={k}: Recall={metrics.get(f'recall@{k}')}, NDCG={metrics.get(f'ndcg@{k}')}, "
                      f"coverage={metrics.get(f'catalog_coverage@{k}')}, "
                      f"mean item age days={metrics.get(f'freshness_item_age_mean_days@{k}')}, "
                      f"within 7d={metrics.get(f'freshness_within_7d@{k}')}, "
                      f"freshness timestamp coverage={metrics.get(f'freshness_timestamp_coverage@{k}')}")
        print(f"Limit: {result['claim_limit']}")
    return 0 if result["status"] in {"ok", "empty_dataset", "insufficient_distinct_timestamps"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
