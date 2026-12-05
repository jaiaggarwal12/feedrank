"""Descriptive evaluation of FeedRank's *recorded learned-binary scores*.

Only mature, exact displayed slates marked ``learned_binary`` with an explicit
observed ``engaged`` outcome for every displayed item are eligible. Missing
feedback stays unknown. This is not counterfactual policy value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

OUTCOME_HORIZON = timedelta(days=7)
EXPECTED_FEATURE_SCHEMA = "feedrank-serving-features-v1"
LOCAL_EXPORT_FORMAT = "feedrank-logged-slate-export-v1"
PREFERENCE_SOURCE = "explicit_user_preference"
LABEL_SOURCES = ("observed_engagement", "explicit_preference")


def _dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("timestamps must be ISO-8601 strings or datetimes")
    if result.tzinfo is not None:
        return result.astimezone(timezone.utc).replace(tzinfo=None)
    return result


def _ids(value: Any) -> list[int]:
    result = json.loads(value) if isinstance(value, str) else list(value)
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in result):
        raise ValueError("slate item IDs must be positive integers")
    if len(result) != len(set(result)):
        raise ValueError("slate item IDs must be unique")
    return result


def _snapshot(value: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("feature_snapshot must be a list")
    return value, {}


def _mapping(value: Any) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    return parsed if isinstance(parsed, dict) else {}


def _time_split(rows: list[dict[str, Any]], fraction: float):
    if not 0.0 < fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    groups: list[list[dict[str, Any]]] = []
    for row in sorted(rows, key=lambda item: (item["served_at"], item["slate_id"])):
        if not groups or row["served_at"] != groups[-1][0]["served_at"]:
            groups.append([])
        groups[-1].append(row)
    if len(groups) < 2:
        return [], [row for group in groups for row in group], {
            "strategy": "insufficient_distinct_timestamps", "time_groups": len(groups),
            "train_slates": 0, "test_slates": sum(map(len, groups)),
        }
    cumulative = np.cumsum([len(group) for group in groups]).tolist()
    target = len(rows) * (1.0 - fraction)
    cut = min(range(1, len(groups)), key=lambda index: abs(cumulative[index - 1] - target))
    train = [row for group in groups[:cut] for row in group]
    test = [row for group in groups[cut:] for row in group]
    return train, test, {
        "strategy": "chronological_timestamp_groups", "test_fraction_requested": fraction,
        "train_slates": len(train), "test_slates": len(test), "time_groups": len(groups),
        "train_end": train[-1]["served_at"].isoformat(),
        "test_start": test[0]["served_at"].isoformat(),
    }


def _tie(seed: int, slate_id: str, item_id: int) -> bytes:
    return hashlib.sha256(f"{seed}:{slate_id}:{item_id}".encode()).digest()


def _rank(row, scores, seed):
    return sorted(row["candidates"], key=lambda candidate: (
        -float(scores[candidate["post_id"]]),
        _tie(seed, row["slate_id"], candidate["post_id"]), candidate["post_id"]))


def _metric_rows(rows, policy, k, seed):
    per_slate = []
    total_hits = total_relevant = 0
    recommended: set[int] = set()
    ages = []
    age_known = 0
    total_recs = 0
    for row in rows:
        ranked = _rank(row, row[policy], seed)[:k]
        labels = {candidate["post_id"]: candidate["positive"] for candidate in row["candidates"]}
        relevant = sum(labels.values())
        hits = sum(labels[candidate["post_id"]] for candidate in ranked)
        total_hits += hits
        total_relevant += relevant
        dcg = sum(labels[candidate["post_id"]] / math.log2(position + 2)
                  for position, candidate in enumerate(ranked))
        ideal = sum(1.0 / math.log2(position + 2) for position in range(min(relevant, k)))
        ndcg = dcg / ideal if ideal else 0.0
        reciprocal_rank = next((1.0 / (position + 1) for position, candidate in enumerate(ranked)
                                if labels[candidate["post_id"]]), 0.0)
        per_slate.append((row["user_id"], ndcg, reciprocal_rank, relevant > 0))
        for candidate in ranked:
            item_id = candidate["post_id"]
            recommended.add(item_id)
            total_recs += 1
            created = row["created_at"].get(item_id)
            if created is not None:
                ages.append((row["served_at"] - created).total_seconds() / 86400.0)
                age_known += 1
    positive = [value for value in per_slate if value[3]]
    return {
        "ndcg": float(np.mean([value[1] for value in per_slate])) if per_slate else None,
        "recall": total_hits / total_relevant if total_relevant else None,
        "mrr": float(np.mean([value[2] for value in positive])) if positive else None,
        "n_positive_slates": len(positive), "n_relevant": total_relevant,
        "unique_recommended_items": len(recommended),
        "candidate_set_coverage": (len(recommended) / len({c["post_id"] for row in rows for c in row["candidates"]})
                                    if rows else None),
        "mean_item_age_days": float(np.mean(ages)) if ages else None,
        "freshness_timestamp_coverage": age_known / total_recs if total_recs else 0.0,
        "_per_slate": per_slate,
    }


def _cluster_ci(rows, policy, k, seed, reps):
    if not rows or reps < 1:
        return None
    users = sorted({row["user_id"] for row in rows})
    if len(users) < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in ("ndcg", "recall", "mrr")}
    by_user = {user: [row for row in rows if row["user_id"] == user] for user in users}
    for _ in range(reps):
        draw = rng.choice(users, size=len(users), replace=True)
        selected = [row for user in draw for row in by_user[user]]
        metrics = _metric_rows(selected, policy, k, seed)
        for name in samples:
            if metrics[name] is not None:
                samples[name].append(metrics[name])
    return {name: [round(float(np.quantile(values, 0.025)), 6),
                   round(float(np.quantile(values, 0.975)), 6)] if values else None
            for name, values in samples.items()}


def evaluate_records(
    slates: list[dict[str, Any]], impressions: list[dict[str, Any]],
    interactions: list[dict[str, Any]], posts: list[dict[str, Any]], *,
    as_of: str | datetime, test_fraction: float = 0.25,
    ks: tuple[int, ...] = (5, 10), seed: int = 42, bootstrap_reps: int = 200,
    preference_judgments: list[dict[str, Any]] | None = None,
    label_source: str = "observed_engagement",
) -> dict[str, Any]:
    """Evaluate recorded ranker scores using one explicit, separate label source.

    Missing candidate outcomes stay unknown and exclude the slate. Preference
    judgments are subjective human input; they are not click/engagement labels
    or model ground truth.
    """
    if label_source not in LABEL_SOURCES:
        raise ValueError(f"label_source must be one of {LABEL_SOURCES}")
    if any(k < 1 for k in ks) or not ks:
        raise ValueError("ks must contain positive integers")
    cutoff = _dt(as_of)
    post_created = {int(row["id"]): _dt(row["created_at"]) if row.get("created_at") else None
                    for row in posts}
    rows_by_slate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in impressions:
        if raw.get("slate_id") is not None:
            rows_by_slate[str(raw["slate_id"])].append(raw)
    outcome_by_impression: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for raw in interactions:
        if raw.get("impression_id") is not None:
            outcome_by_impression[int(raw["impression_id"])].append(raw)
    preference_by_impression: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for raw in preference_judgments or []:
        if raw.get("impression_id") is not None:
            preference_by_impression[int(raw["impression_id"])].append(raw)

    eligible = []
    excluded = Counter()
    slate_ids = set()
    for slate in slates:
        slate_id = str(slate["id"])
        if slate_id in slate_ids:
            raise ValueError(f"duplicate slate_id: {slate_id}")
        slate_ids.add(slate_id)
        served_at = _dt(slate["served_at"])
        context = _mapping(slate.get("context_snapshot", {}))
        if slate.get("feature_schema_version") != EXPECTED_FEATURE_SCHEMA:
            excluded["unsupported_feature_schema"] += 1
            continue
        if context.get("ranker_scoring_mode") != "learned_binary":
            excluded["not_verified_learned_binary"] += 1
            continue
        if cutoff < served_at + OUTCOME_HORIZON:
            excluded["outcome_window_not_mature"] += 1
            continue
        candidates_snapshot, _ = _snapshot(slate["feature_snapshot"])
        candidate_ids = _ids(slate["candidate_ids"])
        displayed_ids = _ids(slate["displayed_ids"])
        if [entry.get("post_id") for entry in candidates_snapshot] != candidate_ids:
            raise ValueError(f"feature snapshot order does not match candidate IDs in {slate_id}")
        if not set(displayed_ids).issubset(candidate_ids):
            raise ValueError(f"displayed IDs are not candidates in {slate_id}")
        shown = sorted(rows_by_slate.get(slate_id, []), key=lambda row: int(row["rank"]))
        shown_ids = [int(row["post_id"]) for row in shown]
        shown_ranks = [int(row["rank"]) for row in shown]
        if shown_ids != displayed_ids or shown_ranks != list(range(1, len(shown) + 1)):
            excluded["displayed_impression_mismatch"] += 1
            continue
        if any(int(row["user_id"]) != int(slate["user_id"]) for row in shown):
            raise ValueError(f"impression user does not match slate {slate_id}")
        scores = {}
        labels = {}
        valid = True
        missing_feedback = False
        invalid_provenance = False
        for impression in shown:
            item_id = int(impression["post_id"])
            score = impression.get("score_engage")
            if score is None or not math.isfinite(float(score)):
                valid = False
                break
            scores[item_id] = float(score)
            if label_source == "observed_engagement":
                linked = outcome_by_impression.get(int(impression["id"]), [])
                if any(event.get("source") != "observed" for event in linked):
                    invalid_provenance = True
                    break
                if any(int(event.get("user_id", slate["user_id"])) != int(slate["user_id"])
                       or int(event.get("post_id", impression["post_id"])) != int(impression["post_id"])
                       for event in linked):
                    invalid_provenance = True
                    break
                feedback = [event for event in linked
                            if served_at <= _dt(event["created_at"]) <= served_at + OUTCOME_HORIZON]
                if not feedback:
                    missing_feedback = True
                    continue
                if any(not isinstance(event.get("engaged"), bool) for event in feedback):
                    invalid_provenance = True
                    break
                labels[int(impression["id"])] = int(any(bool(event.get("engaged")) for event in feedback))
            else:
                linked = preference_by_impression.get(int(impression["id"]), [])
                if len(linked) != 1:
                    missing_feedback = True
                    continue
                judgment = linked[0]
                if (judgment.get("source") != PREFERENCE_SOURCE
                        or int(judgment.get("user_id", slate["user_id"])) != int(slate["user_id"])
                        or int(judgment.get("post_id", impression["post_id"])) != int(impression["post_id"])
                        or str(judgment.get("slate_id", slate_id)) != slate_id
                        or judgment.get("label") not in {"positive", "negative"}):
                    invalid_provenance = True
                    break
                judged_at = _dt(judgment["created_at"])
                if not served_at <= judged_at <= served_at + OUTCOME_HORIZON:
                    invalid_provenance = True
                    break
                labels[int(impression["id"])] = int(judgment["label"] == "positive")
        if invalid_provenance:
            excluded["non_observed_outcome_provenance"] += 1
            continue
        if missing_feedback:
            excluded["incomplete_candidate_outcomes"] += 1
            continue
        if not valid:
            excluded["missing_ranker_score"] += 1
            continue
        eligible.append({
            "slate_id": slate_id, "user_id": str(slate["user_id"]), "served_at": served_at,
            "policy_version": str(slate.get("policy_version") or "unknown"),
            "training_source": str(context.get("ranker_training_source") or "legacy_unknown"),
            "candidates": [{"post_id": int(row["post_id"]), "positive": labels[int(row["id"])]}
                           for row in shown],
            "ranker": scores, "created_at": post_created,
        })

    train, test, split = _time_split(eligible, test_fraction)
    preference_mode = label_source == "explicit_preference"
    baseline_policy = "prior_positive_preference" if preference_mode else "popularity"
    result: dict[str, Any] = {
        "evaluation": "recorded learned-binary scores on mature displayed slates",
        "label_source": label_source,
        "outcome": ("explicit human-stated positive/negative preference for every displayed item; this is subjective preference input, not click/engagement or ground truth"
                    if preference_mode else
                    "explicit observed Interaction.engaged event for every displayed candidate within seven days; missing feedback is unknown and excludes the whole slate"),
        "scope_limit": ("Preference alignment is descriptive and conditional on the displayed items; judgments are not model ground truth and do not establish user consensus, retrieval quality, a replacement policy, or causal lift/IPS."
                        if preference_mode else
                        "Metrics are conditional on complete labels for items the existing serving stack displayed; they do not evaluate unshown candidates, retrieval, the final MMR order, a new policy, or causal lift/IPS."),
        "as_of": cutoff.isoformat(), "seed": int(seed), "user_cluster_bootstrap_replicates": int(bootstrap_reps),
        "cohort_counts": {"eligible_mature_slates": len(eligible),
                           "eligible_displayed_items": sum(len(row["candidates"]) for row in eligible),
                           "users": len({row["user_id"] for row in eligible}),
                           "positive_labeled_items": sum(c["positive"] for row in eligible for c in row["candidates"]),
                           "ranker_training_sources": dict(Counter(row["training_source"] for row in eligible)),
                           "policy_versions": dict(Counter(row["policy_version"] for row in eligible)),
                           "excluded_slates": dict(excluded)},
        "split": split, "policies": {},
    }
    if not train or not test:
        result["status"] = "insufficient_temporal_data"
        return result

    # A training exposure's full feedback window must have elapsed before the
    # first test timestamp; otherwise a later label could leak into the baseline.
    test_start = test[0]["served_at"]
    baseline_train = [row for row in train
                      if row["served_at"] + OUTCOME_HORIZON <= test_start]
    result["split"]["baseline_history_slates"] = len(baseline_train)
    result["split"]["baseline_history_cutoff"] = (test_start - OUTCOME_HORIZON).isoformat()

    # Popularity is fit on the earlier, fully matured interval only.
    exposure_count: Counter[int] = Counter()
    positive_count: Counter[int] = Counter()
    prior_rate = sum(c["positive"] for row in baseline_train for c in row["candidates"]) / max(
        1, sum(len(row["candidates"]) for row in baseline_train))
    last_seen: dict[int, datetime] = {}
    for row in baseline_train:
        for candidate in row["candidates"]:
            item_id = candidate["post_id"]
            exposure_count[item_id] += 1
            positive_count[item_id] += candidate["positive"]
            last_seen[item_id] = row["served_at"]
    for row in test:
        row[baseline_policy] = {
            c["post_id"]: (positive_count[c["post_id"]] + 2.0 * prior_rate) /
                           (exposure_count[c["post_id"]] + 2.0) for c in row["candidates"]}
        row["recency"] = {}
        for candidate in row["candidates"]:
            item_id = candidate["post_id"]
            created = post_created.get(item_id)
            if created is not None and created <= row["served_at"]:
                row["recency"][item_id] = -((row["served_at"] - created).total_seconds())
            else:
                prior = last_seen.get(item_id)
                row["recency"][item_id] = (1.0e300 if prior is None else
                    -((row["served_at"] - prior).total_seconds()))
    for policy in ("ranker", baseline_policy, "recency"):
        result["policies"][policy] = {}
        for k in sorted(set(ks)):
            metric = _metric_rows(test, policy, k, seed)
            result["policies"][policy][f"@{k}"] = {
                key: value for key, value in metric.items() if not key.startswith("_")
            }
            result["policies"][policy][f"@{k}"]["user_cluster_95pct_ci"] = _cluster_ci(
                test, policy, k, seed, bootstrap_reps)
    result["status"] = "ok"
    return result


def _records_from_sqlite(path: Path, label_source: str):
    from sqlalchemy import create_engine, inspect
    from sqlalchemy.orm import Session
    from backend.db.database import (FeedImpression, FeedSlate, Interaction, Post,
                                     PreferenceJudgment)

    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        if "feed_slates" not in tables:
            # Old local DBs are valid inputs but contain no reconstructable slate history.
            return {"slates": [], "impressions": [], "interactions": [],
                    "preference_judgments": [], "posts": []}
        with Session(engine) as db:
            slates = [{"id": row.id, "user_id": row.user_id, "served_at": row.served_at,
                       "policy_version": row.policy_version,
                       "feature_schema_version": row.feature_schema_version,
                       "candidate_ids": row.candidate_ids, "displayed_ids": row.displayed_ids,
                       "feature_snapshot": row.feature_snapshot,
                       "context_snapshot": row.context_snapshot}
                      for row in db.query(FeedSlate).order_by(FeedSlate.served_at, FeedSlate.id)]
            impressions = [{"id": row.id, "slate_id": row.slate_id, "user_id": row.user_id,
                            "post_id": row.post_id, "rank": row.rank,
                            "score_engage": row.score_engage}
                           for row in db.query(FeedImpression).filter(FeedImpression.slate_id.isnot(None))]
            impression_ids = [row["id"] for row in impressions]
            if label_source == "observed_engagement" and impression_ids:
                interactions = [{"impression_id": row.impression_id, "user_id": row.user_id,
                                 "post_id": row.post_id, "source": row.source,
                                 "engaged": row.engaged, "created_at": row.created_at}
                                for row in db.query(Interaction).filter(
                                    Interaction.impression_id.in_(impression_ids))]
            else:
                interactions = []
            if label_source == "explicit_preference" and "preference_judgments" in tables and impression_ids:
                preference_judgments = [{
                    "impression_id": row.impression_id, "user_id": row.user_id,
                    "post_id": row.post_id, "slate_id": row.slate_id,
                    "label": row.label, "source": row.source, "created_at": row.created_at,
                } for row in db.query(PreferenceJudgment).filter(
                    PreferenceJudgment.impression_id.in_(impression_ids))]
            else:
                preference_judgments = []
            post_ids = sorted({row["post_id"] for row in impressions})
            posts = [{"id": row.id, "created_at": row.created_at}
                     for row in db.query(Post).filter(Post.id.in_(post_ids))] if post_ids else []
        return {"slates": slates, "impressions": impressions,
                "interactions": interactions,
                "preference_judgments": preference_judgments, "posts": posts}
    finally:
        engine.dispose()


def _export_payload(records: dict[str, Any], label_source: str) -> dict[str, Any]:
    if label_source not in LABEL_SOURCES:
        raise ValueError(f"label_source must be one of {LABEL_SOURCES}")
    return {
        "format": LOCAL_EXPORT_FORMAT,
        "dataset_kind": "local_user_data_export",
        "label_source": label_source,
        "notice": ("Contains local user IDs, item IDs, scores, and explicit subjective preference judgments. Keep this export private and out of Git."
                   if label_source == "explicit_preference" else
                   "Contains local user IDs, item IDs, scores, and observed engagement outcomes. Keep this export private and out of Git."),
        **records,
    }


def _write_local_export(path: Path, payload: dict[str, Any], data_root: Path | None = None) -> Path:
    data_root = (data_root or (Path(__file__).resolve().parents[1] / "data")).resolve()
    target = path.resolve()
    if target == data_root or data_root not in target.parents:
        raise ValueError(f"row-level exports must be written inside ignored local directory {data_root}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=lambda value: value.isoformat()
                                 if hasattr(value, "isoformat") else str(value)) + "\n",
                      encoding="utf-8")
    return target


def _load_local_export(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != LOCAL_EXPORT_FORMAT:
        raise ValueError(f"expected local export format {LOCAL_EXPORT_FORMAT}")
    if payload.get("label_source") not in LABEL_SOURCES:
        raise ValueError("export has an unsupported label_source")
    for key in ("slates", "impressions", "interactions", "preference_judgments", "posts"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"export field {key!r} must be a list")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("backend/data/feedrank.db"))
    parser.add_argument("--dataset", type=Path,
                        help="consume a previously exported local row-level JSON dataset")
    parser.add_argument("--export-data", type=Path,
                        help="write row-level input inside ignored data/ and evaluate that export")
    parser.add_argument("--label-source", choices=LABEL_SOURCES, default="observed_engagement")
    parser.add_argument("--as-of", required=True, help="UTC cutoff, ISO-8601; labels mature at this time")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--ks", default="5,10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.dataset and args.export_data:
        parser.error("--dataset and --export-data cannot be combined")
    if args.dataset and args.label_source != "observed_engagement":
        parser.error("label_source is read from --dataset when supplied; omit --label-source")
    if not args.dataset and not args.db.is_file():
        parser.error(f"SQLite database does not exist: {args.db}")
    try:
        ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
        if args.dataset:
            export = _load_local_export(args.dataset)
        else:
            export = _export_payload(_records_from_sqlite(args.db, args.label_source), args.label_source)
            if args.export_data:
                _write_local_export(args.export_data, export)
                # Consume the on-disk representation in this run too, exercising the same path.
                export = _load_local_export(args.export_data)
        result = evaluate_records(export["slates"], export["impressions"],
                                  export["interactions"], export["posts"],
                                  preference_judgments=export["preference_judgments"],
                                  label_source=export["label_source"], as_of=args.as_of,
                                  test_fraction=args.test_fraction, ks=ks,
                                  seed=args.seed, bootstrap_reps=args.bootstrap_reps)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["status"] in {"ok", "insufficient_temporal_data"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
