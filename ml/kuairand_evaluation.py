"""Temporal observed-exposure outcome prediction on KuaiRand-Pure.

This is deliberately not a slate-ranking or counterfactual evaluator. Each
source row is one observed user/video exposure with the source's is_click
label. Non-click rows are observed exposed negatives; no synthetic negatives
or impression/slate IDs are created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "kuairand-pure" / "KuaiRand-Pure"
DEFAULT_ARCHIVE = ROOT / "data" / "kuairand-pure" / "KuaiRand-Pure.tar.gz"
ZENODO_RECORD = "https://zenodo.org/records/10439422"
OFFICIAL_SITE = "https://kuairand.com/"
EXPECTED_MD5 = "0820331067a3784d9691136f772b35a7"
FEATURES = ("item_prior_ctr", "user_prior_ctr", "user_item_ema", "log_item_age_days",
            "hour_sin_utc", "hour_cos_utc")
EMA_ALPHA = 0.1


class ReplayState:
    """Prior-only aggregate state updated after complete timestamp groups."""

    def __init__(self) -> None:
        self.exposures = 0
        self.clicks = 0
        self.item: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.user: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.user_item_ema: dict[tuple[int, int], float] = {}

    def global_ctr(self) -> float:
        return (self.clicks + 1.0) / (self.exposures + 2.0)

    def item_ctr(self, video_id: int) -> float:
        prior = self.global_ctr()
        exposures, clicks = self.item[video_id]
        return (clicks + 2.0 * prior) / (exposures + 2.0)

    def user_ctr(self, user_id: int) -> float:
        prior = self.global_ctr()
        exposures, clicks = self.user[user_id]
        return (clicks + 2.0 * prior) / (exposures + 2.0)

    def pair_ema(self, user_id: int, video_id: int) -> float:
        return self.user_item_ema.get((user_id, video_id), self.item_ctr(video_id))

    def update(self, user_id: int, video_id: int, clicked: int) -> None:
        pair = (user_id, video_id)
        prior = self.user_item_ema.get(pair, self.item_ctr(video_id))
        self.user_item_ema[pair] = (1.0 - EMA_ALPHA) * prior + EMA_ALPHA * clicked
        self.item[video_id][0] += 1
        self.item[video_id][1] += clicked
        self.user[user_id][0] += 1
        self.user[user_id][1] += clicked
        self.exposures += 1
        self.clicks += clicked


def _parse_upload_day(value: Any) -> int | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(stamp):
        raise ValueError(f"invalid video upload_dt: {value!r}")
    return int(stamp.date().toordinal())


def load_upload_dates(catalog_path: Path) -> dict[int, int | None]:
    catalog = pd.read_csv(catalog_path, usecols=["video_id", "upload_dt"])
    if catalog["video_id"].duplicated().any():
        raise ValueError("video catalog contains duplicate video_id values")
    return {int(row.video_id): _parse_upload_day(row.upload_dt)
            for row in catalog.itertuples(index=False)}


def load_random_exposures(log_path: Path, *, tab: int = 1, max_events: int = 0) -> pd.DataFrame:
    columns = ["user_id", "video_id", "date", "time_ms", "is_click", "is_rand", "tab"]
    frame = pd.read_csv(log_path, usecols=columns,
                        dtype={"user_id": "int64", "video_id": "int64", "time_ms": "int64",
                               "date": "int32", "is_click": "int8", "is_rand": "int8", "tab": "int8"})
    if not frame["is_click"].isin([0, 1]).all():
        raise ValueError("is_click must contain only 0/1 labels")
    if not frame["is_rand"].eq(1).all():
        raise ValueError("random-intervention log contains rows not marked is_rand=1")
    source_rows = len(frame)
    source_tab_counts = {int(key): int(value) for key, value in frame["tab"].value_counts().sort_index().items()}
    frame = frame.loc[frame["tab"].eq(tab), columns].copy()
    frame.sort_values("time_ms", kind="mergesort", inplace=True, ignore_index=True)
    if max_events > 0 and len(frame) > max_events:
        # Keep a recent tail, extending it to the start of its timestamp group.
        start = len(frame) - max_events
        cutoff = int(frame.iloc[start]["time_ms"])
        while start > 0 and int(frame.iloc[start - 1]["time_ms"]) == cutoff:
            start -= 1
        frame = frame.iloc[start:].reset_index(drop=True)
    frame.attrs["raw_random_file_rows"] = source_rows
    frame.attrs["raw_random_file_tab_counts"] = source_tab_counts
    return frame


def _timestamp_groups(times: np.ndarray, start: int, end: int):
    index = start
    while index < end:
        stop = index + 1
        while stop < end and times[stop] == times[index]:
            stop += 1
        yield index, stop
        index = stop


def _chronological_split(frame: pd.DataFrame, test_fraction: float,
                         validation_fraction: float = 0.1) -> tuple[int, int, dict[str, Any]]:
    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("test and validation fractions must be positive and sum to less than 1")
    times = frame["time_ms"].to_numpy(dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, times[1:] != times[:-1]])
    ends = np.r_[starts[1:], len(times)]
    n_groups = len(starts)
    if n_groups < 3:
        raise ValueError("at least three distinct timestamp groups are required for train/validation/test")
    target_train = len(frame) * (1.0 - test_fraction - validation_fraction)
    train_group_count = min(range(1, n_groups - 1), key=lambda count: abs(ends[count - 1] - target_train))
    train_cut = int(ends[train_group_count - 1])
    target_validation_end = len(frame) * (1.0 - test_fraction)
    validation_group_count = min(
        range(train_group_count + 1, n_groups),
        key=lambda count: abs(ends[count - 1] - target_validation_end),
    )
    validation_cut = int(ends[validation_group_count - 1])
    return train_cut, validation_cut, {
        "strategy": "chronological_timestamp_groups",
        "test_fraction_requested": float(test_fraction),
        "validation_fraction_requested": float(validation_fraction),
        "train_fraction_observed": train_cut / len(frame),
        "validation_fraction_observed": (validation_cut - train_cut) / len(frame),
        "test_fraction_observed": (len(frame) - validation_cut) / len(frame),
        "n_train": train_cut,
        "n_validation": validation_cut - train_cut,
        "n_test": len(frame) - validation_cut,
        "n_time_groups": n_groups,
        "train_end_ms": int(times[train_cut - 1]),
        "validation_start_ms": int(times[train_cut]),
        "validation_end_ms": int(times[validation_cut - 1]),
        "test_start_ms": int(times[validation_cut]),
        "train_end_utc": datetime.fromtimestamp(times[train_cut - 1] / 1000, timezone.utc).isoformat(),
        "validation_start_utc": datetime.fromtimestamp(times[train_cut] / 1000, timezone.utc).isoformat(),
        "validation_end_utc": datetime.fromtimestamp(times[validation_cut - 1] / 1000, timezone.utc).isoformat(),
        "test_start_utc": datetime.fromtimestamp(times[validation_cut] / 1000, timezone.utc).isoformat(),
    }


def _age_days(event_date: int, upload_day: int | None) -> float:
    if upload_day is None:
        return -1.0
    try:
        event_day = datetime.strptime(str(event_date), "%Y%m%d").date().toordinal()
    except ValueError as exc:
        raise ValueError(f"invalid event date: {event_date!r}") from exc
    age = float(event_day - upload_day)
    if age < 0:
        raise ValueError("logged exposure precedes catalog upload_dt")
    return age


def _features_and_replay(frame: pd.DataFrame, uploads: dict[int, int | None], state: ReplayState,
                         start: int, end: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build event features from prior state and update after each timestamp batch."""
    users = frame["user_id"].to_numpy(dtype=np.int64)
    videos = frame["video_id"].to_numpy(dtype=np.int64)
    dates = frame["date"].to_numpy(dtype=np.int64)
    times = frame["time_ms"].to_numpy(dtype=np.int64)
    labels = frame["is_click"].to_numpy(dtype=np.int8)
    x = np.empty((end - start, len(FEATURES)), dtype=np.float32)
    popularity = np.empty(end - start, dtype=np.float32)
    pair_ema = np.empty(end - start, dtype=np.float32)
    recency = np.empty(end - start, dtype=np.float32)
    upload_known = np.empty(end - start, dtype=np.int8)
    for batch_start, batch_stop in _timestamp_groups(times, start, end):
        for absolute in range(batch_start, batch_stop):
            local = absolute - start
            uid, vid, time_ms = int(users[absolute]), int(videos[absolute]), int(times[absolute])
            item_ctr = state.item_ctr(vid)
            user_ctr = state.user_ctr(uid)
            affinity = state.pair_ema(uid, vid)
            age = _age_days(int(dates[absolute]), uploads.get(vid))
            hour = ((time_ms // 3_600_000) % 24) * (2.0 * np.pi / 24.0)
            x[local] = (item_ctr, user_ctr, affinity,
                        np.log1p(age) if age >= 0 else -1.0,
                        np.sin(hour), np.cos(hour))
            popularity[local] = item_ctr
            pair_ema[local] = affinity
            recency[local] = -np.log1p(age) if age >= 0 else 0.0
            upload_known[local] = int(age >= 0)
        # Same-millisecond records all see the identical pre-event state.
        for absolute in range(batch_start, batch_stop):
            state.update(int(users[absolute]), int(videos[absolute]), int(labels[absolute]))
    return x, {"popularity": popularity, "user_item_ema": pair_ema,
               "recency": recency, "upload_known": upload_known}


def _binary_scores(labels: np.ndarray, scores: np.ndarray, *, probability: bool) -> dict[str, float | None]:
    if len(labels) == 0:
        return {"roc_auc": None, "pr_auc_average_precision": None, "log_loss": None, "brier_score": None}
    result = {
        "roc_auc": round(float(roc_auc_score(labels, scores)), 6) if len(np.unique(labels)) == 2 else None,
        "pr_auc_average_precision": round(float(average_precision_score(labels, scores)), 6),
        "log_loss": round(float(log_loss(labels, np.clip(scores, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 6) if probability else None,
        "brier_score": round(float(brier_score_loss(labels, scores)), 6) if probability else None,
    }
    return result


def _user_cluster_bootstrap(labels: np.ndarray, scores: np.ndarray, users: np.ndarray,
                            *, reps: int, seed: int) -> dict[str, Any]:
    if reps <= 0:
        return {"method": "user_cluster_percentile_bootstrap", "replicates": 0,
                "confidence_level": 0.95, "roc_auc": None, "pr_auc_average_precision": None}
    unique_users, row_user_codes = np.unique(users, return_inverse=True)
    if len(unique_users) < 2 or len(np.unique(labels)) < 2:
        return {"method": "user_cluster_percentile_bootstrap", "replicates": reps,
                "replicates_used": 0, "confidence_level": 0.95,
                "roc_auc": None, "pr_auc_average_precision": None}
    rng = np.random.default_rng(seed)
    auc_values: list[float] = []
    ap_values: list[float] = []
    for _ in range(reps):
        drawn = rng.integers(0, len(unique_users), size=len(unique_users))
        cluster_weights = np.bincount(drawn, minlength=len(unique_users))
        weights = cluster_weights[row_user_codes]
        if weights.sum() == 0 or not np.any((labels == 0) & (weights > 0)) or not np.any((labels == 1) & (weights > 0)):
            continue
        auc_values.append(float(roc_auc_score(labels, scores, sample_weight=weights)))
        ap_values.append(float(average_precision_score(labels, scores, sample_weight=weights)))
    def interval(values: list[float]) -> list[float] | None:
        return [round(float(value), 6) for value in np.percentile(values, [2.5, 97.5])] if values else None
    return {"method": "user_cluster_percentile_bootstrap", "replicates": reps,
            "replicates_used": len(auc_values), "confidence_level": 0.95,
            "roc_auc": interval(auc_values), "pr_auc_average_precision": interval(ap_values)}


def evaluate_observed_exposures(events: pd.DataFrame, uploads: dict[int, int | None], *,
                                test_fraction: float = 0.2, validation_fraction: float = 0.1,
                                seed: int = 42,
                                bootstrap_reps: int = 100) -> dict[str, Any]:
    required = {"user_id", "video_id", "time_ms", "is_click", "is_rand", "tab"}
    if not required.issubset(events.columns):
        raise ValueError(f"missing event fields: {sorted(required - set(events.columns))}")
    if events.empty:
        raise ValueError("no observed exposures after filtering")
    if not events["is_click"].isin([0, 1]).all():
        raise ValueError("is_click must contain only 0/1 labels")
    if not events["is_rand"].eq(1).all():
        raise ValueError("only rows marked is_rand=1 are accepted")
    # Without a source event key, exact duplicate user/item/time/tab tuples
    # cannot be safely deduplicated or identified as independent exposures.
    keys = ["user_id", "video_id", "time_ms", "tab"]
    if events.duplicated(keys, keep=False).any():
        raise ValueError("ambiguous duplicate user/video/time/tab rows; no source event ID can disambiguate them")
    frame = events.sort_values("time_ms", kind="mergesort", ignore_index=True).copy()
    if int(frame["is_rand"].nunique()) != 1 or int(frame["tab"].nunique()) != 1:
        raise ValueError("evaluate one random-intervention stream and one tab at a time")
    train_cut, validation_cut, split = _chronological_split(
        frame, test_fraction, validation_fraction)
    state = ReplayState()
    train_x, _ = _features_and_replay(frame, uploads, state, 0, train_cut)
    validation_x, validation_baselines = _features_and_replay(frame, uploads, state, train_cut, validation_cut)
    test_x, test_baselines = _features_and_replay(frame, uploads, state, validation_cut, len(frame))
    all_y = frame["is_click"].to_numpy(dtype=np.int8)
    train_y = all_y[:train_cut]
    if len(np.unique(train_y)) < 2:
        raise ValueError("training interval must contain both is_click labels")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", random_state=seed),
    )
    model.fit(train_x, train_y)
    val_y = all_y[train_cut:validation_cut]
    test_y = all_y[validation_cut:]
    all_users = frame["user_id"].to_numpy(dtype=np.int64)
    val_users = all_users[train_cut:validation_cut]
    test_users = all_users[validation_cut:]
    val_scores = {
        "prior_item_popularity": validation_baselines["popularity"],
        "prior_user_item_ema": validation_baselines["user_item_ema"],
        "video_recency": validation_baselines["recency"],
        "learned_temporal_event_logistic": model.predict_proba(validation_x)[:, 1],
    }
    test_scores = {
        "prior_item_popularity": test_baselines["popularity"],
        "prior_user_item_ema": test_baselines["user_item_ema"],
        "video_recency": test_baselines["recency"],
        "learned_temporal_event_logistic": model.predict_proba(test_x)[:, 1],
    }
    policies: dict[str, Any] = {}
    for name in val_scores:
        probability_score = name != "video_recency"
        policies[name] = {
            "description": {
                "prior_item_popularity": "Smoothed source is_click rate for this video from earlier rows in the same randomized exposure stream.",
                "prior_user_item_ema": f"Per-user/video EMA of earlier source labels (alpha={EMA_ALPHA}), initialized from prior video CTR.",
                "video_recency": "Newer upload_dt gets a higher score; items without upload_dt receive a neutral score.",
                "learned_temporal_event_logistic": "Fixed L2 logistic regression trained on prior-only user/video history rates, upload age, and UTC hour; this is a new event classifier, not FeedRank's shipped ranker.",
            }[name],
            "validation": _binary_scores(val_y, val_scores[name], probability=probability_score),
            "test": {
                **_binary_scores(test_y, test_scores[name], probability=probability_score),
                "confidence_intervals": _user_cluster_bootstrap(
                test_y, test_scores[name], test_users, reps=bootstrap_reps,
                seed=seed + list(val_scores).index(name)),
                },
        }

    selected_tab = int(frame["tab"].iloc[0])
    total = len(frame)
    def cohort_summary(begin: int, end: int) -> dict[str, Any]:
        cohort = frame.iloc[begin:end]
        positives = int(cohort["is_click"].sum())
        count = len(cohort)
        return {
            "rows": count,
            "unique_users": int(cohort["user_id"].nunique()),
            "unique_videos": int(cohort["video_id"].nunique()),
            "is_click_1": positives,
            "is_click_0": count - positives,
            "is_click_1_rate": round(positives / count, 6) if count else None,
        }
    test_videos = frame["video_id"].to_numpy(dtype=np.int64)[validation_cut:]
    upload_known = sum(uploads.get(int(video), None) is not None for video in test_videos)
    return {
        "dataset_id": "kuairand_pure_random_intervention_tab_" + str(selected_tab),
        "cohort_source": "kuairand_pure_log_random_4_22_to_5_08_pure.csv",
        "target": "source field is_click, exactly as recorded; official docs say it means click in the two-column UI and valid_play in the single-column UI, but do not map tab codes to UI type",
        "candidate_construction": "No slate or candidate set is constructed. One CSV record is one observed user/video exposure event; only its recorded video is scored.",
        "negative_definition": "Rows with source is_click=0 are observed exposure negatives. No unexposed or synthetic negative items are sampled.",
        "policy_scope": "Prequential binary outcome prediction on one tab of is_rand=1 observed exposure rows. Not slate ranking, retrieval, counterfactual/off-policy evaluation, IPS, or causal lift.",
        "limits": [
            "Source has no impression_id, slate_id, ordered candidate list, or item-level propensity; those are not synthesized.",
            "KuaiRand-Pure is documented by its authors as having incomplete sequential logs.",
            "Tab-to-UI mapping is not documented here, so is_click is not relabeled as a uniform human click outcome.",
            "FeedRank's existing learned ranker is not evaluated; the logistic event model is a separately named dataset-specific baseline.",
            "Only past observed labels and static upload_dt are used; supplied aggregate video statistics and user feature tables are excluded to avoid uncertain time leakage.",
            "Metrics describe this random-intervention exposure stream and do not establish behavior under another ranking policy.",
        ],
        "seed": int(seed),
        "feature_schema": list(FEATURES),
        "evaluation_mode": "chronological timestamp-grouped train/validation/test; prequential feature replay with same-time outcomes applied after scoring; model fit only on train and frozen for validation/test",
        "split": split,
        "source_counts": {
            "raw_random_file_rows": int(events.attrs.get("raw_random_file_rows", total)),
            "raw_random_file_tab_counts": events.attrs.get("raw_random_file_tab_counts", {selected_tab: total}),
            "events": total,
            "train": cohort_summary(0, train_cut),
            "validation": cohort_summary(train_cut, validation_cut),
            "test": cohort_summary(validation_cut, total),
            "unique_users": int(frame["user_id"].nunique()),
            "unique_videos": int(frame["video_id"].nunique()),
            "positive_is_click": int(frame["is_click"].sum()),
            "negative_is_click": int(total - frame["is_click"].sum()),
            "is_rand_values": sorted(int(x) for x in frame["is_rand"].unique()),
            "tab": selected_tab,
            "test_upload_date_coverage": round(upload_known / (total - validation_cut), 6) if total > validation_cut else None,
        },
        "policies": policies,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(archive: Path) -> dict[str, Any]:
    md5 = _md5(archive)
    if md5.lower() != EXPECTED_MD5:
        raise ValueError(f"archive MD5 mismatch for Zenodo record: got {md5}, expected {EXPECTED_MD5}")
    return {
        "source": ZENODO_RECORD,
        "project_schema": OFFICIAL_SITE,
        "record_license": "CC BY 4.0 (Zenodo record metadata)",
        "bundled_license": "CC BY-SA 4.0 (archive LICENSE file)",
        "repository_license": "CC BY-SA 4.0 (official project repository LICENSE)",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "license_applied": "CC BY-SA 4.0, the more restrictive of the record and archive/repository labels",
        "license_note": "Zenodo metadata says CC BY 4.0 while the archive and project repository LICENSE say CC BY-SA 4.0. Follow CC BY-SA 4.0 for local analysis; do not redistribute the dataset or row-level derivatives until the curators clarify the discrepancy.",
        "archive_filename": archive.name,
        "archive_size_bytes": archive.stat().st_size,
        "archive_md5": md5,
        "archive_md5_expected": EXPECTED_MD5,
        "archive_sha256": _sha256(archive),
        "attribution": "Gao et al., KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos, CIKM 2022, DOI 10.1145/3511808.3557624",
        "retrieved_utc_date": datetime.now(timezone.utc).date().isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate temporal outcome prediction on logged KuaiRand-Pure exposures.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="extracted KuaiRand-Pure directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE,
                        help="original Zenodo tar.gz; its official MD5 is verified")
    parser.add_argument("--tab", type=int, default=1, help="evaluate only this tab; default 1 is the largest mixed-label cohort")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--max-events", type=int, default=0,
                        help="optional recent chronological event cap; 0 uses all matching rows")
    parser.add_argument("--bootstrap-reps", type=int, default=100,
                        help="user-cluster bootstrap replicates; 0 disables intervals")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="optional path for JSON report")
    args = parser.parse_args(argv)
    try:
        if args.max_events < 0 or args.bootstrap_reps < 0:
            raise ValueError("max-events and bootstrap-reps cannot be negative")
        metadata = _metadata(args.archive)
        log_path = args.data_dir / "data" / "log_random_4_22_to_5_08_pure.csv"
        catalog_path = args.data_dir / "data" / "video_features_basic_pure.csv"
        events = load_random_exposures(log_path, tab=args.tab, max_events=args.max_events)
        uploads = load_upload_dates(catalog_path)
        result = evaluate_observed_exposures(
            events, uploads, test_fraction=args.test_fraction,
            validation_fraction=args.validation_fraction, seed=args.seed,
            bootstrap_reps=args.bootstrap_reps)
        result["provenance"] = metadata
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        parser.error(str(exc))
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
