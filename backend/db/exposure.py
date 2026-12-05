"""Validation and reconstruction helpers for logged feed slates."""
import json
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from .database import FeedImpression


FEATURE_SCHEMA_VERSION = "feedrank-serving-features-v1"
MAX_IMPRESSION_AGE = timedelta(days=7)


class StaleImpressionError(ValueError):
    """The referenced exposure is older than the supported feedback window."""


def validate_slate_snapshot(candidate_ids, displayed_ids, feature_snapshot):
    """Reject ambiguous candidate IDs and snapshots that cannot replay a slate."""
    candidate_ids = list(candidate_ids)
    displayed_ids = list(displayed_ids)
    if any(not isinstance(item_id, int) or isinstance(item_id, bool) or item_id <= 0
           for item_id in candidate_ids + displayed_ids):
        raise ValueError("candidate IDs must be positive integers")
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate IDs must be unique")
    if len(displayed_ids) != len(set(displayed_ids)):
        raise ValueError("displayed IDs must be unique")
    if not set(displayed_ids).issubset(set(candidate_ids)):
        raise ValueError("displayed IDs must be a subset of retrieved candidates")
    snapshot_ids = [row.get("post_id") for row in feature_snapshot]
    if snapshot_ids != candidate_ids:
        raise ValueError("feature snapshot must match candidate IDs in exact order")
    return candidate_ids, displayed_ids


def reconstruct_slate(slate):
    """Return the persisted displayed feed and candidate scoring trace."""
    candidate_ids = json.loads(slate.candidate_ids)
    displayed_ids = json.loads(slate.displayed_ids)
    features = json.loads(slate.feature_snapshot)
    context = json.loads(slate.context_snapshot)
    validate_slate_snapshot(candidate_ids, displayed_ids, features)
    by_id = {row["post_id"]: row for row in features}
    displayed = [dict(by_id[item_id], rank=rank)
                 for rank, item_id in enumerate(displayed_ids, start=1)]
    return {"slate_id": slate.id, "user_id": slate.user_id,
            "served_at": slate.served_at.isoformat(), "hour": slate.hour,
            "policy_version": slate.policy_version,
            "feature_schema_version": slate.feature_schema_version,
            "candidate_ids": candidate_ids, "displayed": displayed,
            "context": context, "selection_propensity": slate.selection_propensity}


def resolve_impression_link(db: Session, user_id: int, post_id: int,
                            impression_id: int, outcome_at: datetime):
    """Require an outcome to reference a real, same-user, same-item past exposure."""
    impression = db.query(FeedImpression).filter(FeedImpression.id == impression_id).first()
    if impression is None:
        raise LookupError("impression_id does not identify a recorded exposure")
    if impression.user_id != user_id or impression.post_id != post_id:
        raise ValueError("impression_id does not match the interaction user and item")
    served_at = impression.served_at
    if served_at is not None:
        # SQLite may return a naive timestamp; API event timestamps are UTC-naive too.
        if served_at.tzinfo is not None and outcome_at.tzinfo is None:
            outcome_at = outcome_at.replace(tzinfo=served_at.tzinfo)
        elif served_at.tzinfo is None and outcome_at.tzinfo is not None:
            served_at = served_at.replace(tzinfo=outcome_at.tzinfo)
        if outcome_at < served_at:
            raise ValueError("interaction timestamp cannot precede its impression")
        if outcome_at - served_at > MAX_IMPRESSION_AGE:
            raise StaleImpressionError("impression is older than the 7-day feedback window")
    return impression
