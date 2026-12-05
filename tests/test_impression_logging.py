import json
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.db.database import (
    Base, FeedImpression, FeedSlate, Interaction, Post, User,
    migrate_exposure_logging, migrate_interaction_source,
)
from backend.db.exposure import (
    FEATURE_SCHEMA_VERSION, reconstruct_slate, resolve_impression_link,
    validate_slate_snapshot,
)


def _database():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def test_synthetic_logged_slate_reconstructs_exact_order_and_point_in_time_features():
    engine = _database()
    served_at = datetime(2026, 5, 1, 12, 0)
    candidates = [3, 1, 2]
    displayed = [1, 3]
    features = [
        {"post_id": 3, "category": "tech", "ema_affinity": 0.2, "base_score": 0.7},
        {"post_id": 1, "category": "news", "ema_affinity": 0.3, "base_score": 0.9},
        {"post_id": 2, "category": "memes", "ema_affinity": 0.1, "base_score": 0.4},
    ]
    validate_slate_snapshot(candidates, displayed, features)
    with Session(engine) as db:
        db.add(User(id=7, username="synthetic", chronotype="normal"))
        db.flush()
        slate = FeedSlate(
            id="slate-synthetic-1", user_id=7, served_at=served_at, hour=12,
            policy_version="test-policy-v1", feature_schema_version=FEATURE_SCHEMA_VERSION,
            candidate_ids=json.dumps(candidates), displayed_ids=json.dumps(displayed),
            feature_snapshot=json.dumps(features),
            context_snapshot=json.dumps({"dow": 4, "variant": "control"}),
            selection_propensity=None,
        )
        db.add(slate)
        db.flush()
        impression = FeedImpression(
            user_id=7, post_id=1, rank=1, score=0.9, hour=12,
            slate_id=slate.id, served_at=served_at,
        )
        db.add(impression)
        db.flush()
        db.add(Interaction(
            user_id=7, post_id=1, hour=12, engaged=True, source="observed",
            event_type="click", impression_id=impression.id,
            created_at=served_at + timedelta(seconds=5),
        ))
        db.add(Interaction(
            user_id=7, post_id=1, hour=12, hidden=True, source="observed",
            event_type="hide", impression_id=impression.id,
            created_at=served_at + timedelta(seconds=8),
        ))
        db.commit()

        trace = reconstruct_slate(db.get(FeedSlate, "slate-synthetic-1"))
        linked = db.query(Interaction).order_by(Interaction.id).all()
        assert trace["candidate_ids"] == [3, 1, 2]
        assert [(row["post_id"], row["rank"]) for row in trace["displayed"]] == [(1, 1), (3, 2)]
        assert trace["displayed"][0]["base_score"] == 0.9
        assert trace["served_at"] == served_at.isoformat()
        assert trace["selection_propensity"] is None
        assert [row.impression_id for row in linked] == [impression.id, impression.id]
        assert [(row.event_type, row.hidden) for row in linked] == [("click", False), ("hide", True)]
        assert resolve_impression_link(db, 7, 1, impression.id, served_at + timedelta(seconds=6)).id == impression.id
    engine.dispose()


def test_slate_rejects_duplicate_or_impossible_candidate_ids():
    snapshot = [{"post_id": 1}, {"post_id": 2}]
    with pytest.raises(ValueError, match="unique"):
        validate_slate_snapshot([1, 1], [1], [{"post_id": 1}, {"post_id": 1}])
    with pytest.raises(ValueError, match="subset"):
        validate_slate_snapshot([1, 2], [3], snapshot)
    with pytest.raises(ValueError, match="positive integers"):
        validate_slate_snapshot([0], [], [{"post_id": 0}])
    with pytest.raises(ValueError, match="exact order"):
        validate_slate_snapshot([1, 2], [1], list(reversed(snapshot)))


def test_outcome_link_rejects_unknown_mismatched_and_future_impressions():
    engine = _database()
    served_at = datetime(2026, 5, 1, 12, 0)
    with Session(engine) as db:
        db.add_all([
            User(id=1, username="one"), User(id=2, username="two"),
            Post(id=5, category="tech"), Post(id=6, category="news"),
        ])
        db.flush()
        impression = FeedImpression(user_id=1, post_id=5, rank=1, score=0.5,
                                    hour=12, served_at=served_at)
        db.add(impression)
        db.commit()
        with pytest.raises(LookupError):
            resolve_impression_link(db, 1, 5, 9999, served_at + timedelta(seconds=1))
        with pytest.raises(ValueError, match="user and item"):
            resolve_impression_link(db, 2, 5, impression.id, served_at + timedelta(seconds=1))
        with pytest.raises(ValueError, match="user and item"):
            resolve_impression_link(db, 1, 6, impression.id, served_at + timedelta(seconds=1))
        with pytest.raises(ValueError, match="cannot precede"):
            resolve_impression_link(db, 1, 5, impression.id, served_at - timedelta(seconds=1))
    engine.dispose()


def test_legacy_rows_migrate_to_unknown_links_without_fabricated_slates():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE interactions (id INTEGER PRIMARY KEY, engaged BOOLEAN)"))
        connection.execute(text("INSERT INTO interactions (id, engaged) VALUES (1, 1)"))
        connection.execute(text(
            "CREATE TABLE feed_impressions (id INTEGER PRIMARY KEY, user_id INTEGER, post_id INTEGER)"
        ))
        connection.execute(text(
            "INSERT INTO feed_impressions (id, user_id, post_id) VALUES (1, 10, 20)"
        ))

    # Normal startup creates the new empty slate table around old app tables.
    Base.metadata.create_all(engine)
    migrate_interaction_source(engine)
    migrate_exposure_logging(engine)
    migrate_exposure_logging(engine)
    with engine.connect() as connection:
        assert connection.execute(text(
            "SELECT source, impression_id, event_type, event_id, hidden FROM interactions WHERE id = 1"
        )).one() == ("legacy_unknown", None, None, None, None)
        assert connection.execute(text(
            "SELECT slate_id FROM feed_impressions WHERE id = 1"
        )).scalar_one() is None
        assert connection.execute(text("SELECT COUNT(*) FROM feed_slates")).scalar_one() == 0
        assert connection.execute(text(
            "SELECT COUNT(*) FROM preference_judgments"
        )).scalar_one() == 0
    engine.dispose()


def test_slate_primary_key_rejects_duplicate_exposure_ids():
    engine = _database()
    with Session(engine) as db:
        db.add(User(id=1, username="one"))
        db.flush()
        common = dict(
            id="same-slate", user_id=1, served_at=datetime(2026, 1, 1), hour=1,
            policy_version="policy", feature_schema_version=FEATURE_SCHEMA_VERSION,
            candidate_ids="[]", displayed_ids="[]", feature_snapshot="[]",
            context_snapshot="{}", selection_propensity=None,
        )
        db.add(FeedSlate(**common))
        db.commit()
        db.add(FeedSlate(**common))
        with pytest.raises(IntegrityError):
            db.commit()
    engine.dispose()
