import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import backend.main as api
from backend.db.database import Base, FeedImpression, FeedSlate, Interaction, Post, User


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all([
            User(id=1, username="api-user", chronotype="normal"),
            User(id=2, username="other-user", chronotype="normal"),
            Post(id=11, category="tech", quality=0.8, virality=0.2),
        ])
        db.flush()
        yield db
    engine.dispose()


@pytest.fixture
def quiet_side_effects(monkeypatch):
    monkeypatch.setattr(
        api, "get_ranking_service",
        lambda: SimpleNamespace(clock=SimpleNamespace(update=lambda *args: None)),
    )
    monkeypatch.setattr(api, "get_pipeline", lambda: SimpleNamespace(publish=lambda *args: None))
    monkeypatch.setattr(api, "get_ab_framework", lambda: SimpleNamespace(
        assign=lambda user_id: "control",
        record_interaction=lambda *args, **kwargs: None,
    ))
    monkeypatch.setattr(api, "get_sprt", lambda: SimpleNamespace(record=lambda *args: None))


def _serve(db, *, age=timedelta(minutes=1), user_id=1, post_id=11):
    served_at = datetime.utcnow() - age
    impression = FeedImpression(
        user_id=user_id, post_id=post_id, rank=1, score=0.7, hour=12,
        served_at=served_at,
    )
    db.add(impression)
    db.flush()
    return impression


def test_like_request_shape_links_rendered_impression_and_is_idempotent(
    db_session, quiet_side_effects
):
    impression = _serve(db_session)
    # Mirrors the JSON built by the UI card action, including retry key.
    payload = {
        "user_id": 1, "post_id": 11, "hour": 12, "event_type": "like",
        "liked": True, "engaged": True, "watch_time": 0,
        "impression_id": impression.id,
        "event_id": "171f425d-e233-46e7-935d-32f8c2d6f07c",
    }

    assert api.log_interaction(api.InteractionIn(**payload), db_session) == {"ok": True}
    assert api.log_interaction(api.InteractionIn(**payload), db_session) == {
        "ok": True, "duplicate": True,
    }
    rows = db_session.query(Interaction).all()
    assert len(rows) == 1
    assert rows[0].impression_id == impression.id
    assert rows[0].event_id == payload["event_id"]
    assert rows[0].event_type == "like" and rows[0].liked is True
    assert rows[0].created_at >= impression.served_at


def test_reused_event_id_with_different_payload_conflicts(db_session, quiet_side_effects):
    impression = _serve(db_session)
    event_id = "171f425d-e233-46e7-935d-32f8c2d6f07c"
    first = api.InteractionIn(
        user_id=1, post_id=11, hour=12, event_type="like", liked=True,
        engaged=True, impression_id=impression.id, event_id=event_id,
    )
    api.log_interaction(first, db_session)
    changed = api.InteractionIn(
        user_id=1, post_id=11, hour=12, event_type="hide", hidden=True,
        impression_id=impression.id, event_id=event_id,
    )
    with pytest.raises(HTTPException) as exc:
        api.log_interaction(changed, db_session)
    assert exc.value.status_code == 409
    assert db_session.query(Interaction).count() == 1


def test_stale_or_wrong_owner_exposures_are_rejected(db_session, quiet_side_effects):
    stale = _serve(db_session, age=timedelta(days=8))
    stale_request = api.InteractionIn(
        user_id=1, post_id=11, hour=12, event_type="like", liked=True,
        impression_id=stale.id, event_id="171f425d-e233-46e7-935d-32f8c2d6f07c",
    )
    with pytest.raises(HTTPException) as stale_exc:
        api.log_interaction(stale_request, db_session)
    assert stale_exc.value.status_code == 409

    fresh = _serve(db_session)
    wrong_owner = api.InteractionIn(
        user_id=2, post_id=11, hour=12, event_type="like", liked=True,
        impression_id=fresh.id, event_id="c3f35819-c7ad-4211-81e8-f67d47f9342c",
    )
    with pytest.raises(HTTPException) as owner_exc:
        api.log_interaction(wrong_owner, db_session)
    assert owner_exc.value.status_code == 422
    assert db_session.query(Interaction).count() == 0


def test_legacy_interaction_request_without_new_ids_remains_accepted(
    db_session, quiet_side_effects
):
    body = api.InteractionIn(
        user_id=1, post_id=11, hour=12, event_type="watch_10s", engaged=True,
    )
    assert api.log_interaction(body, db_session) == {"ok": True}
    row = db_session.query(Interaction).one()
    assert row.impression_id is None and row.event_id is None


def test_local_app_serves_feedback_enabled_source_over_stale_ignored_build():
    response = TestClient(api.app).get("/")
    assert response.status_code == 200
    assert "function PostCard({item, rank, userId, hour" in response.text
    assert 'event_type:"like"' in response.text
    assert "impression_id:item.impression_id" in response.text
    assert 'API+"/api/preference-judgments"' in response.text
    assert "label,event_id:judgmentEventIdRef.current" in response.text


def test_feed_response_to_ui_like_payload_to_stored_interaction(
    db_session, monkeypatch
):
    class CacheStats:
        hit = staticmethod(lambda: None)
        miss = staticmethod(lambda: None)

    class Observability:
        cache = CacheStats()
        record_feed_diversity = staticmethod(lambda *args: None)
        record_request = staticmethod(lambda *args, **kwargs: None)

    class RankingClock:
        affinity = staticmethod(lambda user_id, hour, category: 0.2)
        update = staticmethod(lambda *args: None)

    class RankingService:
        status = "test-ready"
        model_version = "test-model-v1"
        clock = RankingClock()
        rank_feed = staticmethod(lambda user_id, hour, chronotype, posts, top_k, variant, dow: [
            {**post, "score": 0.8, "score_engage": 0.8, "score_circ": 0.2,
             "explanation": {}}
            for post in posts[:top_k]
        ])

    class AB:
        assign = staticmethod(lambda user_id: "control")
        record_impression = staticmethod(lambda *args, **kwargs: None)
        record_interaction = staticmethod(lambda *args, **kwargs: None)

    monkeypatch.setattr(api, "get_observability", lambda: Observability())
    monkeypatch.setattr(api, "get_ranking_service", lambda: RankingService())
    monkeypatch.setattr(api, "get_neural_retrieval", lambda: SimpleNamespace(trained=False))
    monkeypatch.setattr(api, "get_ab_framework", lambda: AB())
    monkeypatch.setattr(api, "get_sprt", lambda: SimpleNamespace(record=lambda *args: None))
    monkeypatch.setattr(api, "get_pipeline", lambda: SimpleNamespace(publish=lambda *args: None))
    monkeypatch.setattr(api, "compute_feed_health", lambda *args: {
        "diversity_score": 0.5, "wellbeing_score": 0.5,
    })

    response = api.get_feed(
        user_id=1, hour=12, variant="control", use_neural=False,
        use_multitask=False, use_llm=False, record_impression=True,
        include_replay=False, db=db_session,
    )
    rendered_item = response["feed"][0]
    assert response["slate_id"]
    assert rendered_item["impression_id"]
    saved_slate = db_session.get(FeedSlate, response["slate_id"])
    assert json.loads(saved_slate.context_snapshot)["ranker_scoring_mode"] == "clock_fallback"
    assert json.loads(saved_slate.context_snapshot)["ranker_training_source"] == "not_applicable"
    exposure = db_session.query(FeedImpression).filter(
        FeedImpression.id == rendered_item["impression_id"]
    ).one()
    assert exposure.slate_id == response["slate_id"]
    assert exposure.post_id == rendered_item["id"]

    payload = {
        "user_id": response["user"]["id"], "post_id": rendered_item["id"],
        "hour": response["hour"], "event_type": "like", "liked": True,
        "engaged": True, "watch_time": 0, "impression_id": rendered_item["impression_id"],
        "event_id": "171f425d-e233-46e7-935d-32f8c2d6f07c",
    }
    api.log_interaction(api.InteractionIn(**payload), db_session)
    stored = db_session.query(Interaction).one()
    assert stored.impression_id == rendered_item["impression_id"] == exposure.id
    assert stored.post_id == rendered_item["id"]
