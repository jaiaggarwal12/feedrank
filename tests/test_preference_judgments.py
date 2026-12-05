import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import Session

import backend.main as api
from backend.db.database import (
    Base, FeedImpression, FeedSlate, Interaction, Post, PreferenceJudgment, User,
)
from backend.db.exposure import FEATURE_SCHEMA_VERSION
from ml.logged_slate_evaluation import (
    _export_payload, _load_local_export, _records_from_sqlite, _write_local_export,
    evaluate_records,
)


FIXTURE = Path(__file__).parent / "fixtures" / "preference_judgment_request.json"


def _single_exposure():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = Session(engine)
    served = datetime.utcnow() - timedelta(minutes=1)
    db.add_all([User(id=1, username="person-a"), Post(id=11, category="tech", created_at=served-timedelta(days=1))])
    db.flush()
    slate = FeedSlate(
        id="slate-one", user_id=1, served_at=served, hour=12,
        policy_version="binary:test-model", feature_schema_version=FEATURE_SCHEMA_VERSION,
        candidate_ids=json.dumps([11]), displayed_ids=json.dumps([11]),
        feature_snapshot=json.dumps([{"post_id": 11, "category": "tech", "quality": 0.8,
                                      "virality": 0.2, "score_engage": 0.7}]),
        context_snapshot=json.dumps({"ranker_scoring_mode": "learned_binary",
                                     "ranker_training_source": "observed"}),
        selection_propensity=None,
    )
    db.add(slate)
    db.flush()
    impression = FeedImpression(user_id=1, post_id=11, rank=1, score=0.7,
                                score_engage=0.7, hour=12, slate_id=slate.id,
                                served_at=served)
    db.add(impression)
    db.commit()
    return engine, db, slate, impression


def test_ui_payload_records_explicit_preference_separate_from_engagement(monkeypatch):
    engine, db, _, impression = _single_exposure()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    body = dict(fixture["payload"], impression_id=impression.id)
    monkeypatch.setitem(api.app.dependency_overrides, api.get_db, lambda: db)
    client = TestClient(api.app)
    response = client.post("/api/preference-judgments", json=body)
    assert response.status_code == 200
    assert response.json()["source"] == "explicit_user_preference"
    row = db.query(PreferenceJudgment).one()
    assert row.label == "positive"
    assert row.source == "explicit_user_preference"
    assert row.user_id == impression.user_id and row.post_id == impression.post_id
    assert row.impression_id == impression.id and row.slate_id == impression.slate_id
    assert db.query(Interaction).count() == 0

    retry = client.post("/api/preference-judgments", json=body)
    assert retry.status_code == 200 and retry.json()["duplicate"] is True
    # A second event ID for the same impression/label is also an idempotent retry.
    retry_with_new_id = client.post("/api/preference-judgments", json={
        **body, "event_id": "38c17265-4ce8-4ce9-9afc-013190cb64b8"})
    assert retry_with_new_id.status_code == 200 and retry_with_new_id.json()["duplicate"] is True
    assert db.query(PreferenceJudgment).count() == 1
    conflict = client.post("/api/preference-judgments", json={**body, "label": "negative"})
    assert conflict.status_code == 409

    source = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'API+"/api/preference-judgments"' in source
    assert "impression_id:item.impression_id" in source
    assert "label,event_id:judgmentEventIdRef.current" in source
    assert "not a click" in source
    db.close()
    engine.dispose()


def test_preference_endpoint_rejects_wrong_owner_unknown_stale_and_unslated_rows():
    engine, db, slate, impression = _single_exposure()
    db.add(User(id=2, username="person-b"))
    db.flush()
    request = {"user_id": 2, "post_id": impression.post_id,
               "impression_id": impression.id, "label": "positive",
               "event_id": "94801c34-7a94-4ed4-92ea-a7cf8153c46a"}
    with pytest.raises(api.HTTPException) as wrong_owner:
        api.record_preference_judgment(api.PreferenceJudgmentIn(**request), db)
    assert wrong_owner.value.status_code == 422

    request.update(user_id=1, impression_id=9999,
                   event_id="c75a984a-7f62-465d-8b8e-d56c07531f32")
    with pytest.raises(api.HTTPException) as unknown:
        api.record_preference_judgment(api.PreferenceJudgmentIn(**request), db)
    assert unknown.value.status_code == 404

    stale_time = datetime.utcnow() - timedelta(days=9)
    stale_slate = FeedSlate(
        id="slate-stale", user_id=1, served_at=stale_time, hour=12,
        policy_version="binary:test", feature_schema_version=FEATURE_SCHEMA_VERSION,
        candidate_ids="[11]", displayed_ids="[11]", feature_snapshot='[{"post_id": 11}]',
        context_snapshot='{"ranker_scoring_mode":"learned_binary"}',
        selection_propensity=None,
    )
    db.add(stale_slate)
    db.flush()
    stale = FeedImpression(user_id=1, post_id=11, rank=1, score=0.5, hour=12,
                           slate_id=stale_slate.id, served_at=stale_time)
    db.add(stale)
    db.commit()
    request.update(impression_id=stale.id, event_id="01d79abd-7e72-4742-9ac6-d76f6b036fe0")
    with pytest.raises(api.HTTPException) as stale_error:
        api.record_preference_judgment(api.PreferenceJudgmentIn(**request), db)
    assert stale_error.value.status_code == 409

    legacy = FeedImpression(user_id=1, post_id=11, rank=1, score=0.5, hour=12,
                            served_at=datetime.utcnow())
    db.add(legacy)
    db.commit()
    request.update(impression_id=legacy.id, event_id="43a9acb1-f8ef-4da0-bfa7-9d719b7bb03f")
    with pytest.raises(api.HTTPException) as no_slate:
        api.record_preference_judgment(api.PreferenceJudgmentIn(**request), db)
    assert no_slate.value.status_code == 409
    assert db.query(PreferenceJudgment).count() == 0
    db.close()
    engine.dispose()


def test_local_preference_export_roundtrips_to_separate_temporal_diagnostic(tmp_path):
    db_path = tmp_path / "fixture.sqlite"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    start = datetime(2026, 1, 1)
    with Session(engine) as db:
        db.add_all([
            User(id=1, username="fixture-a"), User(id=2, username="fixture-b"),
            User(id=3, username="fixture-c"),
            Post(id=11, category="tech", created_at=start-timedelta(days=30)),
            Post(id=12, category="news", created_at=start-timedelta(days=20)),
        ])
        db.flush()
        for index in range(8):
            served = start + timedelta(days=index * 8)
            slate_id = f"fixture-slate-{index}"
            user_id = index % 3 + 1
            slate = FeedSlate(
                id=slate_id, user_id=user_id, served_at=served, hour=12,
                policy_version="binary:fixture-model", feature_schema_version=FEATURE_SCHEMA_VERSION,
                candidate_ids="[11, 12]", displayed_ids="[11, 12]",
                feature_snapshot='[{"post_id":11},{"post_id":12}]',
                context_snapshot=json.dumps({"ranker_scoring_mode": "learned_binary",
                                             "ranker_training_source": "synthetic_fixture"}),
                selection_propensity=None,
            )
            db.add(slate)
            db.flush()
            first = FeedImpression(user_id=user_id, post_id=11, rank=1, score=0.9,
                                   score_engage=0.9, hour=12, slate_id=slate_id, served_at=served)
            second = FeedImpression(user_id=user_id, post_id=12, rank=2, score=0.1,
                                    score_engage=0.1, hour=12, slate_id=slate_id, served_at=served)
            db.add_all([first, second])
            db.flush()
            db.add_all([
                PreferenceJudgment(user_id=user_id, post_id=11, impression_id=first.id,
                    slate_id=slate_id, label="positive", source="explicit_user_preference",
                    event_id=f"00000000-0000-4000-8000-{index:012d}",
                    created_at=served+timedelta(hours=1)),
                PreferenceJudgment(user_id=user_id, post_id=12, impression_id=second.id,
                    slate_id=slate_id, label="negative", source="explicit_user_preference",
                    event_id=f"00000000-0000-4000-9000-{index:012d}",
                    created_at=served+timedelta(hours=1)),
            ])
        db.commit()
    engine.dispose()

    records = _records_from_sqlite(db_path, "explicit_preference")
    export = _export_payload(records, "explicit_preference")
    target = _write_local_export(tmp_path / "data" / "preference-slate-export.json",
                                 export, data_root=tmp_path / "data")
    loaded = _load_local_export(target)
    result = evaluate_records(
        loaded["slates"], loaded["impressions"], loaded["interactions"], loaded["posts"],
        preference_judgments=loaded["preference_judgments"],
        label_source=loaded["label_source"], as_of=datetime(2026, 5, 1),
        test_fraction=0.25, ks=(1,), seed=42, bootstrap_reps=20,
    )
    assert len(loaded["preference_judgments"]) == 16
    assert loaded["interactions"] == []
    assert result["label_source"] == "explicit_preference"
    assert result["cohort_counts"]["eligible_mature_slates"] == 8
    assert result["policies"]["ranker"]["@1"]["ndcg"] == 1.0
    assert "not model ground truth" in result["scope_limit"]
    assert result["cohort_counts"]["ranker_training_sources"] == {"synthetic_fixture": 8}
    with pytest.raises(ValueError, match="inside ignored local directory"):
        _write_local_export(tmp_path / "outside.json", export, data_root=tmp_path / "data")
