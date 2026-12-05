from ml.evaluation import (
    binary_metrics,
    chronological_split,
    chronological_train_validation_test_split,
    grouped_ranking_metrics,
    interaction_sources,
    replay_event_features,
    source_counts,
)


def test_chronological_split_is_deterministic():
    rows = [{"created_at": f"2026-01-0{i}T00:00:00", "id": i} for i in [3, 1, 2, 4, 5]]
    train, test, info = chronological_split(rows, timestamp_getter=lambda row: row["created_at"])
    assert [row["id"] for row in train] == [1, 2, 3, 4]
    assert [row["id"] for row in test] == [5]
    assert info["strategy"] == "chronological_timestamp"


def test_metrics_are_bounded_and_grouped():
    binary = binary_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert 0.0 <= binary["auc"] <= 1.0
    ranking = grouped_ranking_metrics([1, 0, 0, 1], [0.9, 0.8, 0.2, 0.1], [1, 1, 2, 2], k=2)
    assert 0.0 <= ranking["ndcg_at_2"] <= 1.0
    assert 0.0 <= ranking["map_at_2"] <= 1.0


def test_three_way_split_keeps_equal_timestamps_together_and_reserves_final_test():
    rows = [
        {"id": i, "created_at": f"2026-01-{day:02d}T00:00:00"}
        for day, count in enumerate([2, 2, 2, 2, 2, 2, 2, 2, 2, 2], start=1)
        for i in range(count)
    ]
    train, validation, test, info = chronological_train_validation_test_split(
        rows, timestamp_getter=lambda row: row["created_at"]
    )

    assert train and validation and test
    assert [row["created_at"] for row in train] == sorted(row["created_at"] for row in train)
    assert train[-1]["created_at"] < validation[0]["created_at"]
    assert validation[-1]["created_at"] < test[0]["created_at"]
    assert info["n_test"] == len(test)
    assert info["n_validation"] == len(validation)
    assert info["strategy"] == "chronological_timestamp"


def test_event_replay_features_precede_outcomes_and_batch_timestamp_ties():
    rows = [
        {"id": 2, "created_at": "2026-01-01T00:00:00", "label": 1},
        {"id": 1, "created_at": "2026-01-01T00:00:00", "label": 1},
        {"id": 3, "created_at": "2026-01-02T00:00:00", "label": 0},
        {"id": 4, "created_at": "2026-01-03T00:00:00", "label": 1},
    ]
    state = {"history": 0}
    ordered, features = replay_event_features(
        rows,
        state,
        lambda batch, current: [{"id": row["id"], "prior": current["history"]} for row in batch],
        lambda row, current: current.__setitem__("history", current["history"] + row["label"]),
        timestamp_getter=lambda row: row["created_at"],
    )

    assert [row["id"] for row in ordered] == [2, 1, 3, 4]
    assert [row["prior"] for row in features] == [0, 0, 2, 2]
    assert state["history"] == 3

    changed = [dict(row, label=0) for row in rows]
    _, changed_features = replay_event_features(
        changed,
        {"history": 0},
        lambda batch, current: [current["history"] for _ in batch],
        lambda row, current: current.__setitem__("history", current["history"] + row["label"]),
        timestamp_getter=lambda row: row["created_at"],
    )
    assert changed_features[:2] == [0, 0]
    assert features[0]["prior"] == changed_features[0]


def test_training_cohorts_never_silently_include_observed_or_unknown_rows():
    class Row:
        def __init__(self, source):
            self.source = source

    rows = [(Row(source), None, None) for source in
            ["synthetic_seed", "synthetic_simulation", "observed", "legacy_unknown"]]
    assert set(interaction_sources("synthetic")) == {"synthetic_seed", "synthetic_simulation"}
    assert set(interaction_sources("observed")) == {"observed"}
    assert source_counts(rows) == {
        "synthetic_seed": 1,
        "synthetic_simulation": 1,
        "observed": 1,
        "legacy_unknown": 1,
    }


def test_legacy_interaction_table_migration_is_idempotent_and_conservative():
    from sqlalchemy import create_engine, text
    from backend.db.database import migrate_interaction_source

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE interactions (id INTEGER PRIMARY KEY, engaged BOOLEAN)"))
        connection.execute(text("INSERT INTO interactions (id, engaged) VALUES (1, 1)"))

    migrate_interaction_source(engine)
    migrate_interaction_source(engine)
    synthetic_sources = interaction_sources("synthetic")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT source FROM interactions WHERE id = 1")).scalar_one() == "legacy_unknown"
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO interactions (id, engaged, source) VALUES "
            "(2, 1, 'synthetic_seed'), (3, 1, 'synthetic_simulation'), "
            "(4, 1, 'observed')"
        ))
    with engine.connect() as connection:
        selected = connection.execute(
            text("SELECT source FROM interactions WHERE source IN (:seed, :simulation) ORDER BY id"),
            {"seed":synthetic_sources[0], "simulation":synthetic_sources[1]},
        ).scalars().all()
        assert selected == ["synthetic_seed", "synthetic_simulation"]
    engine.dispose()
