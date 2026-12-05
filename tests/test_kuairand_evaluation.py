import copy
from datetime import date

import pandas as pd
import pytest

from ml.kuairand_evaluation import (
    ReplayState,
    _binary_scores,
    _features_and_replay,
    evaluate_observed_exposures,
    load_random_exposures,
)


def small_events():
    rows = []
    # Six timestamp groups with a balanced pair of observed outcomes per time.
    for group in range(6):
        timestamp = 1_650_000_000_000 + group * 60_000
        rows.extend([
            {"user_id": 1 + (group % 3), "video_id": 10 + (group % 4), "date": 20220415,
             "time_ms": timestamp, "is_click": 1, "is_rand": 1, "tab": 1},
            {"user_id": 4 + (group % 3), "video_id": 20 + (group % 4), "date": 20220415,
             "time_ms": timestamp, "is_click": 0, "is_rand": 1, "tab": 1},
        ])
    return pd.DataFrame(rows)


def uploads_for(events):
    return {int(video): date(2020, 1, 1).toordinal() for video in events["video_id"].unique()}


def test_same_timestamp_events_share_prior_features_before_either_outcome_updates_state():
    events = pd.DataFrame([
        {"user_id": 1, "video_id": 7, "date": 20220415, "time_ms": 1_650_000_000_000, "is_click": 1},
        {"user_id": 1, "video_id": 8, "date": 20220415, "time_ms": 1_650_000_000_000, "is_click": 0},
    ])
    state = ReplayState()
    features, _ = _features_and_replay(events, {7: date(2020, 1, 1).toordinal(), 8: date(2020, 1, 1).toordinal()},
                                       state, 0, len(events))
    assert features[0, 0] == features[1, 0]
    assert state.exposures == 2
    assert state.clicks == 1


def test_event_evaluator_is_deterministic_chronological_and_explicitly_not_slate_ranking():
    events = small_events().sample(frac=1, random_state=12).reset_index(drop=True)
    first = evaluate_observed_exposures(events, uploads_for(events), seed=7, bootstrap_reps=20)
    second = evaluate_observed_exposures(events, uploads_for(events), seed=7, bootstrap_reps=20)
    assert first == second
    assert first["split"]["strategy"] == "chronological_timestamp_groups"
    assert first["split"]["train_end_ms"] < first["split"]["test_start_ms"]
    assert first["split"]["n_time_groups"] == 6
    assert first["source_counts"]["events"] == 12
    assert first["source_counts"]["train"]["rows"] == first["split"]["n_train"]
    assert first["source_counts"]["validation"]["rows"] == first["split"]["n_validation"]
    assert first["source_counts"]["test"]["rows"] == first["split"]["n_test"]
    assert first["source_counts"]["train"]["is_click_1"] + first["source_counts"]["train"]["is_click_0"] == first["split"]["n_train"]
    assert first["candidate_construction"].startswith("No slate")
    assert "no impression_id" in " ".join(first["limits"])
    assert set(first["policies"]) == {
        "prior_item_popularity", "prior_user_item_ema", "video_recency",
        "learned_temporal_event_logistic",
    }
    for policy in first["policies"].values():
        assert 0 <= policy["test"]["roc_auc"] <= 1
        assert 0 <= policy["test"]["pr_auc_average_precision"] <= 1
        assert policy["test"]["confidence_intervals"]["method"] == "user_cluster_percentile_bootstrap"


def test_outcomes_at_a_test_timestamp_cannot_change_that_batch_features():
    original = small_events()
    changed = copy.deepcopy(original)
    # Test starts at group 5 (timestamp index 5); alter only labels in that group.
    changed.loc[changed["time_ms"] == 1_650_000_300_000, "is_click"] = 0
    split = evaluate_observed_exposures(original, uploads_for(original), seed=4, bootstrap_reps=0)["split"]
    cut = split["n_train"]
    state_a = ReplayState()
    state_b = ReplayState()
    _features_and_replay(original, uploads_for(original), state_a, 0, cut)
    _features_and_replay(changed, uploads_for(changed), state_b, 0, cut)
    x_a, _ = _features_and_replay(original, uploads_for(original), state_a, cut, len(original))
    x_b, _ = _features_and_replay(changed, uploads_for(changed), state_b, cut, len(changed))
    assert (x_a == x_b).all()


def test_duplicate_event_keys_and_nonrandom_or_multitab_data_are_rejected():
    events = small_events()
    duplicate = pd.concat([events, events.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="ambiguous duplicate"):
        evaluate_observed_exposures(duplicate, uploads_for(events))
    nonrandom = events.copy()
    nonrandom.loc[0, "is_rand"] = 0
    with pytest.raises(ValueError, match="is_rand=1"):
        evaluate_observed_exposures(nonrandom, uploads_for(events))
    multitabs = events.copy()
    multitabs.loc[0, "tab"] = 2
    with pytest.raises(ValueError, match="one tab at a time"):
        evaluate_observed_exposures(multitabs, uploads_for(events))


def test_missing_catalog_date_is_neutral_for_recency_and_future_upload_fails():
    events = small_events()
    uploads = uploads_for(events)
    uploads.pop(int(events.iloc[0]["video_id"]))
    result = evaluate_observed_exposures(events, uploads, bootstrap_reps=0)
    assert "video_recency" in result["policies"]
    future = uploads_for(events)
    future[int(events.iloc[0]["video_id"])] = date(2023, 1, 1).toordinal()
    with pytest.raises(ValueError, match="precedes catalog upload_dt"):
        evaluate_observed_exposures(events, future, bootstrap_reps=0)


def test_loader_sorts_and_filters_tab_without_fabricating_negative_rows(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(
        "user_id,video_id,date,time_ms,is_click,is_rand,tab\n"
        "2,10,20220415,20,0,1,1\n"
        "1,11,20220415,10,1,1,1\n"
        "3,12,20220415,30,1,1,2\n",
        encoding="utf-8",
    )
    frame = load_random_exposures(log, tab=1)
    assert frame["time_ms"].tolist() == [10, 20]
    assert frame["is_click"].tolist() == [1, 0]
    assert frame["is_rand"].tolist() == [1, 1]


def test_binary_metric_baseline_parity_for_perfect_ordering():
    result = _binary_scores(pd.Series([0, 1, 0, 1]).to_numpy(),
                            pd.Series([0.1, 0.9, 0.2, 0.8]).to_numpy(), probability=True)
    assert result["roc_auc"] == 1.0
    assert result["pr_auc_average_precision"] == 1.0
    assert result["log_loss"] is not None
    assert result["brier_score"] is not None
