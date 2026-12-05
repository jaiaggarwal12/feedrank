from datetime import datetime, timedelta

import pytest

from ml.logged_slate_evaluation import evaluate_records


def _records(n=8):
    base = datetime(2026, 1, 1)
    slates, impressions, interactions, posts = [], [], [], []
    iid = 1
    for index in range(n):
        served = base + timedelta(days=index * 8)
        slate_id = f"s{index}"
        user_id = 100 + index % 3
        slates.append({
            "id": slate_id, "user_id": user_id, "served_at": served,
            "feature_schema_version": "feedrank-serving-features-v1",
            "candidate_ids": [1, 2], "displayed_ids": [1, 2],
            "feature_snapshot": [{"post_id": 1}, {"post_id": 2}],
            "context_snapshot": {"ranker_scoring_mode": "learned_binary",
                                 "ranker_training_source": "synthetic"},
        })
        impressions.extend([
            {"id": iid, "slate_id": slate_id, "user_id": user_id, "post_id": 1,
             "rank": 1, "score_engage": 0.9},
            {"id": iid + 1, "slate_id": slate_id, "user_id": user_id, "post_id": 2,
             "rank": 2, "score_engage": 0.1},
        ])
        interactions.extend([
            {"impression_id": iid, "source": "observed", "engaged": True,
             "created_at": served + timedelta(hours=1)},
            {"impression_id": iid + 1, "source": "observed", "engaged": False,
             "created_at": served + timedelta(hours=1)},
        ])
        iid += 2
    posts.extend([
        {"id": 1, "created_at": base - timedelta(days=20)},
        {"id": 2, "created_at": base - timedelta(days=10)},
    ])
    return slates, impressions, interactions, posts


def test_logged_scores_compare_on_mature_chronological_displayed_slates():
    records = _records()
    first = evaluate_records(*records, as_of=datetime(2026, 5, 1), seed=17,
                             test_fraction=0.25, ks=(1,), bootstrap_reps=25)
    second = evaluate_records(*records, as_of=datetime(2026, 5, 1), seed=17,
                              test_fraction=0.25, ks=(1,), bootstrap_reps=25)

    assert first["status"] == "ok"
    assert first["split"]["strategy"] == "chronological_timestamp_groups"
    assert first["split"]["train_slates"] == 6
    assert first["split"]["test_slates"] == 2
    assert first["split"]["train_end"] < first["split"]["test_start"]
    assert first["split"]["baseline_history_slates"] == 6
    assert first["policies"]["ranker"]["@1"]["recall"] == 1.0
    assert first["policies"]["ranker"]["@1"]["ndcg"] == 1.0
    assert first["policies"]["ranker"]["@1"]["mrr"] == 1.0
    assert first["cohort_counts"]["ranker_training_sources"] == {"synthetic": 8}
    assert first["policies"]["ranker"]["@1"]["user_cluster_95pct_ci"] == second[
        "policies"]["ranker"]["@1"]["user_cluster_95pct_ci"]
    assert "causal lift/IPS" in first["scope_limit"]


def test_unknown_fallback_synthetic_and_unmatured_slates_are_excluded():
    slates, impressions, interactions, posts = _records(4)
    slates[0]["context_snapshot"] = {"ranker_scoring_mode": "clock_fallback"}
    slates[1]["context_snapshot"] = {}  # old row: model mode unknown
    interactions[0]["source"] = "synthetic_simulation"
    result = evaluate_records(slates, impressions, interactions, posts,
                              as_of=datetime(2026, 1, 5), test_fraction=0.5,
                              ks=(1,), bootstrap_reps=0)
    assert result["cohort_counts"]["excluded_slates"]["not_verified_learned_binary"] == 2
    assert result["cohort_counts"]["excluded_slates"]["outcome_window_not_mature"] == 2
    assert result["status"] == "insufficient_temporal_data"


def test_missing_candidate_feedback_is_unknown_not_a_negative_label():
    slates, impressions, interactions, posts = _records(4)
    interactions = [event for event in interactions if event["impression_id"] % 2 == 1]
    result = evaluate_records(slates, impressions, interactions, posts,
                              as_of=datetime(2026, 5, 1), test_fraction=0.5,
                              ks=(1,), bootstrap_reps=0)
    assert result["cohort_counts"]["excluded_slates"]["incomplete_candidate_outcomes"] == 4
    assert result["cohort_counts"]["eligible_mature_slates"] == 0
    assert result["status"] == "insufficient_temporal_data"


def test_synthetic_linked_outcome_excludes_slate_instead_of_becoming_a_label():
    slates, impressions, interactions, posts = _records(6)
    for event in interactions[:2]:
        event["source"] = "synthetic_simulation"
    result = evaluate_records(slates, impressions, interactions, posts,
                              as_of=datetime(2026, 5, 1), test_fraction=0.34,
                              ks=(1,), bootstrap_reps=0)
    assert result["cohort_counts"]["excluded_slates"]["non_observed_outcome_provenance"] == 1
    assert result["cohort_counts"]["eligible_mature_slates"] == 5


def test_display_order_mismatch_is_not_silently_scored():
    slates, impressions, interactions, posts = _records(4)
    # rank 2 appears before rank 1 only through a duplicated/invalid position.
    impressions[0]["rank"] = 3
    result = evaluate_records(slates, impressions, interactions, posts,
                              as_of=datetime(2026, 2, 1), test_fraction=0.5,
                              ks=(1,), bootstrap_reps=0)
    assert result["cohort_counts"]["excluded_slates"]["displayed_impression_mismatch"] == 1


def test_duplicate_ids_and_invalid_small_splits_fail_closed():
    slates, impressions, interactions, posts = _records(4)
    slates[1]["id"] = slates[0]["id"]
    with pytest.raises(ValueError, match="duplicate slate_id"):
        evaluate_records(slates, impressions, interactions, posts,
                         as_of=datetime(2026, 5, 1), ks=(1,), bootstrap_reps=0)
    with pytest.raises(ValueError, match="strictly between"):
        evaluate_records(*_records(4), as_of=datetime(2026, 5, 1), test_fraction=1,
                         ks=(1,), bootstrap_reps=0)
