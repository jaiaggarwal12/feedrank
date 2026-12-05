import copy
import json
import pytest

from ml.mind_import import convert_mind_small, main as mind_import_main
from ml.multitask_ranker import CounterfactualEvaluator
from ml.offline_evaluation import (
    DEFAULT_FIXTURE,
    FEEDRANK_POLICY,
    evaluate_dataset,
)


def fixture_data():
    return json.loads(DEFAULT_FIXTURE.read_text(encoding="utf-8"))


def test_fixture_evaluation_is_deterministic_and_reports_temporal_source_metrics():
    data = fixture_data()
    first = evaluate_dataset(data, seed=19, include_rankings=True)
    second = evaluate_dataset(data, seed=19, include_rankings=True)

    assert first == second
    assert first["status"] == "ok"
    assert first["split"]["strategy"] == "chronological_timestamp_groups"
    assert first["split"]["train_end"] < first["split"]["test_start"]
    assert first["source_counts"]["manual_synthetic_fixture"]["impressions"] == 9
    assert first["source_counts"]["manual_synthetic_fixture"]["unique_users"] == 3
    assert first["split"]["n_test"] == 3
    assert set(first["policies"]) == {FEEDRANK_POLICY, "popularity", "recency"}
    for metrics in first["policies"].values():
        assert 0 <= metrics["recall@3"] <= 1
        assert 0 <= metrics["ndcg@3"] <= 1
        assert 0 <= metrics["catalog_coverage@3"] <= 1
        assert "freshness_timestamp_coverage@3" in metrics
    assert "not causal lift" in first["claim_limit"]


def test_simultaneous_impressions_share_pre_event_state_and_test_outcomes_do_not_rewrite_their_rankings():
    original = fixture_data()
    changed = copy.deepcopy(original)
    for row in changed["impressions"]:
        if row["impression_id"] == "i7a":
            row["candidates"][0]["clicked"] = False

    before = evaluate_dataset(original, include_rankings=True)
    after = evaluate_dataset(changed, include_rankings=True)
    for policy in before["rankings"]:
        first_batch_before = [row for row in before["rankings"][policy] if row["impression_id"].startswith("i7")]
        first_batch_after = [row for row in after["rankings"][policy] if row["impression_id"].startswith("i7")]
        assert first_batch_before == first_batch_after
    # The later i8 slate may legitimately see the completed i7 outcomes.
    assert before["evaluation_mode"].startswith("prequential")


def test_empty_and_single_timestamp_inputs_return_explicit_statuses():
    empty = evaluate_dataset({"cohort_source": "empty_test_fixture", "items": [], "impressions": []})
    assert empty["status"] == "empty_dataset"
    with pytest.raises(ValueError, match="cohort_source is required"):
        evaluate_dataset({"items": [], "impressions": []})
    with pytest.raises(ValueError, match="test_fraction must be"):
        evaluate_dataset(fixture_data(), test_fraction=1.0)
    one_time = fixture_data()
    one_time["impressions"] = one_time["impressions"][:2]
    one_time["impressions"][1]["timestamp"] = one_time["impressions"][0]["timestamp"]
    small = evaluate_dataset(one_time)
    assert small["status"] == "insufficient_distinct_timestamps"


def test_empty_candidate_slate_is_counted_but_does_not_create_click_metrics():
    data = {
        "cohort_source": "empty_slate_test_fixture",
        "items": [{"item_id": "a", "category": "tech", "created_at": None}],
        "impressions": [
            {"impression_id": "train", "user_id": "u", "timestamp": "2026-01-01T00:00:00Z",
             "candidates": [{"item_id": "a", "clicked": True}]},
            {"impression_id": "empty-test", "user_id": "u", "timestamp": "2026-01-02T00:00:00Z",
             "candidates": []},
        ],
    }
    result = evaluate_dataset(data, test_fraction=0.5, ks=(1,))
    assert result["status"] == "ok"
    for metrics in result["policies"].values():
        assert metrics["test_impressions"] == 1
        assert metrics["positive_slates"] == 0
        assert metrics["clicked_candidates"] == 0
        assert metrics["recall@1"] is None
        assert metrics["ndcg@1"] is None
        assert metrics["catalog_coverage@1"] == 0


def test_timestamp_offsets_group_same_instant_and_missing_timestamps_fail():
    data = {
        "cohort_source": "timezone_test_fixture",
        "items": [{"item_id": "a", "category": "tech", "created_at": None}],
        "impressions": [
            {"impression_id": "offset", "user_id": "u", "timestamp": "2026-01-01T10:00:00+02:00",
             "candidates": [{"item_id": "a", "clicked": True}]},
            {"impression_id": "utc", "user_id": "v", "timestamp": "2026-01-01T08:00:00Z",
             "candidates": [{"item_id": "a", "clicked": False}]},
            {"impression_id": "later", "user_id": "u", "timestamp": "2026-01-02T08:00:00Z",
             "candidates": [{"item_id": "a", "clicked": False}]},
        ],
    }
    result = evaluate_dataset(data, test_fraction=0.5, ks=(1,))
    assert result["split"]["n_time_groups"] == 2
    assert result["split"]["n_train"] == 2
    assert result["split"]["n_test"] == 1
    data["impressions"][0]["timestamp"] = None
    with pytest.raises(ValueError, match="timestamp must be an ISO-8601 string"):
        evaluate_dataset(data, test_fraction=0.5, ks=(1,))


def test_exact_duplicate_candidates_are_dropped_but_conflicting_labels_fail():
    data = fixture_data()
    data["impressions"][0]["candidates"].append(dict(data["impressions"][0]["candidates"][0]))
    result = evaluate_dataset(data)
    assert result["duplicate_candidates_dropped"] == 1
    assert result["source_counts"]["manual_synthetic_fixture"]["candidate_exposures"] == 54

    data["impressions"][0]["candidates"].append({"item_id": "p1", "clicked": False})
    with pytest.raises(ValueError, match="conflicting duplicate"):
        evaluate_dataset(data)


def test_future_catalog_items_do_not_enter_temporal_coverage_denominator():
    data = fixture_data()
    data["items"].append({"item_id": "future", "category": "news", "created_at": "2026-01-09T00:00:00Z"})
    result = evaluate_dataset(data)
    assert result["policies"]["popularity"]["catalog_size"] == 6
    assert result["policies"]["popularity"]["catalog_denominator"].startswith("union of items available")


def test_popularity_and_recency_match_when_both_have_no_prior_signal():
    data = {
        "cohort_source": "small_test_fixture",
        "items": [{"item_id": key, "category": category, "created_at": None} for key, category in
                  (("a", "tech"), ("b", "news"), ("c", "fitness"))],
        "impressions": [
            {"impression_id": "train", "user_id": "u", "timestamp": "2026-01-01T00:00:00Z",
             "candidates": [{"item_id": "a", "clicked": False}]},
            {"impression_id": "test1", "user_id": "u", "timestamp": "2026-01-02T00:00:00Z",
             "candidates": [{"item_id": "b", "clicked": True}, {"item_id": "c", "clicked": False}]},
            {"impression_id": "test2", "user_id": "u", "timestamp": "2026-01-03T00:00:00Z",
             "candidates": [{"item_id": "b", "clicked": False}, {"item_id": "c", "clicked": True}]},
        ],
    }
    result = evaluate_dataset(data, test_fraction=0.5, include_rankings=True)
    popularity = result["rankings"]["popularity"][0]["top_item_ids"]
    recency = result["rankings"]["recency"][0]["top_item_ids"]
    assert popularity == recency


def test_score_ratio_endpoint_diagnostic_is_explicitly_not_ips_or_lift():
    evaluator = CounterfactualEvaluator()
    result = evaluator.estimate(
        [{"post_id": 1, "engaged": True}, {"post_id": 2, "engaged": False}],
        {1: 0.8, 2: 0.3},
        {1: 0.5, 2: 0.5},
    )
    assert result["method"] == "clipped_model_score_ratio_heuristic"
    assert result["valid_ips"] is False
    assert result["score_ratio_weighted_engagement"] == 0.8
    assert result["observed_engagement_rate"] == 0.5
    assert "not IPS" in result["claim_limit"]
    assert "ips_estimate" not in result


def test_mind_import_requires_local_explicit_files_and_maps_news_without_fake_freshness(tmp_path):
    news = tmp_path / "news.tsv"
    behaviors = tmp_path / "behaviors.tsv"
    news.write_text("N1\tnews\tworld\tTitle\tAbstract\turl\t[]\t[]\nN2\tnews\tworld\tT\tA\tu\t[]\t[]\n", encoding="utf-8")
    behaviors.write_text("1\tU1\t11/15/2019 9:00:00 AM\t\tN1-1 N2-0\n", encoding="utf-8")

    data = convert_mind_small(news, behaviors, limit=1)
    assert data["cohort_source"] == "mind_small_train_user_supplied"
    assert data["impressions"][0]["candidates"] == [
        {"item_id": "N1", "clicked": True}, {"item_id": "N2", "clicked": False}
    ]
    assert all(item["category"] == "news" and item["created_at"] is None for item in data["items"])


def test_mind_import_cli_writes_an_evaluable_synthetic_validation_fixture(tmp_path):
    news = tmp_path / "news.tsv"
    behaviors = tmp_path / "behaviors.tsv"
    output = tmp_path / "evaluation.json"
    news.write_text(
        "N1\tnews\tworld\tTitle\tAbstract\turl\t[]\t[]\n"
        "N2\tnews\tworld\tT\tA\tu\t[]\t[]\n",
        encoding="utf-8",
    )
    behaviors.write_text(
        "1\tU1\t11/15/2019 9:00:00 AM\t\tN1-1 N2-0\n"
        "2\tU1\t11/15/2019 10:00:00 AM\tN1\tN1-0 N2-1\n"
        "3\tU2\t11/15/2019 11:00:00 AM\t\tN2-1 N1-0\n",
        encoding="utf-8",
    )

    # These temporary TSVs are synthetic and do not contain MIND data.
    assert mind_import_main([
        "--news", str(news), "--behaviors", str(behaviors), "--output", str(output),
        "--split", "validation", "--confirm-research-license",
    ]) == 0
    result = evaluate_dataset(json.loads(output.read_text(encoding="utf-8")))
    assert result["cohort_source"] == "mind_small_validation_user_supplied"
    assert result["status"] == "ok"
    assert result["split"]["n_test"] == 1
    assert "history column is not used" in result["data_notice"]


def test_mind_import_rejects_malformed_official_tsv_widths(tmp_path):
    news = tmp_path / "news.tsv"
    behaviors = tmp_path / "behaviors.tsv"
    news.write_text("N1\tnews\tworld\n", encoding="utf-8")
    behaviors.write_text("1\tU1\t11/15/2019 9:00:00 AM\t\tN1-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least seven documented fields"):
        convert_mind_small(news, behaviors)

    # The upstream prose says seven columns, while its field list/example has eight.
    news.write_text("N1\tnews\tworld\tTitle\tAbstract\turl\t[]\n", encoding="utf-8")
    assert convert_mind_small(news, behaviors)["items"][0]["item_id"] == "N1"

    news.write_text("N1\tnews\tworld\tTitle\tAbstract\turl\t[]\t[]\n", encoding="utf-8")
    behaviors.write_text("1\tU1\t11/15/2019 9:00:00 AM\tN1-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly five fields"):
        convert_mind_small(news, behaviors)


def test_mind_cli_requires_license_confirmation_before_reading_files(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        mind_import_main(["--news", str(tmp_path / "missing-news.tsv"),
                          "--behaviors", str(tmp_path / "missing-behaviors.tsv"),
                          "--output", str(tmp_path / "out.json")])
    assert exit_info.value.code == 2
