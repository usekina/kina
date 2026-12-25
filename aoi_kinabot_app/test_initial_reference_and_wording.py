from datetime import datetime, timezone

import pytest

from local_time import next_reset_display
from radar_view import radar_comparison, FEATURES
from scoring import score_emotional_tone, calculate_feature_scores


def rows(values):
    return [dict(session_id=sid, feature_name=name, score=value,
                 language="English", scoring_model_version="v5", analysis_pipeline_id="natural-v1",
                 raw_metric="positive_words=1; negative_words=1")
            for sid, value in enumerate(values, 1) for name in FEATURES]


def test_third_session_finishes_initial_profile_without_self_comparison():
    data = radar_comparison(rows([10, 20, 90]))
    assert data["profile_count"] == 3 and data["profile_ready"]
    assert not data["comparison_ready"]
    assert data["initial_profile"] == [20] * 8
    assert data["reference"] == [None] * 8
    assert 3 not in data["reference_ids"]


def test_later_sessions_keep_first_three_reference_and_resist_single_outlier():
    data = radar_comparison(rows([10, 20, 90, 70, 80]))
    assert data["initial_reference_ids"] == [1, 2, 3]
    assert data["reference"] == [20] * 8
    assert data["current"] == [80] * 8
    earlier = radar_comparison(rows([10, 20, 90, 70, 80]), 2)
    assert earlier["profile_count"] == 2 and not earlier["profile_ready"]


def test_guided_and_natural_reference_are_not_mixed():
    history = rows([10, 20, 30, 40])
    for row in history:
        if row["session_id"] == 2:
            row["analysis_pipeline_id"] = "guided-v1"
    data = radar_comparison(history)
    assert data["profile_ready"] and not data["comparison_ready"]
    assert data["initial_reference_ids"] == [1, 3, 4]


def test_sparse_wording_is_smoothed_without_changing_counts():
    value, evidence = score_emotional_tone("I feel happy.", "English")
    assert value == 66.7  # Public scores use the existing one-decimal display contract.
    assert "positive_words=1" in evidence and "negative_words=0" in evidence
    assert "smoothing=add-one-v1" in evidence
    negative, _ = score_emotional_tone("I feel sad.", "English")
    assert negative == 33.3
    balanced, _ = score_emotional_tone("happy sad", "English")
    assert balanced == 50


def test_no_emotional_lexicon_hits_are_unavailable_not_neutral_observation():
    by_name = {r["feature_name"]: r for r in calculate_feature_scores("The table is wooden.", 5, "English")}
    assert by_name["Emotional Tone"]["score"] is None
    assert by_name["Emotional Tone"]["failure_reason"] == "no_lexicon_evidence"


def test_next_reset_uses_calendar_midnight_across_daylight_saving():
    value = next_reset_display("America/New_York", datetime(2026, 3, 8, 6, 0, tzinfo=timezone.utc))
    assert "2026-03-09 00:00 EDT" in value
    assert "America/New_York" in value
