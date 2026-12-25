import io
import json
import zipfile

import pytest

import database
from reflection_store import (get_reflection, delete_reflection, reflection_zip,
                              save_transcript_revision, get_transcript_revisions)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "private.sqlite3")
    database.init_db()
    return database.upsert_user("synthetic-owner")


def sample():
    return {"audio": b"synthetic audio", "filename": "sample.wav",
            "transcript": "A calm walk in the park.",
            "segments": [{"start": 0.0, "end": 3.0, "text": "A calm walk in the park."}],
            "acoustic_metrics": {"voiced_seconds": 3.0}, "prompt": "Describe a small moment."}


def complete(owner, *, key="synthetic-request", reflection=None):
    return database.complete_test_session(
        user_id=owner, session_date="2026-12-25", app_version="test",
        consent_version="test", scoring_model_version="score-v5", analysis_pipeline_id="natural-v1",
        scores=[{"feature_name": "Emotional Tone", "score": 66.67,
                 "raw_metric": "positive_words=1; negative_words=0", "explanation": "Synthetic test"}],
        max_tests_per_day=3, language="English", duration_seconds=3.0,
        idempotency_key=key, reflection=sample() if reflection is None else reflection,
    )


def test_record_survives_new_connection_and_additive_migration(owner):
    sid, _, _ = complete(owner)
    database.init_db()
    stored = get_reflection(owner, sid)
    assert stored["audio"] == sample()["audio"]
    assert stored["transcript"] == sample()["transcript"]
    assert stored["segments"] == sample()["segments"]
    assert stored["prompt"] == sample()["prompt"]
    assert database.count_tests_today(owner, "2026-12-25") == 1


def test_other_account_cannot_read_export_correct_or_delete(owner):
    sid, _, _ = complete(owner)
    other = database.upsert_user("synthetic-other")
    assert get_reflection(other, sid) is None
    assert delete_reflection(other, sid) is False
    assert get_transcript_revisions(other, sid) == []
    with pytest.raises(PermissionError):
        reflection_zip(other, sid)
    with pytest.raises(PermissionError):
        save_transcript_revision(other, sid, "Not owned")
    with pytest.raises(ValueError):
        complete(other, key="synthetic-request")


def test_retry_does_not_duplicate_media_or_quota(owner):
    a = complete(owner)
    b = complete(owner)
    assert a[0] == b[0] and b[2] is True
    with database.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reflection_media").fetchone()[0] == 1
    assert database.count_tests_today(owner, "2026-12-25") == 1


def test_failed_archive_rolls_back_scores_session_and_quota(owner, monkeypatch):
    import reflection_store
    def failed(*args):
        raise OSError("Synthetic storage failure")
    monkeypatch.setattr(reflection_store, "save_reflection_in_transaction", failed)
    with pytest.raises(OSError):
        complete(owner)
    assert database.get_user_scores(owner) == []
    assert database.count_tests_today(owner, "2026-12-25") == 0


def test_empty_archive_cannot_consume_quota(owner):
    bad = sample(); bad["audio"] = b""
    with pytest.raises(ValueError):
        complete(owner, reflection=bad)
    assert database.count_tests_today(owner, "2026-12-25") == 0


def test_correction_is_separate_and_original_result_is_immutable(owner):
    sid, _, _ = complete(owner)
    before = [dict(r) for r in database.get_user_scores(owner)]
    rev = save_transcript_revision(owner, sid, "A corrected synthetic sentence.")
    assert rev > 0
    assert get_reflection(owner, sid)["transcript"] == sample()["transcript"]
    assert [dict(r) for r in database.get_user_scores(owner)] == before
    revisions = get_transcript_revisions(owner, sid)
    assert revisions[0]["transcript"] == "A corrected synthetic sentence."


def test_private_export_contains_audio_text_and_raw_evidence(owner):
    sid, _, _ = complete(owner)
    with zipfile.ZipFile(io.BytesIO(reflection_zip(owner, sid))) as archive:
        assert archive.read("recording.wav") == sample()["audio"]
        assert archive.read("transcript.txt").decode() == sample()["transcript"]
        payload = json.loads(archive.read("record.json"))
        assert payload["features"][0]["raw_metric"] == "positive_words=1; negative_words=0"
    assert all("transcript" not in dict(row) and "audio" not in dict(row)
               for row in database.list_research_records())


def test_user_deletion_removes_content_but_does_not_refund_quota(owner):
    sid, _, _ = complete(owner)
    save_transcript_revision(owner, sid, "Correction")
    assert delete_reflection(owner, sid)
    assert get_reflection(owner, sid) is None
    assert database.get_user_scores(owner) == []
    assert get_transcript_revisions(owner, sid) == []
    assert database.count_tests_today(owner, "2026-12-25") == 1
    with pytest.raises(ValueError):
        complete(owner)
    database.init_db()
    assert database.count_tests_today(owner, "2026-12-25") == 1


def test_deleting_original_also_deletes_derived_reanalysis(owner):
    sid, _, _ = complete(owner)
    child = sample(); child["acoustic_metrics"]["revision_source"] = {"session_id": sid, "revision_id": 1}
    child_id, _, _ = complete(owner, key="child-request", reflection=child)
    assert delete_reflection(owner, sid)
    assert get_reflection(owner, child_id) is None
    assert database.count_tests_today(owner, "2026-12-25") == 2


def test_account_deletion_includes_archive_and_corrections(owner):
    sid, _, _ = complete(owner)
    save_transcript_revision(owner, sid, "Correction")
    assert database.delete_user_research_data(owner)
    with database.get_connection() as conn:
        for table in ("reflection_media", "transcript_revisions", "analysis_completions"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id=?", (owner,)).fetchone()[0] == 0


def test_metadata_only_legacy_analysis_still_supported(owner):
    sid, _, _ = database.complete_test_session(
        user_id=owner, session_date="2026-12-25", app_version="test", consent_version="test",
        scoring_model_version="v4", scores=[], max_tests_per_day=3,
    )
    assert get_reflection(owner, sid) is None
