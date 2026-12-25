"""Owner-scoped, durable private reflections. No automatic expiry or public URLs."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import zipfile

from config import MAX_AUDIO_BYTES


def init_reflection_schema(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS reflection_media (
            session_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            audio BLOB NOT NULL,
            filename TEXT NOT NULL,
            transcript TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            acoustic_json TEXT NOT NULL,
            prompt TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES test_sessions(id),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS transcript_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            transcript TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES test_sessions(id)
        );
    """)


def validate_reflection(reflection):
    if reflection is None:
        return
    audio = reflection.get("audio")
    text = reflection.get("transcript")
    if not isinstance(audio, bytes) or not 0 < len(audio) <= MAX_AUDIO_BYTES:
        raise ValueError("Recording is empty or exceeds the permitted file size.")
    if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
        raise ValueError("A bounded, nonempty transcript is required.")
    if Path(reflection.get("filename", "")).suffix.lower() not in {
        ".wav", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".webm"
    }:
        raise ValueError("Unsupported recording format.")
    segments = reflection.get("segments", [])
    if not isinstance(segments, list) or len(segments) > 20_000:
        raise ValueError("Invalid transcript segments.")
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise ValueError("Invalid transcript segment.")
        start, end = segment.get("start"), segment.get("end")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (start, end)) or start < 0 or end < start:
            raise ValueError("Invalid transcript timing.")
    acoustic = reflection.get("acoustic_metrics", {})
    if not isinstance(acoustic, dict):
        raise ValueError("Invalid acoustic metrics.")
    # Serialization is validated before opening the completion transaction.
    json.dumps(segments, allow_nan=False)
    json.dumps(acoustic, allow_nan=False)


def save_reflection_in_transaction(conn, session_id, user_id, reflection, now):
    """Called inside the same transaction that saves scores and consumes quota."""
    if reflection is None:
        return
    conn.execute(
        "INSERT INTO reflection_media(session_id,user_id,audio,filename,transcript,"
        "segments_json,acoustic_json,prompt,created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, user_id, reflection["audio"],
         Path(reflection["filename"]).name, reflection["transcript"],
         json.dumps(reflection.get("segments", []), ensure_ascii=False),
         json.dumps(reflection.get("acoustic_metrics", {})),
         str(reflection.get("prompt", ""))[:2000], now),
    )


def get_reflection(user_id: int, session_id: int):
    from database import get_connection
    with get_connection() as conn:
        row = conn.execute(
            "SELECT rm.*, ts.language, ts.duration_seconds, ts.session_type, "
            "ts.scoring_model_version, ts.analysis_pipeline_id "
            "FROM reflection_media rm JOIN test_sessions ts ON ts.id=rm.session_id "
            "WHERE rm.session_id=? AND rm.user_id=? AND ts.user_id=?",
            (session_id, user_id, user_id),
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    result["segments"] = json.loads(result.pop("segments_json"))
    result["acoustic_metrics"] = json.loads(result.pop("acoustic_json"))
    return result


def save_transcript_revision(user_id: int, session_id: int, text: str) -> int:
    from database import get_connection, utc_now_iso
    if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
        raise ValueError("Enter a correction of 1–200,000 characters.")
    with get_connection() as conn:
        if not conn.execute(
            "SELECT 1 FROM reflection_media WHERE session_id=? AND user_id=?",
            (session_id, user_id),
        ).fetchone():
            raise PermissionError("Recording not available.")
        cursor = conn.execute(
            "INSERT INTO transcript_revisions(session_id,user_id,transcript,created_at) "
            "VALUES (?,?,?,?)", (session_id, user_id, text.strip(), utc_now_iso()),
        )
        return int(cursor.lastrowid)


def get_transcript_revisions(user_id: int, session_id: int):
    from database import get_connection
    with get_connection() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT tr.id,tr.transcript,tr.created_at FROM transcript_revisions tr "
            "JOIN reflection_media rm ON rm.session_id=tr.session_id "
            "WHERE tr.session_id=? AND tr.user_id=? AND rm.user_id=? ORDER BY tr.id",
            (session_id, user_id, user_id),
        )]


def delete_reflection(user_id: int, session_id: int) -> bool:
    """Explicitly delete a record and derived reanalyses, never during migration."""
    from database import get_connection
    with get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute(
            "SELECT 1 FROM test_sessions WHERE id=? AND user_id=?", (session_id, user_id)
        ).fetchone():
            return False
        media = conn.execute("SELECT session_id,acoustic_json FROM reflection_media WHERE user_id=?", (user_id,)).fetchall()
        targets = {session_id}
        while True:
            children = {int(r["session_id"]) for r in media
                        if json.loads(r["acoustic_json"]).get("revision_source", {}).get("session_id") in targets}
            if children <= targets:
                break
            targets.update(children)
        for target in targets:
            conn.execute("DELETE FROM transcript_revisions WHERE session_id=? AND user_id=?", (target, user_id))
            conn.execute("DELETE FROM reflection_media WHERE session_id=? AND user_id=?", (target, user_id))
            conn.execute("DELETE FROM feature_scores WHERE test_session_id=?", (target,))
            conn.execute("DELETE FROM test_sessions WHERE id=? AND user_id=?", (target, user_id))
        return True


def reflection_zip(user_id: int, session_id: int) -> bytes:
    """Generate an owner-requested archive in memory; never publish a URL."""
    from database import get_connection
    record = get_reflection(user_id, session_id)
    if record is None:
        raise PermissionError("Recording not available.")
    audio = record.pop("audio")
    suffix = Path(record["filename"]).suffix.lower()
    with get_connection() as conn:
        record["features"] = [dict(r) for r in conn.execute(
            "SELECT feature_name,raw_metric,score,availability_status,explanation "
            "FROM feature_scores WHERE test_session_id=?", (session_id,)
        )]
    record["corrections"] = get_transcript_revisions(user_id, session_id)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("recording" + suffix, audio)
        archive.writestr("transcript.txt", record["transcript"])
        archive.writestr("record.json", json.dumps(record, ensure_ascii=False, indent=2))
    return buffer.getvalue()
