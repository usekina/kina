"""Private recording review and user-initiated, local AI assistance."""
from __future__ import annotations

import re
import uuid

import streamlit as st

from config import (APP_VERSION, ANALYSIS_PIPELINE_ID, CONSENT_VERSION,
                    MAX_TESTS_PER_DAY, SCORING_MODEL_VERSION)
from conversation_assistant import (AssistantUnavailable, assistant_configured,
                                    reply_to_reflection, reserve_assistant_request)
from database import complete_test_session, DailyLimitReached
from local_time import local_date_iso
from reflection_store import (get_reflection, reflection_zip, delete_reflection,
                              save_transcript_revision, get_transcript_revisions)


def tr(language, english, japanese, chinese):
    return {"日本語": japanese, "中文": chinese}.get(language, english)


def wording_evidence(row: dict) -> dict:
    raw = str(row.get("raw_metric") or "")
    values = dict(re.findall(r"([a-z_]+)=([^;]+)", raw))
    try:
        positive = int(values["positive_words"])
        negative = int(values["negative_words"])
    except (KeyError, ValueError):
        return {}
    return {"positive": positive, "negative": negative,
            "evidence_count": positive + negative,
            "smoothed": values.get("smoothing") == "add-one-v1",
            "index": row.get("score") if positive + negative else None}


def render_wording_evidence(row: dict, language: str):
    evidence = wording_evidence(row)
    if not evidence:
        return
    st.markdown("**" + tr(language, "Wording evidence", "言葉の根拠", "措辞依据") + "**")
    st.write(tr(language,
                f"Positive wording: {evidence['positive']} hits · Negative wording: {evidence['negative']} hits",
                f"肯定語：{evidence['positive']} 回 · 否定語：{evidence['negative']} 回",
                f"积极措辞命中：{evidence['positive']} 次 · 消极措辞命中：{evidence['negative']} 次"))
    if evidence["index"] is None:
        st.caption(tr(language, "No lexicon evidence; no wording index is shown.",
                      "辞書に一致する語がなく、指数は表示しません。", "没有词典命中，不显示措辞指数。"))
    else:
        st.write(tr(language, "Wording index", "用語指数", "措辞指数") + f": {evidence['index']:.1f}/100")
        if evidence["smoothed"]:
            st.caption(tr(language,
                "Add-one smoothing: 100 × (positive + 1) / (matched + 2). Counts are unchanged. This is an engineering index, not measured mood.",
                "加算平滑化：100 × (肯定語 + 1) / (一致語 + 2)。実際の語数は変更せず、気分の測定ではありません。",
                "加一平滑：100 ×（积极命中 + 1）/（总命中 + 2）。真实词数不变；这是工程指数，不是情绪测量。"))
        st.caption(tr(language, f"Based on {evidence['evidence_count']} lexicon hits; context, negation and recognition errors can change the interpretation.",
                      f"辞書一致 {evidence['evidence_count']} 回。文脈・否定・認識誤りに注意してください。",
                      f"依据 {evidence['evidence_count']} 次词典命中，请结合语境、否定表达及识别误差理解。"))


def _generate_reply(user_id, language, passage, key):
    if not assistant_configured():
        st.info(tr(language, "AI is not configured. The operator must install an approved local model; no recording is sent externally.",
                   "ローカルAIモデルが未設定です。録音は外部送信されません。",
                   "AI 尚未配置。需要管理员安装已批准的本地模型；不会把录音发往外部。"))
        return
    try:
        reserve_assistant_request(user_id, local_date_iso(st.session_state.get("browser_timezone", "UTC")))
        with st.spinner(tr(language, "Preparing a local reply…", "ローカルで返答を作成中…", "正在本地生成回应…")):
            st.session_state[key] = reply_to_reflection(passage, language, consent=True)
    except (AssistantUnavailable, PermissionError, ValueError):
        st.warning(tr(language, "The assistant could not reply. Your recording and analysis are unchanged; try a shorter passage or ask the operator to check the model.",
                      "返答できませんでした。録音・解析は変更されません。短い文で再試行してください。",
                      "助手暂时无法回应。录音和分析不受影响；可缩短片段或请管理员检查模型。"))
    except Exception:
        # Do not leak transcript, model prompt or library exception data to logs/UI.
        st.warning(tr(language, "Local assistant unavailable; recording remains available.",
                      "ローカルAIが利用できません。録音は引き続き利用できます。", "本地助手暂不可用，录音仍可查看。"))


def render_recording_assistant(language: str, user_id: int) -> tuple[bool, str]:
    from reflection_topics import next_topic, topic_text
    ui_language = st.session_state.get("ui_language", language)
    if st.button(tr(ui_language, "Give me a topic", "話題をひとつ", "给我一个话题"),
                 key="open_recording_assistant"):
        st.session_state.topic_index = next_topic(st.session_state.get("topic_index"))
        st.session_state.reflection_assistant_active = True
    active = st.session_state.get("reflection_assistant_active", False)
    if active:
        with st.container(border=True):
            if st.button(tr(ui_language, "Another topic", "別の話題", "换一个"), key="assistant_starter"):
                st.session_state.topic_index = next_topic(st.session_state.get("topic_index"))
            index = st.session_state.setdefault("topic_index", next_topic())
            st.session_state.recording_assistant_prompt = topic_text(index, language)
            st.subheader(st.session_state.recording_assistant_prompt)
            st.caption(tr(ui_language, "One of 30 prepared questions. Speak in your own way using the recorder below; you can skip any question.",
                          "30の話題から一つ選びました。下の録音で自由に話してください。答えたくない質問は飛ばせます。",
                          "从 30 个准备好的问题中随机选一个。用下方录音自由说说，任何问题都可以跳过。"))
            if st.button(tr(ui_language, "Record without a topic", "話題なしで録音", "不选话题，自由说"), key="clear_recording_topic"):
                st.session_state.reflection_assistant_active = False
                st.session_state.recording_assistant_prompt = ""
                st.rerun()
    return active, st.session_state.get("recording_assistant_prompt", "") if active else ""


def render_private_record(user_id: int, session_id: int, language: str):
    record = get_reflection(user_id, session_id)
    if record is None:
        st.info(tr(language, "This older result has no saved recording/transcript. New recordings are saved after accepting the updated notice.",
                   "この過去の結果には録音・全文が保存されていません。新しい同意後の録音は保存されます。",
                   "这条旧结果未保存原音和全文；接受新说明后的新录音会保存。"))
        return
    st.markdown("### " + tr(language, "My recording", "自分の録音", "我的录音"))
    st.caption(record["created_at"] + " · " + str(record["language"]) + " · " + str(record["session_type"] or ""))
    st.caption(tr(language, "Saved privately with no automatic expiry. You can export or delete it. Service backups follow the operator's documented policy.",
                  "自動期限なしで非公開保存。書き出し・削除が可能です。バックアップは運用方針に従います。",
                  "私人保存，不自动到期；可导出或主动删除。备份按运营方说明处理。"))
    start_key = f"playback_start_{session_id}"
    from pathlib import Path
    formats = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".webm": "audio/webm"}
    st.audio(record["audio"], format=formats.get(Path(record["filename"]).suffix.lower(), "audio/wav"),
             start_time=int(st.session_state.get(start_key, 0)))
    st.text_area(tr(language, "Recognized transcript · original", "認識された全文・原本", "机器识别原文"),
                 value=record["transcript"], disabled=True, height=150, key=f"original_transcript_{session_id}")
    if record.get("prompt"):
        st.caption(tr(language, "Question used: ", "使用した質問：", "当时的问题：") + record["prompt"])
    from scoring import tokenize, EMOTION_WORDS, language_code
    lexicon = EMOTION_WORDS[language_code(record["language"])]
    words = tokenize(record["transcript"], record["language"])
    positive = [w for w in words if w in lexicon["positive"]]
    negative = [w for w in words if w in lexicon["negative"]]
    st.caption(tr(language, "Lexicon matches (not contextual sentiment): ", "辞書一致（文脈の感情判定ではありません）：", "词典命中（不是完整语境理解）：")
               + "+ " + ", ".join(positive) + " / − " + ", ".join(negative))
    with st.expander(tr(language, "Transcript timing", "全文の時刻", "转写时间位置")):
        st.caption(tr(language, "Segment timestamps are approximate; they are not word-level alignment.",
                      "区間時刻は概算で、単語単位の対応ではありません。", "这是近似的段级时间，不是逐词对齐。"))
        for i, segment in enumerate(record["segments"]):
            st.write(f"{segment['start']:.1f}–{segment['end']:.1f}s · {segment['text']}")
            if st.button(tr(language, "Play from here", "ここから再生", "从这里播放"), key=f"segment_{session_id}_{i}"):
                st.session_state[start_key] = segment["start"]
                st.rerun()
    st.download_button(tr(language, "Export recording, text and result", "録音・全文・結果を書き出す", "导出录音、文字和结果"),
                       data=reflection_zip(user_id, session_id), file_name=f"kinabot-reflection-{session_id}.zip",
                       mime="application/zip", key=f"export_reflection_{session_id}")

    with st.expander(tr(language, "Correct a recognition error", "認識の誤りを修正", "标记识别错误")):
        st.caption(tr(language, "The original stays unchanged. Save a correction, then optionally analyze it as a separate, quota-counted record.",
                      "原本は変更しません。修正を保存し、必要なら回数制限内の別記録として再解析できます。",
                      "原始记录不变。先保存修订，再按需生成一条独立分析；重新分析会计入次数。"))
        with st.form(f"correct_transcript_{session_id}"):
            corrected = st.text_area(tr(language, "Corrected text", "修正後の全文", "修订文字"), value=record["transcript"],
                                     max_chars=200_000, key=f"corrected_text_{session_id}")
            submitted = st.form_submit_button(tr(language, "Save correction", "修正を保存", "保存修订"))
        if submitted:
            try:
                save_transcript_revision(user_id, session_id, corrected)
                st.success(tr(language, "Correction saved; original scores unchanged.", "修正を保存しました。元のスコアは変更されません。", "修订已保存，原分数未改变。"))
            except (ValueError, PermissionError):
                st.error(tr(language, "Could not save the correction.", "修正を保存できませんでした。", "无法保存修订。"))
        revisions = get_transcript_revisions(user_id, session_id)
        if revisions:
            revision = revisions[-1]
            st.caption(tr(language, "Latest correction", "最新の修正", "最新修订") + f" #{revision['id']} · {revision['created_at']}")
            if st.button(tr(language, "Analyze latest correction separately", "最新の修正を別途解析", "单独分析最新修订"), key=f"reanalyze_{session_id}"):
                from database import has_active_consent
                if not has_active_consent(user_id, CONSENT_VERSION):
                    st.warning(tr(language, "Review and accept the updated notice on Record before a new analysis.",
                                  "新しい解析前に録音画面で同意を確認してください。", "新分析前，请到录音页阅读并接受更新说明。"))
                    return
                from language_analysis import analyze_transcript
                acoustic = dict(record["acoustic_metrics"])
                acoustic["revision_source"] = {"session_id": session_id, "revision_id": revision["id"]}
                scores, _ = analyze_transcript(revision["transcript"], record["language"], record["duration_seconds"], acoustic)
                request = st.session_state.setdefault(f"revision_request_{revision['id']}", uuid.uuid4().hex)
                try:
                    complete_test_session(
                        user_id=user_id, session_date=local_date_iso(st.session_state.get("browser_timezone", "UTC")),
                        app_version=APP_VERSION, consent_version=CONSENT_VERSION,
                        scoring_model_version=SCORING_MODEL_VERSION,
                        analysis_pipeline_id=ANALYSIS_PIPELINE_ID + "|context=corrected-v1",
                        scores=scores, max_tests_per_day=MAX_TESTS_PER_DAY,
                        session_type="Corrected transcript", language=record["language"],
                        duration_seconds=record["duration_seconds"], timezone_name=st.session_state.get("browser_timezone", "UTC"),
                        idempotency_key=request,
                        reflection={"audio": record["audio"], "filename": record["filename"],
                                    "transcript": revision["transcript"], "segments": [], "acoustic_metrics": acoustic},
                    )
                    st.rerun()
                except DailyLimitReached:
                    st.warning(tr(language, "Today's analysis allowance is used. The correction is saved for later.",
                                  "本日の解析回数に達しました。修正は保存されています。", "今日分析次数已用完，修订已保存，可稍后分析。"))
                except Exception:
                    st.error(tr(language, "Could not save the new analysis. Your original and correction remain available.",
                                "新しい解析を保存できません。原本と修正は保持されています。", "无法保存新分析，原始记录与修订仍可查看。"))

    with st.expander(tr(language, "AI assistant · continue this reflection", "AIアシスタント・振り返りを続ける", "AI 助手 · 继续聊这段记录")):
        st.caption(tr(language, "Only the passage below is read by the local model. It does not change scores. No external AI request is made.",
                      "下の文章だけをローカルモデルが読みます。スコアは変更せず、外部AIへ送信しません。",
                      "本地模型仅读取下方片段，不修改分数，也不向外部 AI 发送请求。"))
        passage = st.text_area(tr(language, "Passage to discuss", "話題にする文章", "想聊的片段"), value=record["transcript"][:3000], max_chars=6000,
                               key=f"assistant_passage_{session_id}")
        allowed = st.checkbox(tr(language, "Let the local assistant read this passage", "この文章をローカルAIに読ませる", "允许本地助手阅读此片段"), key=f"assistant_consent_{session_id}")
        reply_key = f"assistant_reply_{session_id}"
        if st.button(tr(language, "Respond and ask me a question", "返答と質問", "回应我，并问我一个问题"),
                     disabled=not allowed, key=f"assistant_reply_button_{session_id}"):
            _generate_reply(user_id, record["language"], passage, reply_key)
        if st.session_state.get(reply_key):
            st.write(st.session_state[reply_key])
            if st.button(tr(language, "Answer with a new recording", "新しい録音で答える", "用新录音回答"), key=f"answer_assistant_{session_id}"):
                st.session_state.reflection_assistant_active = True
                st.session_state.recording_assistant_prompt = st.session_state[reply_key]
                st.session_state.pending_primary_view = "today"
                st.rerun()

    with st.expander(tr(language, "Delete this record", "この記録を削除", "删除这条记录")):
        st.caption(tr(language, "Deletes this recording, transcript, corrections, scores and derived reanalyses. If it is in your initial reference, that reference will be rebuilt from remaining compatible records. Deletion does not refund analysis quota.",
                      "録音・全文・修正・スコアと派生再解析を削除します。初期参考値は残る記録から再計算します。解析回数は戻りません。",
                      "删除原音、转写、修订、分数和由它生成的重新分析。如它属于初始参考，参考会依据剩余同条件记录重建；删除不返还分析次数。"))
        confirm = st.checkbox(tr(language, "Confirm deletion", "削除を確認", "确认删除"), key=f"delete_record_confirm_{session_id}")
        if st.button(tr(language, "Delete recording and result", "録音と結果を削除", "删除录音和结果"), disabled=not confirm, key=f"delete_record_{session_id}"):
            delete_reflection(user_id, session_id)
            # Clear the review session's cached content, not other accounts' data.
            for key in list(st.session_state):
                if key in {f"{prefix}_{session_id}" for prefix in (
                    "assistant_passage", "assistant_consent", "assistant_reply",
                    "original_transcript", "corrected_text", "playback_start"
                )}:
                    del st.session_state[key]
            st.rerun()
