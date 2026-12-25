# Private reflection review and optional conversation

Decision record: 2026-12-25 (UTC). Tracks [issue #71](https://github.com/usekina/kina/issues/71).
Maintainer direction: Aoi Minamoto. Implementation is AI-assisted and pending review.
The original tester correspondence and personal information are not reproduced.

## What the feedback revealed

| Reported experience | Product interpretation | Approved direction |
| --- | --- | --- |
| Cannot replay audio after analysis | A result is disconnected from its evidence | Save each completed recording with its transcript and results |
| Cannot read the transcript | Users cannot inspect recognition or lexical evidence | Show machine transcription, available segment timings and dictionary matches |
| Baseline progress and daily limits are confusing | System state is not understandable | Count the current successful recording; show the initial three-sample reference and local reset time |
| One positive word appears alongside 100 | Counts and an index are conflated; sparse evidence produces extremes | Show raw counts separately and version an explicit smoothed index |
| No response to what was said | Conversational expectations are unmet | Add an optional user-initiated assistant that acknowledges content and asks one question |

These are reports and design interpretations, not evidence of clinical benefit or a verified reproduction of every historical UI version.

## User journey and implementation

1. Accept the updated retention notice, choose speaking language, and record naturally or explicitly enable the assistant.
2. Complete analysis. Audio, original transcript, scores and a completion receipt commit together; a storage failure rolls back completion.
3. Open **My records** to replay, read, inspect lexical evidence or download a private record ZIP. Older records without stored media are identified; their missing audio cannot be recovered.
4. Correct transcription as a new revision. Reanalysis creates a separate, attributed record and consumes an analysis allowance; it does not overwrite the original.
5. The first three compatible natural samples form an initial median reference. The third establishes the reference; the fourth can compare against it. Language, scoring/pipeline version and guided context determine compatibility. This is descriptive, not a validated ability or health baseline.
6. Delete a record explicitly, including derived reanalyses. Remaining compatible records rebuild the reference. Deletion does not refund the daily allowance.

## Retention decision

The public application saves every successfully completed recording, transcript and result with no automatic expiry, until user/account deletion. This replaces the previous temporary-content design and requires updated consent. Owner-scoped access is enforced by the storage API; media is not published at a public URL. Research exports continue to exclude recording and transcript content. The institution-managed offline API retains its existing content-minimization behavior.

No automatic expiry is a retention policy, not a promise that a server can never fail. Production needs persistent storage, encrypted volumes/backups, access controls, restore testing and a documented backup deletion lifecycle. These operational conditions have not been verified by the unit tests.

## Wording index

Version `score-v5-smoothed-wording` uses `100 * (positive + 1) / (positive + negative + 2)`.
One positive hit and zero negative hits therefore displays 66.7, alongside the actual counts 1 and 0. No hits is unavailable rather than an invented neutral observation. The symmetric add-one prior is an engineering smoothing choice, not a calibrated measurement of mood. Raw evidence and scoring versions are retained; incompatible versions are not silently pooled.

## Optional AI assistant and voice direction

The approved experience is a separate **Talk with AI** entry: the user speaks, the assistant briefly acknowledges the content in the selected speaking language and asks a relevant question. The user can stop or skip. Prefer turn-taking first; the assistant should help the user speak rather than dominate the session. Guided samples remain distinct from natural reflections.

The current code provides a local-model text response and a new-recording follow-up. It does not modify feature scores. Optional `llama-cpp-python` and an operator-provided GGUF at `KINABOT_ASSISTANT_MODEL_PATH` are required; no model is automatically downloaded, and no external AI fallback is made. An actual GGUF/runtime has not been evaluated in this environment. Voice output, spoken-language quality, interruption behavior and a real audio conversation remain unimplemented and unvalidated.

An automatic approval review rejected the proposed external-provider transcript transfer. The implementation uses a local model instead. Enabling external processing later needs a separate provider/data decision and clear user disclosure.

## Verification and next steps

Automated application suite: **97 passed**, one third-party deprecation warning, on Windows/Python 3.11.7. The language UI test now allows a 15-second cold-start timeout; its navigation and language-independence assertions are unchanged. Synthetic tests cover atomic persistence, cross-owner denial, retries, correction provenance, export, deletion, quotas, initial-reference construction, smoothing and local assistant failures.

Additional synthetic UI acceptance covers review, correction without overwriting,
segment playback controls, confirmed deletion, preservation of other record caches,
and rejection of malformed transcript timing. These use valid silent WAV fixtures,
not real speech-recognition or microphone validation.

The reported GitHub failure was a test-only hard import of the optional OpenAI
SDK. The test now installs a failing client stand-in rather than importing the
SDK, preserving the assertion that wellness choices never request the API.
No production dependency or network call was added to fix the test.

Still required before release: full manual browser acceptance, representative microphone/codec checks, persistent-volume/restore/deletion validation, consent copy review, real local-model latency/language testing and voice-output integration. No production deployment or clinical validation is claimed. This document and the draft PR are review materials, not a release announcement.
