# Turbine review notes

**Repository:** https://github.com/kadari-build/auto-video-editor-blender  
**Reviewed commit:** `caecb2d93ad7994d29adf7b9712dac4f443e3d10` (`main`, 2025-09-08)  
**Local checkout:** `C:/Users/jjohn/repo-reviews/auto-video-editor-blender`

## Executive recommendation

Keep the core idea, but reframe Turbine as a **local-first, human-in-the-loop highlight assistant** rather than an autonomous Blender editor. The valuable product is not “AI generates a video”; it is:

1. ingest a long recording;
2. create a searchable, time-aligned evidence index;
3. rank candidate moments with explainable signals;
4. let the creator accept, reject, trim, reorder, and export;
5. optionally hand the resulting edit decision list to Blender, Resolve, Premiere, or FFmpeg.

Blender should be an export/review target, not the analysis runtime or the only editing backend.

## What exists today

- Streamlit UI in `turbine.py`.
- Whisper transcription, keyword matching, librosa heuristics, and an LLM transcript pass in `blender_auto_editor.py`.
- A placeholder `VisualAnalyzer`; all visual detectors currently return empty lists.
- Blender VSE output in `blend.py`.
- JSON edit-point output and a text summary.
- Dependencies are broad and unpinned: Whisper, librosa, OpenCV, NumPy, Torch, Google GenAI, Pydantic, Streamlit, OpenAI, and ffmpeg-python.
- `python -m py_compile turbine.py blender_auto_editor.py` passes at the reviewed commit.

## Important blockers

### 1. License blocks the requested adaptation

`LICENSE` is a custom Portfolio License. It permits viewing, forking, and reference, but explicitly prohibits copying, redistribution, commercial use, modification, and derivative works without prior written permission from `kadari-build`.

Do not open a code PR, copy implementation into another product, or publish a derivative until Chris/the repository owner grants written permission. These notes are an architectural review, not a license grant.

### 2. The LLM is asked to invent timestamps from an SRT

The transcript prompt asks for approximate timestamps and duration, but the model receives a full SRT as plain text and is not constrained to return timestamps that correspond to actual subtitle ranges. The result needs schema validation against the transcript, clamping, and evidence links to source segments.

### 3. Transcript path handling is fragile

Whisper writes `transcription.srt` to the current working directory, while `_analyze_full_transcript()` looks for `Path(video_path).stem + ".srt"`. For most inputs those are different paths, so the LLM pass silently returns no points.

The UI also reads `highlights.txt` from the process working directory rather than the selected output directory.

### 4. Scores are not calibrated

Keyword, volume, vocalization, silence, and LLM candidates are merged as if their confidence values were comparable. They are not. A fixed `confidence >= 0.5` threshold therefore has no stable meaning across recordings.

Use feature scores plus a final calibrated ranking score, for example:

`rank = w_transcript * transcript_score + w_audio * audio_score + w_visual * visual_score + w_context * context_score - w_repetition * redundancy`

Store the component scores and evidence in JSON.

### 5. There is no real visual analysis yet

`VisualAnalyzer` is explicitly a placeholder. The current system cannot identify gameplay events, scene changes, on-screen achievements, deaths, menus, scoreboard changes, or camera changes despite the README describing multimodal analysis.

### 6. Blender edit construction has correctness risks

In `blend.py`:

- the source clip is added before highlight clips and is not muted/removed from the final reel;
- highlight strips are created with `frame_start=current_frame - start_frame`, which is difficult to reason about and can place strips at unexpected timeline positions;
- `duration_frames` adds five seconds to every highlight without checking the source duration or target duration;
- transition creation is `TODO` and does nothing;
- output uses MP3 audio rather than a modern AAC default;
- Windows path handling splits on `\\` instead of using `Path`.

A safer design is to generate a canonical edit decision list first, validate it, then render with FFmpeg or create Blender strips from that same list.

### 7. Error handling and reproducibility need work

- `logger` is referenced in the Anthropic branch but never defined; Anthropic is not exposed by the CLI.
- OpenAI initialization and error text contain copy/paste Google/Gemini messages.
- External model/API calls happen during analyzer construction, making startup and tests hard.
- `subprocess.run(['blender', ...])` does not check the return code.
- Temporary audio is written next to the source code and cleanup is not robust if extraction fails before `audio_path` is assigned.
- Dependencies are unpinned and there are no automated tests, fixtures, or sample edit-point files.
- API keys are required for the default workflow; a local/offline mode should be first-class.

## Recommended architecture

```text
Input video(s)
   -> media probe (ffprobe: duration, fps, streams)
   -> transcription/alignment (faster-whisper or WhisperX)
   -> optional diarization / speaker labels
   -> scene and shot boundaries (PySceneDetect)
   -> audio features and VAD
   -> optional sampled visual embeddings / OCR / game-specific detectors
   -> candidate windows with evidence
   -> local or hosted ranker
   -> dedupe + expand to natural boundaries
   -> human review UI
   -> canonical EDL/JSON
   -> FFmpeg preview/export + optional Blender/OTIO export
```

The canonical artifact should contain source file hash, model versions, settings, time base, candidate evidence, accepted ranges, and export metadata. This makes the result repeatable and allows a user to reopen and revise a project without re-running AI.

## Open-source building blocks to evaluate

These are recommendations, not copied code:

- **faster-whisper** — MIT; faster Whisper inference via CTranslate2: https://github.com/SYSTRAN/faster-whisper
- **WhisperX** — BSD-2-Clause; word-level timestamps and diarization workflow: https://github.com/m-bain/whisperX
- **pyannote-audio** — MIT code, but check individual model terms and Hugging Face access requirements: https://github.com/pyannote/pyannote-audio
- **PySceneDetect** — BSD-3-Clause; scene cut/transition detection: https://github.com/Breakthrough/PySceneDetect
- **auto-editor** — Unlicense; useful reference for silence/activity-based editing and export behavior: https://github.com/WyattBlue/auto-editor
- **OpenTimelineIO** — evaluate as an interchange format so Blender is not a hard dependency: https://github.com/AcademySoftwareFoundation/OpenTimelineIO

Every dependency and model must be checked independently for license, model-use restrictions, and redistribution terms before bundling.

## Phased plan

### Phase 0 — make the current pipeline trustworthy

- Fix artifact paths and use one run directory.
- Add `--output`-scoped transcript, JSON, logs, and summary paths.
- Add Pydantic validation for timestamps, durations, confidence, and source bounds.
- Add deduplication/merge tests and fixture-based tests for the Blender EDL.
- Check Blender and FFmpeg subprocess return codes.
- Pin dependencies and document CPU/CUDA profiles.

### Phase 1 — replace heuristic-only ranking

- Use aligned words and transcript chunks as evidence, not free-form timestamp generation.
- Add VAD, pause/turn-taking, loudness normalized to the recording, and speech-rate features.
- Add scene boundaries and low-cost sampled-frame features.
- Keep LLM calls on candidate windows, not the entire transcript; request a score and rationale, not raw timestamps.

### Phase 2 — review-first product

- Timeline with candidate cards and transcript context.
- Accept/reject, trim handles, merge/split, reorder, target duration, and “why selected?” evidence.
- Export a preview quickly, then a final render.
- Save a project manifest so edits can be reproduced.

### Phase 3 — domain packs

Gaming should be one detector pack, not the whole architecture. Add configurable packs for podcasts, lectures, interviews, reaction content, and streams. Game-specific OCR/template detectors should be optional plugins.

## Suggested success metrics

Evaluate on a small, manually labeled set of streams before changing models:

- precision@K of top candidate clips;
- recall of creator-labeled highlights;
- edit acceptance rate;
- median time from upload to first reviewable shortlist;
- minutes of manual review saved;
- export failure rate;
- percentage of candidate timestamps that map to valid source ranges.

The most important first metric is creator acceptance rate, not model benchmark score.
