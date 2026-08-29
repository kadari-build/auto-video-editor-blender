# PR draft: make Turbine a trustworthy, review-first highlight pipeline

## Status

**Proposal only — do not open or apply until the repository owner grants written permission under the current Portfolio License.**

## Summary

Turbine has a strong starting point: it combines transcription, audio signals, an LLM pass, and a Blender export path. This PR should focus first on correctness and reviewability rather than adding more AI providers or visual models.

## Proposed scope

1. Make every run self-contained under the selected output directory.
2. Persist transcription, candidate evidence, edit points, logs, and summaries there.
3. Validate and clamp all candidate timestamps against media duration.
4. Replace free-form LLM timestamp generation with transcript-grounded candidate scoring.
5. Make ranking explainable by preserving component scores and evidence.
6. Make Blender and FFmpeg exports consume one canonical edit decision list.
7. Add tests for path handling, merging, timestamp validation, and export manifest generation.
8. Pin dependencies and document CPU/GPU profiles.

## Out of scope

- Training a custom highlight model.
- Building a full nonlinear editor.
- Making Blender mandatory for analysis.
- Adding more hosted API providers before the local pipeline is reliable.

## Acceptance criteria

- A run with `--output /some/run` writes no generated artifacts outside `/some/run`.
- Every emitted candidate has `0 <= start < end <= media_duration`.
- Re-running with the same input hash, settings, and model versions produces a reproducible manifest.
- LLM output cannot create a timestamp without a matching transcript evidence window.
- Failed Blender/FFmpeg exports return a non-zero status and an actionable error.
- Tests run without API keys, Blender, or a GPU.
- The UI displays the top candidates with transcript context and an explanation of the ranking signals before export.

## Suggested implementation order

### 1. Introduce a run manifest

Create a versioned JSON manifest containing:

- input path and SHA-256 hash;
- media duration, FPS, and stream metadata;
- model/provider versions;
- settings;
- transcript path;
- candidate windows and evidence;
- accepted ranges;
- export status and output paths.

### 2. Centralize time ranges

Use one `TimeRange` model with `start`, `end`, and `source`. Validate ranges against media duration and use it everywhere: transcript evidence, ranking, JSON, Blender, and FFmpeg.

### 3. Separate stages

Refactor the current monolithic analyzer into:

- `probe_media()`;
- `transcribe()`;
- `extract_audio_features()`;
- `detect_scenes()`;
- `generate_candidates()`;
- `score_candidates()`;
- `merge_and_dedupe()`;
- `export_edl()`.

Each stage should be callable and testable without the UI.

### 4. Improve model usage

Use faster-whisper or WhisperX for aligned words. Send only candidate transcript windows to an LLM and ask for a score, category, and rationale. The program—not the model—owns timestamps.

### 5. Make export interchangeable

Treat Blender as one adapter. Add an FFmpeg/EDL preview adapter and consider OpenTimelineIO for interchange. The same accepted edit list must drive every adapter.

## Open-source options

Evaluate, with license/model-term review:

- faster-whisper (MIT);
- WhisperX (BSD-2-Clause);
- PySceneDetect (BSD-3-Clause);
- pyannote-audio (MIT code; inspect model terms);
- auto-editor (Unlicense, reference/export option);
- OpenTimelineIO (interchange layer).

## Notes for reviewers

The current repository’s custom Portfolio License prohibits modification and derivative works without prior written permission. This draft describes the engineering direction only; it is not permission to implement or redistribute the changes.
