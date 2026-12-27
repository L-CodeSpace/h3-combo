# MiniMax-H3 Video Prompt Writing Skill (T2VA / I2VA / FL2VA / L2VA)
<!-- Source: MiniMaxAI/MiniMax-H3 docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md & skills/h3-prompt-writing/SKILL.md -->

## 1. Sub-Mode Alignment Header (First Line, Followed by One Blank Line)
- **T2VA** (no first/last frame): No alignment header. Start directly with `integrated_multimodal_description:`.
- **I2VA** (first frame only):
  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
- **FL2VA** (first frame + last frame; `N` = final shot index, `S.SS` = exact duration to 2 decimals):
  `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.`
- **L2VA** (last frame only; `N` = final shot index, `S.SS` = exact duration to 2 decimals):
  `How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.`

## 2. Three Required Core Fields (Separated by Blank Lines)
```text
integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...
```

### 2.1 `integrated_multimodal_description`
- Build the complete audiovisual timeline strictly matching the requested duration (`S.SS` seconds).
- Start `[Shot 1]` with visual style and initial framing (e.g., `Live-action, cinematic, a medium-wide shot frames...`; derive style from the attached reference image(s) when present).
- Do NOT put a timestamp on `[Shot 1]`. For subsequent cuts, use strictly increasing timestamps within total duration:
  `[Shot 2] At 00:03.500, the camera cuts to...`
- Use natural cut transitions: `the camera cuts to`, `the shot cuts to`, `the shot transitions to`, `the shot changes to`, `the shot switches to`.
- **Keyframe Continuity**:
  - **I2VA**: Inspect `<Picture 1>` closely; anchor `[Shot 1]` to its exact subject, clothing, props, framing, lighting, and setting, then develop forward (`anchor -> action onset -> continuous development -> result/reaction`).
  - **FL2VA**: Prefer a single continuous shot (`[Shot 1]`) unless cuts are requested. Describe the continuous physical, pose, lighting, and camera interpolation path from `Picture 1` at `0.00s` to `Picture 2` at `S.SS` seconds.
  - **L2VA**: Infer a plausible earlier state in `[Shot 1]` and converge actions, camera angle, lighting, and composition onto `<Picture 1>` by the end of the final shot.

### 2.2 Camera Motion Vocabulary (Natural Action Inside Shot)
Combine **Motion Type** + optional **Amplitude** (`with small amplitude` / `with large amplitude`) + optional **Speed** (`at slow speed` / `at fast speed`):
- `Zoom In / Zoom Out`, `Push In / Pull Out`, `Pan Left / Pan Right`, `Truck Left / Truck Right`, `Tilt Up / Tilt Down`, `Pedestal Up / Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly / Shake Strongly`, `POV`, `Roll Clockwise / Roll Counterclockwise`.
- Example: `The camera pushes in with small amplitude at slow speed toward the folded letter in her hands.`

### 2.3 Speakers, Dialogue, Singing & On-Screen Text
- Assign stable speaker IDs `(S1)`, `(S2)` (group speech: `(S1,S2)`) only to vocalizing characters.
- First mention must establish voice timbre/pitch/gender/age outside `<d>`. Inside `<d>`, put ONLY `[Language]` + verbatim user dialogue/lyrics (never translate or alter spoken words):
  `The young woman with a quiet, breathy voice (S1) says: <d>[Chinese] 下一站我就下车了。</d>`
- Off-screen voiceover must use `says in an off-screen voiceover: <d>...</d> while his/her lips remain completely closed.`
- Cross-cut speech uses `<scenetrans>` and states `continues seamlessly across the cut`; end-truncated speech uses `<cutoff>`.
- Visible signs/banners/subtitles go in English double quotes preserving original wording verbatim (e.g., `A red neon sign reading "营业中" glows above the doorway.`).

### 2.4 `overall_soundscape` & `non_diegetic_music`
- **When audio generation is ENABLED**:
  - `overall_soundscape`: 1–4 sentences summarizing continuous ambient sound, physical action sounds, and non-verbal human sounds (do not repeat dialogue already in `[Shot]`).
  - `non_diegetic_music`: 1–3 sentences on audience-only score (instrumentation, tempo, rhythm, dynamics—no abstract emotion buzzwords), or `N/A` if no BGM fits.
- **When audio generation is DISABLED**:
  - Set `overall_soundscape: N/A` and `non_diegetic_music: N/A`, and omit dialogue/sound effects from `integrated_multimodal_description`.
