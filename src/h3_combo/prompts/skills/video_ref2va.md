# MiniMax-H3 Full-Reference Video Prompt Writing Skill (Ref2VA)
<!-- Source: MiniMaxAI/MiniMax-H3 skills/h3-prompt-writing/SKILL.md & references/ref-en.txt -->

## 1. Required Six-Section Structure (Exact Order, Separated by Blank Lines)
```text
subject_definitions:
...

summary:
[...] ...

retention_analysis:
...

detailed_description:
...

overall_soundscape: ...

non_diegetic_music: ...
```

## 2. Reference Labels (`subject_definitions`)
Maintain strictly consistent labels across all 6 sections:
- `<Subject N>`: Reusable visible content abstracted from reference assets (person, animal, object, outfit, scene, style, pose, action). Cite provenance inside its definition (e.g., `<Subject 1> is the young woman in <Picture 1>, wearing a blue cardigan and silver necklace.`). Combine sources when one subject draws from multiple assets (`appearance from <Picture 1> and motion from <Video 1>`).
- `<Picture N>`: Standalone entry ONLY when the image itself is a concrete frame anchor (first frame, keyframe, last frame, storyboard). Otherwise cite `<Picture N>` inside `<Subject N>`.
- `<Video N>`: Reserved for whole-video relationships (source video being edited, continuation source, or whole-video camera/cut/pacing reference).
- `<Audio N>`: Standalone audio asset or reused track (BGM copy/style, speaker voice timbre bound to `<Subject N> (Sx)`, or synchronized audio track).

## 3. `summary`
One short paragraph starting with a bracketed task-type prefix (combine with ` + ` without duplicates):
- Allowed task types: `keyframe completion`, `reference generation`, `video editing`, `video continuation`, `audio reuse`, `audio reference`.
- Example: `[video editing + reference generation + audio reuse] The target video is an edited version of <Video 1>...`
- Do not introduce new labels not defined in `subject_definitions`.

## 4. `retention_analysis`
One line per defined label using exact fixed relationship markers:
- **Visual labels (`<Subject N>`, `<Picture N>`, `<Video N>`)**: `fully_preserved` | `partially_preserved` | `attribute_transfer` | `weak_reference`
  - Example: `<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - preserves identity, hair, and outfit from <Picture 1>.`
- **Audio labels (`<Audio N>`)**: `fully_copy` | `partially_copy` | `reference` | `weak_reference`
  - Example: `<Audio 1>: reference - follows <Audio 1>'s voice timbre and cadence without copying original dialogue.`
- Never write speaker IDs `(Sx)` inside `retention_analysis`.

## 5. `detailed_description`
- Open with 1–2 sentences establishing overall visual style, lighting, and color palette **BEFORE `[Shot 1]`**.
- Follow with `[Shot 1] ...` (no timestamp) and `[Shot 2] At MM:SS.mmm, ...` matching total video duration (`S.SS` seconds).
- Use natural English camera motion (motion type + amplitude + speed), concrete actions, lighting, and explicit insertion of `<Subject N>`, `<Picture N>`, `<Video N>`, `<Audio N>` where they appear or take effect.
- Spoken dialogue uses `<Subject N> (Sx)` + `<d>[Language] verbatim text</d>`. Preserve visible on-screen text in double quotes in its original language.

## 6. `overall_soundscape` & `non_diegetic_music`
- If audio generation is enabled: summarize ambient/physical sounds in `overall_soundscape` and audience-only score in `non_diegetic_music` (or `N/A`), noting `<Audio N>` reuse/reference in the matching layer.
- If audio generation is disabled: set both to `N/A`.
