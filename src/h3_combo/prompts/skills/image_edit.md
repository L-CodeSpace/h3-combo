# MiniMax-H3-Image Multi-Reference Edit Prompt Writing Skill
<!-- Source: MiniMax-AI/MiniMax-H3-Image skills/h3-image-prompt-writing/SKILL.md & references/edit-en.txt -->

## Output Structure (One Continuous Plain-Text Paragraph, No Headings)
Write a single flowing paragraph strictly in this 3-stage order (do NOT print stage headings):
**Stage 1: Source Definitions -> Stage 2: Target Overview & Independent Relationships -> Stage 3: Changed & New Details**

### Stage 1: Define Referenced Content
- Inspect every supplied reference image closely in order (`<Picture 1>`, `<Picture 2>`, ...).
- Define each tracked element concisely grounded in what is actually visible:
  `The red cup on the left in <Picture 1> is <Subject 1>. The beige coat in <Picture 2> is <Subject 2>.`
- Assign `<Subject N>` only to elements needing an independent preservation/transfer relationship (person, object, text block, background, pose, or transferable property). Do not assign a `<Subject N>` to wholly removed or brand-new elements.
- If a visible text block is being edited or preserved, transcribe its clearly readable text once accurately in its original language.

### Stage 2: Target Overview & Independent Relationships
- Begin the overview with `The target image ...` describing the finished visual state (never phrase as an editing command—narrate the finished result, e.g., `"The former location is filled by continuous wooden tabletop."`).
- State each defined Subject's exact relationship:
  - **Fully preserved**: Exact standalone sentence `<Subject N> is fully preserved.` (do NOT re-describe its appearance afterward).
  - **Partially preserved**: State `<Subject N> is partially preserved;`, naming what stays unchanged and what changes.
  - **Attribute transfer**: `<Subject 2> supplies the exact color/texture transferred to <Subject 1>.` (state that donor shape/material is not imported if only a property is borrowed).
  - **Weak reference**: `<Subject 2> serves as a weak style reference for ..., with freely adapted forms.`

### Stage 3: Complete Changed & New Details
- Elaborate only the changed or newly introduced regions: concrete materials, lighting integration, cast shadows, reflections, spatial contact, and depth matching the preserved surroundings.
- For text edits, quote the complete new text verbatim in its original language and state `no other lettering is added` unless requested.
- Honor the target canvas aspect ratio (`width × height`) and describe any reframing or newly exposed margins naturally.
- Stop once the finished result is completely specified; never pad with quality buzzwords.
