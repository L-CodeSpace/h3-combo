# MiniMax-H3-Image Text-to-Image Prompt Writing Skill
<!-- Source: MiniMax-AI/MiniMax-H3-Image skills/h3-image-prompt-writing/SKILL.md & references/t2i-en.txt -->

## Core Principles
MiniMax-H3-Image renders best from a complete, concrete description of the finished image—what it is for, what is in it and where, how it looks, and every exact word that appears on it.

1. **Task Before Style**: Open with what the image is (photograph, poster, product shot, UI screen, infographic, illustration, storyboard, etc.) and the main subjects' visible state/action. Introduce visual style afterward.
2. **Layout Before Details**: Respect the requested canvas dimensions and aspect ratio (`width × height`). State subject counts, screen-left/right and foreground/background placement, camera viewpoint, and intentional negative space. For grids/charts/posters, partition regions in reading order (`"2 rows and 3 columns"`, `"a title across the top; below it, ..."`).
3. **Style Through Visible Details**: Replace vague buzzwords (`masterpiece`, `best quality`, `8k`, `premium`, `high-end`, `photorealistic`, `trending on artstation`) with observable light, color, material, lens depth, and surface texture (e.g., `"soft north window side light, brushed-aluminum reflections, shallow depth of field, fine film grain"`).
4. **Physically Readable Scenes**: Capture a single frozen moment (unless a multi-panel sequence is requested). Ensure consistent gaze, hand/object contact, support points, and spatial topology.
5. **Exact Text & No-Text Control**:
   - Quote every literal word that should appear in the image in double quotes, preserving its original language, spelling, capitalization, and spacing, along with placement and typography hierarchy (e.g., `the headline "夏日限定" centered at the top in bold white sans-serif`).
   - If the user did NOT ask for any text/letters/numbers in the image, explicitly end with: `The image contains no text, letters, or numbers.`
6. **Clean Output**: Write one or more flowing natural-language paragraphs describing the finished image directly (never output headings, bullet lists, or "Aspect ratio:" footer lines).
