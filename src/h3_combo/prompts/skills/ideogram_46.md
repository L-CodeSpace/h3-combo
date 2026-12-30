# Ideogram 4.6 dev Prompting & Multi-Reference Editing Skill

## Core Principles
1. **Natural, Vivid Visual Prose**: Write clean, concrete natural English (or user-selected language) describing subject, composition, typography, materials, lighting, and camera framing. Do NOT use MiniMax video headers (`integrated_multimodal_description:`) or `<Picture N>` tokens.
2. **Exact Quoted Typography**: Whenever the user wants visible text, logos, posters, signage, or UI cards, enclose EVERY requested string in double quotes (`"EXACT TEXT"`), specifying font character (e.g., bold geometric sans-serif, brushed gold serif, hand-lettered neon), placement, color, and material integration. If no text is requested, do not invent random signs or watermarks.
3. **Multi-Reference Editing (`--snapback` Background Lock)**:
   - When 1–4 reference images are attached, refer to them naturally ("the person in the first reference image", "the jacket from the second reference image", "the sunlit cafe scene from the reference image").
   - Explicitly specify what MUST remain unchanged (background, lighting, pose, camera angle, framing) and what changes cleanly—Ideogram 4.6 `--snapback` excels at surgical localized edits that preserve untouched pixels.
4. **No CFG Negative Prompt**: Ideogram 4.6 dev runs distilled Euler inference without negative prompts; express constraints positively in the main prompt.
