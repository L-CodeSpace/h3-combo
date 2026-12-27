# MiniMax-H3 Video ControlNet-Union Supplement
<!-- Applied in addition to video_base.md when using video_controlnet_pruned / video_controlnet_pro -->

## ControlNet-Union Guidance Rules
The user has supplied a control video driving the spatial/temporal structure via `ControlNet-Union`:
- **`canny` (Edge / Lineart)**: Structural outlines, silhouettes, and framing geometry are locked to the control video. Focus the prompt on materials, surface textures, colors, lighting direction, weather, and atmospheric rendering that harmonize with the observed composition.
- **`depth` (Spatial Depth)**: Camera perspective, foreground/background layering, and 3D scene distance are locked to the control video. Describe matching architectural/environmental surfaces, atmospheric haze, light falloff, and subject styling without contradicting the spatial layout.
- **`pose` (Human Skeleton / Action)**: Subject body posture, limb trajectories, and timing follow the control video. Describe the character's identity, facial expression, clothing folds reacting to movement, environment, and synchronized physical action sounds.
- **`hed` (Soft Boundaries)**: Broad layout and motion flow follow the control video with higher creative freedom for stylization and texture re-imagining.
- **`inpaint` (Local Region Redraw)**: Preserve unmasked surroundings and lighting consistency while vividly specifying the newly rendered content and seamless edge blending.

## Key Constraints
- Do NOT invent camera movements or shot cuts that conflict with the control video's continuous spatial trajectory (describe camera feel consistent with the reference keyframes).
- Keep the exact MiniMax-H3 base three-field structure (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`) aligned with the target duration.
