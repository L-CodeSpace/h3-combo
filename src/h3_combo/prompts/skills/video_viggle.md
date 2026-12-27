# MiniMax-H3 Viggle Supplement (Animate & Remake)
<!-- Applied in addition to video_ref2va.md when using video_viggle_animate / video_viggle_remake -->

## Mode-Specific Rules
- **Viggle One-Click Character Swap (`video_viggle_animate`)**:
  - `<Video 1>` provides the exact body motion, timing, camera framing, and scene background.
  - `<Picture 1>` defines `<Subject 1>` (target character identity, face, hairstyle, body proportions, and outfit).
  - In `retention_analysis`, mark `<Subject 1>` appearance as `fully_preserved` from `<Picture 1>` and motion/camera/scene dynamics from `<Video 1>` as `attribute_transfer` / `fully_preserved` so the swap looks physically grounded (natural cloth physics, matching scene shadows, foot-ground contact, and lighting integration).
- **Viggle Full-Scene Remake (`video_viggle_remake`)**:
  - `<Video 1>` is the motion, blocking, and camera-rhythm source being remade into a new environment, lighting mood, style, or character appearance (using `<Picture N>` if uploaded).
  - Clearly separate what is retained from `<Video 1>` (choreography, subject trajectory, camera pacing) vs. what is transformed (new setting, weather, time of day, costume, visual style, and matching soundscape).

## Key Constraints
- Follow the six-section Ref2VA format cleanly and keep `<Video 1>` and `<Picture N>` references consistent across all sections.
- Ground lighting reflections, cast shadows, and clothing physics on the new subject so the composite reads as a real single-camera take.
