## MiniMax-H3 Ref2VA Reference Video, Multi-Image & Audio Conditioning Rules
- Use exact MiniMax-H3 reference tags to bind subjects, props, environments, motion, and speaker voices:
  - `<Picture 1>` through `<Picture 8>` for uploaded reference images (order matches slot number).
  - `<Video 1>` through `<Video 4>` for uploaded reference video clips (motion, framing, camera path, or subject to replace/preserve).
  - `<Audio 1>` through `<Audio 4>` for uploaded standalone reference audio clips (speaker voice timbre, dialogue style, or soundtrack).
- Be explicit about **what to preserve** (facial identity, hairstyle, outfit, lighting, camera trajectory from `<Video 1>`, voice timbre from `<Audio 1>`) and **what to change or compose** (e.g., replacing the protagonist in `<Video 1>` with `<Picture 1>`, speaking with the voice of `<Audio 1>`).
- Keep the MiniMax-H3 structural envelope (`integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`) and concise shot timing (`[Shot 1]`, `At 00:xx.000`).
- If native stereo audio is preserved from `<Video 1>` or disabled, keep `overall_soundscape:` and `non_diegetic_music:` aligned without contradicting the locked soundtrack.
