## MiniMax-H3 Ref2VA Reference Video & Multi-Image Conditioning Rules
- Use exact MiniMax-H3 reference tags to bind subjects, props, environments, and motion:
  - `<Picture 1>`, `<Picture 2>`, `<Picture 3>`, `<Picture 4>` for uploaded reference images (order matches slot number).
  - `<Video 1>`, `<Video 2>` for uploaded reference video clips (motion, framing, camera path, or subject to replace/preserve).
- Be explicit about **what to preserve** (facial identity, hairstyle, outfit, lighting, camera trajectory from `<Video 1>`) and **what to change or compose** (e.g., replacing the protagonist in `<Video 1>` with the person from `<Picture 1>`, placing the product in `<Picture 2>` into the scene).
- Keep the MiniMax-H3 structural envelope (`integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`) and concise shot timing (`[Shot 1]`, `At 00:xx.000`).
- If native stereo audio is preserved from `<Video 1>` or disabled, keep `overall_soundscape:` and `non_diegetic_music:` aligned with the scene without contradicting the original soundtrack.
