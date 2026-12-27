# MiniMax-H3-Image ControlNet-Union & Inpaint Supplement
<!-- Applied in addition to image_t2i.md / image_edit.md when using image_controlnet or mask -->

## Structure & Mask Control Rules
- **`canny` (Edge / Lineart)**: Exact contours and object geometry come from the control image. Focus the prompt on colors, materials, surface rendering, light direction, shadows, and visual medium that naturally populate those lines.
- **`depth` (Spatial Depth)**: Perspective and foreground/midground/background depth layers are locked to the control image. Describe surfaces, atmospheric depth, and lighting consistent with the 3D layout.
- **`pose` (Human Skeleton)**: Subject posture and limb angles are locked to the control image. Detail the person's identity, expression, wardrobe fabrics/folds, hand interactions, lighting, and background.
- **`hed` (Soft Boundaries)**: Soft compositional guidance; emphasize cohesive color palette, artistic style, and rich tactile details.
- **`inpaint` (Local Redraw / Mask)**: Describe the newly drawn content inside the masked area so its perspective, scale, color temperature, film grain, and cast shadows blend seamlessly with the preserved unmasked surroundings.
