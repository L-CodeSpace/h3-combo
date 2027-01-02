import type {
  CachedArtifactSummary,
  ImageRecipe,
  QualityPreset,
  StoredJobEntry,
  StoredJobParams,
  VideoRecipe,
  WorkbenchTab,
} from "../types";

const STORAGE_KEY = "h3_combo_recent_jobs_v1";
const MAX_STORED_JOBS = 50;
export const RECENT_FETCH_LIMIT = 5;

export function readTelaRecipe(value: unknown): VideoRecipe | undefined {
  if (!value || typeof value !== "object") return;
  const r: Record<string, unknown> = Object.fromEntries(Object.entries(value));
  const { model, sampler, attention, spectral, decoder, refiner } = r;
  if (
    (model === "wan2.2-t2v-a14b" || model === "wan2.2-i2v-a14b") &&
    (sampler === "wan-lightning4" ||
      sampler === "wan-lightning8" ||
      sampler === "wan-native")
  ) {
    return {
      model,
      encoder: "umt5-xxl",
      sampler,
      attention: "dense",
      spectral: "off",
      decoder: "wan22-vae",
      refiner: "auto",
    };
  }
  const normSampler = sampler === "turbo4" ? "anyflow4" : sampler;
  if (
    (model === "tela-int8" ||
      model === "tela-w4a8" ||
      model === "tela-ref2va-int8" ||
      model === "tela-ref2va-w4a8" ||
      model === "tela-ref2va-singularity-v3" ||
      model === "tela-viggle-swap-w4a8" ||
      model === "tela-viggle-edit-w4a8") &&
    (normSampler === "piflow2" ||
      normSampler === "piflow4" ||
      normSampler === "anyflow4" ||
      normSampler === "anyflow6" ||
      normSampler === "pika6" ||
      normSampler === "viggle6") &&
    (attention === "dense" ||
      attention === "spark" ||
      attention === "spark-full") &&
    (spectral === "off" || spectral === "on") &&
    (decoder === "vae-fp16" || decoder === "vae-int8" || decoder === "dwd") &&
    (refiner === undefined || refiner === "auto" || refiner === "host")
  ) {
    return {
      model,
      encoder: "text-w4a8",
      sampler: normSampler,
      attention,
      spectral,
      decoder,
      refiner: refiner ?? "auto",
    };
  }
}

export function readImageRecipe(value: unknown): ImageRecipe | undefined {
  if (!value || typeof value !== "object") return;
  const raw = Object.fromEntries(Object.entries(value));
  const model = raw.model;
  if (model === "ideogram-4.6") {
    return {
      model: "ideogram-4.6",
      encoder: "qwen3vl-8b-int8",
      attention: "dense",
      spectral: "off",
      decoder: "flux2-vae",
      canvas: "native",
      cleanup: "raw",
      steps: typeof raw.steps === "number" ? raw.steps : 12,
      snapback: raw.snapback === "off" ? "off" : "on",
    };
  }
  if (model === "qwen-image-2.1-turbo") {
    return {
      model: "qwen-image-2.1-turbo",
      encoder: "qwen3vl-8b-sdnq4",
      attention: "dense",
      spectral: "off",
      decoder: "qwen21-vae",
      canvas: "native",
      cleanup: "raw",
      steps: typeof raw.steps === "number" ? raw.steps : 8,
      snapback: "off",
    };
  }
  if (model === "flux-3-klein") {
    return {
      model: "flux-3-klein",
      encoder: "qwen3vl-4b-sdnq4",
      attention: "dense",
      spectral: "off",
      decoder: "flux3-vae",
      canvas: "native",
      cleanup: "raw",
      steps: typeof raw.steps === "number" ? raw.steps : 16,
      snapback: "off",
    };
  }
  if (model === "krea-2-turbo") {
    return {
      model: "krea-2-turbo",
      encoder: "qwen3vl-8b-sdnq4",
      attention: "dense",
      spectral: "off",
      decoder: "krea2-vae",
      canvas: "native",
      cleanup: "raw",
      steps: typeof raw.steps === "number" ? raw.steps : 8,
      snapback: "off",
    };
  }
  // 历史缓存中已移除的旧 Diffusers 模型自动回退到 MiniMax H3-Image
  if (model === "z-image-turbo") {
    return {
      model: "tela-image",
      encoder: "text-w4a8",
      attention: "dense",
      spectral: "off",
      decoder: "h3-image-fp16",
      canvas: "native",
      cleanup: "raw",
      steps: 6,
      snapback: "on",
    };
  }
  const {
    attention,
    spectral,
    decoder = "h3-image-fp16",
    canvas = "native",
    cleanup = "raw",
  } = raw;
  if (
    (model === "tela-image" || model === "tela-image-w4a8") &&
    (attention === "spark" || attention === "dense") &&
    (spectral === "on" || spectral === "off")
  ) {
    if (canvas !== "native" && canvas !== "min-4mp") return;
    if (cleanup !== "raw" && cleanup !== "flat") return;
    return {
      model,
      encoder: "text-w4a8",
      attention,
      spectral,
      decoder: decoder === "ostris-vae" ? "ostris-vae" : "h3-image-fp16",
      canvas,
      cleanup,
      steps: 6,
      snapback: "on",
    };
  }
}

const VALID_PRESETS = new Set<QualityPreset>([
  "480p",
  "720p",
  "1080p",
  "1k",
  "2k",
  "4k",
]);

export function readNoise(r: Record<string, unknown> | undefined) {
  const params: Pick<
    StoredJobParams,
    "seed" | "variation_strength" | "variation_seed"
  > = {};
  if (!r) return params;
  if (typeof r.seed === "number" && Number.isFinite(r.seed)) params.seed = r.seed;
  const { variation_seed: other, variation_strength: strength } = r;
  if (
    typeof strength === "number" &&
    Number.isInteger(strength) &&
    strength > 0 &&
    strength <= 100 &&
    typeof other === "number" &&
    Number.isSafeInteger(other) &&
    other >= 0
  ) {
    params.variation_strength = strength;
    params.variation_seed = other;
  }
  return params;
}

export function readDynamicPrompt(r: Record<string, unknown> | undefined) {
  const params: Pick<
    StoredJobParams,
    "dynamic_prompts" | "dynamic_prompt_mode" | "dynamic_prompt_template"
  > = {};
  if (!r) return params;
  if (typeof r.dynamic_prompts === "boolean") {
    params.dynamic_prompts = r.dynamic_prompts;
  }
  if (
    r.dynamic_prompt_mode === "random" ||
    r.dynamic_prompt_mode === "combinatorial"
  ) {
    params.dynamic_prompt_mode = r.dynamic_prompt_mode;
  }
  if (
    typeof r.dynamic_prompt_template === "string" &&
    r.dynamic_prompt_template.length > 0
  ) {
    params.dynamic_prompt_template = r.dynamic_prompt_template;
  }
  return params;
}

function coerceTab(raw: unknown): WorkbenchTab | undefined {
  if (raw === "tela" || raw === "video") return "tela";
  if (raw === "image_tela" || raw === "image") return "image_tela";
  return undefined;
}

function parseParams(value: unknown): StoredJobParams | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const r = value as Record<string, unknown>;
  const tab = coerceTab(r.tab);
  if (!tab) return undefined;
  const params: StoredJobParams = {
    tab,
    ...readNoise(r),
    ...readDynamicPrompt(r),
  };
  if (tab === "tela") params.tela_recipe = readTelaRecipe(r.tela_recipe);
  if (tab === "image_tela") {
    params.image_recipe = readImageRecipe(r.image_recipe ?? r.tela_recipe);
  }
  if (typeof r.width === "number" && Number.isFinite(r.width)) params.width = r.width;
  if (typeof r.height === "number" && Number.isFinite(r.height)) params.height = r.height;
  if (typeof r.duration_sec === "number" && Number.isFinite(r.duration_sec)) {
    params.duration_sec = r.duration_sec;
  }
  if (typeof r.steps === "number" && Number.isFinite(r.steps)) {
    params.steps = r.steps;
  } else if (r.steps === null) {
    params.steps = null;
  }
  if (typeof r.generate_audio === "boolean") params.generate_audio = r.generate_audio;
  if (
    r.video_mode === "t2v" ||
    r.video_mode === "fl2va" ||
    r.video_mode === "ref2va" ||
    r.video_mode === "remake" ||
    r.video_mode === "extend" ||
    r.video_mode === "dub"
  ) {
    params.video_mode = r.video_mode;
  }
  if (typeof r.has_canvas === "boolean") params.has_canvas = r.has_canvas;
  if (typeof r.has_mask === "boolean") params.has_mask = r.has_mask;
  if (typeof r.denoise === "number" && Number.isFinite(r.denoise)) {
    params.denoise = r.denoise;
  }
  if (typeof r.facefix === "boolean") params.facefix = r.facefix;
  if (r.extend_anchor === "tail" || r.extend_anchor === "head") {
    params.extend_anchor = r.extend_anchor;
  }
  if (typeof r.remake_pins === "string" && r.remake_pins.trim()) {
    params.remake_pins = r.remake_pins.trim();
  }
  if (typeof r.negative_prompt === "string" && r.negative_prompt.trim()) {
    params.negative_prompt = r.negative_prompt.trim();
  }
  if (typeof r.guidance_scale === "number" && Number.isFinite(r.guidance_scale)) {
    params.guidance_scale = r.guidance_scale;
  }
  if (
    typeof r.guidance_scale_2 === "number" &&
    Number.isFinite(r.guidance_scale_2)
  ) {
    params.guidance_scale_2 = r.guidance_scale_2;
  }
  if (
    r.audio_mode === "auto" ||
    r.audio_mode === "generate" ||
    r.audio_mode === "forced" ||
    r.audio_mode === "none"
  ) {
    params.audio_mode = r.audio_mode;
  }
  if (typeof r.match_ref_size === "boolean") params.match_ref_size = r.match_ref_size;
  if (typeof r.remove_background === "boolean") {
    params.remove_background = r.remove_background;
  }
  if (r.matting_model === "ben2" || r.matting_model === "birefnet") {
    params.matting_model = r.matting_model;
  }
  if (typeof r.ref_count === "number" && Number.isFinite(r.ref_count)) {
    params.ref_count = r.ref_count;
  }
  if (
    typeof r.ref_video_count === "number" &&
    Number.isFinite(r.ref_video_count)
  ) {
    params.ref_video_count = r.ref_video_count;
  }
  if (
    typeof r.ref_audio_count === "number" &&
    Number.isFinite(r.ref_audio_count)
  ) {
    params.ref_audio_count = r.ref_audio_count;
  }
  if (typeof r.has_first_frame === "boolean") {
    params.has_first_frame = r.has_first_frame;
  }
  if (typeof r.has_last_frame === "boolean") {
    params.has_last_frame = r.has_last_frame;
  }
  if (
    typeof r.quality_preset === "string" &&
    VALID_PRESETS.has(r.quality_preset as QualityPreset)
  ) {
    params.quality_preset = r.quality_preset as QualityPreset;
  }
  return params;
}

function parseArtifacts(value: unknown): CachedArtifactSummary[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const result: CachedArtifactSummary[] = [];
  for (const item of value) {
    if (typeof item !== "object" || item === null) continue;
    const r = item as Record<string, unknown>;
    if (typeof r.filename !== "string" || typeof r.download_url !== "string") {
      continue;
    }
    result.push({
      filename: r.filename,
      content_type:
        typeof r.content_type === "string"
          ? r.content_type
          : "application/octet-stream",
      size_bytes:
        typeof r.size_bytes === "number" && Number.isFinite(r.size_bytes)
          ? r.size_bytes
          : 0,
      download_url: r.download_url,
      thumbnail_data_url:
        typeof r.thumbnail_data_url === "string"
          ? r.thumbnail_data_url
          : undefined,
    });
  }
  return result.length > 0 ? result : undefined;
}

function parseStoredEntry(value: unknown): StoredJobEntry | null {
  if (typeof value !== "object" || value === null) return null;
  const record = value as Record<string, unknown>;
  if (typeof record.job_id !== "string" || !record.job_id.trim()) return null;
  return {
    job_id: record.job_id,
    owner_id: typeof record.owner_id === "string" ? record.owner_id : undefined,
    feature_id: typeof record.feature_id === "string" ? record.feature_id : "",
    prompt: typeof record.prompt === "string" ? record.prompt : "",
    source: record.source === "manual" ? "manual" : "local",
    saved_at:
      typeof record.saved_at === "string"
        ? record.saved_at
        : new Date().toISOString(),
    params: parseParams(record.params),
    artifacts: parseArtifacts(record.artifacts),
  };
}

export function readStoredJobs(): StoredJobEntry[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const entries: StoredJobEntry[] = [];
    for (const item of parsed) {
      const valid = parseStoredEntry(item);
      if (valid) entries.push(valid);
    }
    return entries;
  } catch {
    return [];
  }
}

export function writeStoredJobs(list: StoredJobEntry[]): void {
  const capped = list.slice(0, MAX_STORED_JOBS);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(capped));
    return;
  } catch {
    // 本地配额紧张时，从最旧记录起逐步淘汰缩略图 DataURL
  }

  const trimmed = capped.map((entry) => ({
    ...entry,
    artifacts: entry.artifacts?.map((a) => ({ ...a })),
  }));
  for (let i = trimmed.length - 1; i >= 0; i--) {
    const item = trimmed[i];
    if (!item?.artifacts) continue;
    let stripped = false;
    for (const art of item.artifacts) {
      if (art.thumbnail_data_url) {
        art.thumbnail_data_url = undefined;
        stripped = true;
      }
    }
    if (!stripped) continue;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
      return;
    } catch {
      // 继续清理
    }
  }
}

export function upsertStoredJob(
  current: StoredJobEntry[],
  entry: Omit<StoredJobEntry, "saved_at">
): StoredJobEntry[] {
  const existing = current.find((item) => item.job_id === entry.job_id);
  const filtered = current.filter((item) => item.job_id !== entry.job_id);
  const next: StoredJobEntry[] = [
    {
      ...existing,
      ...entry,
      prompt: entry.prompt.slice(0, 1000),
      params: entry.params ?? existing?.params,
      artifacts: entry.artifacts ?? existing?.artifacts,
      saved_at: new Date().toISOString(),
    },
    ...filtered,
  ].slice(0, MAX_STORED_JOBS);
  writeStoredJobs(next);
  return next;
}

export function mergeStoredJobArtifacts(
  current: StoredJobEntry[],
  jobId: string,
  artifacts: CachedArtifactSummary[]
): StoredJobEntry[] {
  let changed = false;
  const next = current.map((item) => {
    if (item.job_id !== jobId) return item;
    changed = true;
    const prevByFile = new Map(
      (item.artifacts ?? []).map((a) => [a.filename, a])
    );
    const merged = artifacts.map((art) => {
      const prev = prevByFile.get(art.filename);
      return {
        ...art,
        thumbnail_data_url: art.thumbnail_data_url ?? prev?.thumbnail_data_url,
      };
    });
    return { ...item, artifacts: merged };
  });
  if (changed) {
    writeStoredJobs(next);
  }
  return changed ? next : current;
}
