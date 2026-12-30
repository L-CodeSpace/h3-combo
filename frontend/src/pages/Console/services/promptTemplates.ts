export type PromptTemplateCategory = "image" | "video" | "any";

export interface PromptTemplateItem {
  id: string;
  name: string;
  category: PromptTemplateCategory;
  template: string;
  createdAt: number;
}

export interface PromptWildcardItem {
  id: string;
  name: string;
  items: string[];
}

export const PROMPT_TEMPLATES_STORAGE_KEY = "h3_combo_prompt_templates_v1";
export const PROMPT_WILDCARDS_STORAGE_KEY = "h3_combo_wildcards_v1";

const DEFAULT_PROMPT_TEMPLATES: ReadonlyArray<PromptTemplateItem> = [
  {
    id: "seed-casino-fantasy-character",
    name: "奇幻赌场角色抽卡",
    category: "image",
    template:
      "精美的{奇幻赌场女荷官|神秘魔术师|机械发牌员|霓虹猫耳贵族}半身立绘，身着{黑金丝绒礼服|绯红哥特长裙|翡翠刺绣燕尾服}，手中轻抛{发光金筹码|悬浮扑克牌|水晶骰子}，背景为{赛博霓虹水晶大厅|复古鎏金穹顶赌场|星空魔法圆桌}，{3::电影级轮廓光|1::柔和体积光}，8K 概念艺术，细腻材质",
    createdAt: 1735560000000,
  },
  {
    id: "seed-cinematic-scifi-video",
    name: "电影感科幻运镜视频",
    category: "video",
    template:
      "{缓缓推进的低角度长镜头|环绕航拍镜头|手持跟随镜头}，展现{赛博朋克雨夜立交桥|火星赤红峡谷基地|轨道空间站观景台}，{全息广告在雨雾中闪烁|穿梭机尾焰划破暮色|巨型星环在云层后升起}，{3::冷青与琥珀霓虹配色|1::银白极简未来配色}，IMAX 电影质感，伴随低沉合成器氛围音与细腻环境声",
    createdAt: 1735560060000,
  },
];

const DEFAULT_WILDCARDS: ReadonlyArray<PromptWildcardItem> = [
  {
    id: "seed-wc-role",
    name: "角色",
    items: [
      "赛博赏金猎人",
      "奇幻精灵法师",
      "复古蒸汽朋克侦探",
      "未来宇航员",
      "东方水墨剑客",
    ],
  },
  {
    id: "seed-wc-palette",
    name: "配色",
    items: [
      "黑金鎏光",
      "赛博霓虹青紫",
      "莫兰迪低饱和灰粉",
      "温暖日落琥珀",
      "极简黑白高对比",
    ],
  },
  {
    id: "seed-wc-style",
    name: "风格",
    items: [
      "电影级写实摄影",
      "吉卜力手绘动画",
      "3D 盲盒潮玩渲染",
      "厚涂奇幻概念原画",
      "胶片纪实颗粒",
    ],
  },
];

function createId(prefix: string): string {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return `${prefix}-${crypto.randomUUID().slice(0, 8)}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random()
    .toString(36)
    .slice(2, 6)}`;
}

function readStorageRaw(key: string): string | null {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorageRaw(key: string, value: string): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

function cloneDefaultTemplates(): PromptTemplateItem[] {
  return DEFAULT_PROMPT_TEMPLATES.map((item) => ({ ...item }));
}

function cloneDefaultWildcards(): PromptWildcardItem[] {
  return DEFAULT_WILDCARDS.map((item) => ({
    ...item,
    items: [...item.items],
  }));
}

function normalizeCategory(raw: unknown): PromptTemplateCategory {
  if (raw === "image" || raw === "video" || raw === "any") return raw;
  return "any";
}

function loadAllPromptTemplates(): PromptTemplateItem[] {
  const raw = readStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY);
  if (raw === null) {
    const seeded = cloneDefaultTemplates();
    writeStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY, JSON.stringify(seeded));
    return seeded;
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      const seeded = cloneDefaultTemplates();
      writeStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY, JSON.stringify(seeded));
      return seeded;
    }
    const valid: PromptTemplateItem[] = [];
    for (const entry of parsed) {
      if (!entry || typeof entry !== "object") continue;
      const obj = entry as Record<string, unknown>;
      const id = typeof obj.id === "string" && obj.id.trim() ? obj.id : "";
      const name =
        typeof obj.name === "string" && obj.name.trim() ? obj.name.trim() : "";
      const template = typeof obj.template === "string" ? obj.template : "";
      const createdAt =
        typeof obj.createdAt === "number" && Number.isFinite(obj.createdAt)
          ? obj.createdAt
          : Date.now();
      if (!id || !name || !template.trim()) continue;
      valid.push({
        id,
        name,
        category: normalizeCategory(obj.category),
        template,
        createdAt,
      });
    }
    return valid;
  } catch {
    const seeded = cloneDefaultTemplates();
    writeStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY, JSON.stringify(seeded));
    return seeded;
  }
}

export function listPromptTemplates(
  category?: PromptTemplateCategory
): PromptTemplateItem[] {
  const all = loadAllPromptTemplates();
  if (!category || category === "any") return all;
  return all.filter(
    (item) => item.category === category || item.category === "any"
  );
}

export function savePromptTemplate(input: {
  id?: string;
  name: string;
  category: PromptTemplateCategory;
  template: string;
}): PromptTemplateItem[] {
  const name = input.name.trim();
  const template = input.template.trim();
  const all = loadAllPromptTemplates();
  if (!name || !template) return all;

  const existingIdx = input.id
    ? all.findIndex((item) => item.id === input.id)
    : -1;

  let next: PromptTemplateItem[];
  if (existingIdx >= 0) {
    next = all.map((item, idx) =>
      idx === existingIdx
        ? {
            ...item,
            name,
            category: input.category,
            template,
          }
        : item
    );
  } else {
    const created: PromptTemplateItem = {
      id: createId("tpl"),
      name,
      category: input.category,
      template,
      createdAt: Date.now(),
    };
    next = [created, ...all];
  }

  writeStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY, JSON.stringify(next));
  return next;
}

export function deletePromptTemplate(id: string): PromptTemplateItem[] {
  const next = loadAllPromptTemplates().filter((item) => item.id !== id);
  writeStorageRaw(PROMPT_TEMPLATES_STORAGE_KEY, JSON.stringify(next));
  return next;
}

export function listWildcards(): PromptWildcardItem[] {
  const raw = readStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY);
  if (raw === null) {
    const seeded = cloneDefaultWildcards();
    writeStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY, JSON.stringify(seeded));
    return seeded;
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      const seeded = cloneDefaultWildcards();
      writeStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY, JSON.stringify(seeded));
      return seeded;
    }
    const valid: PromptWildcardItem[] = [];
    for (const entry of parsed) {
      if (!entry || typeof entry !== "object") continue;
      const obj = entry as Record<string, unknown>;
      const id = typeof obj.id === "string" && obj.id.trim() ? obj.id : "";
      const name =
        typeof obj.name === "string" && obj.name.trim() ? obj.name.trim() : "";
      const rawItems = Array.isArray(obj.items) ? obj.items : [];
      const items = rawItems
        .filter((x): x is string => typeof x === "string")
        .map((x) => x.trim())
        .filter(Boolean);
      if (!id || !name || items.length === 0) continue;
      valid.push({ id, name, items });
    }
    return valid;
  } catch {
    const seeded = cloneDefaultWildcards();
    writeStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY, JSON.stringify(seeded));
    return seeded;
  }
}

export function parseWildcardItemsInput(raw: string): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const part of raw.split(/[\r\n,，、|]+/)) {
    const cleaned = part.trim();
    if (!cleaned || seen.has(cleaned)) continue;
    seen.add(cleaned);
    result.push(cleaned);
  }
  return result;
}

export function saveWildcard(input: {
  id?: string;
  name: string;
  items: string[];
}): PromptWildcardItem[] {
  const name = input.name.trim().replace(/^__+|__+$/g, "");
  const items = Array.from(
    new Set(input.items.map((item) => item.trim()).filter(Boolean))
  );
  const all = listWildcards();
  if (!name || items.length === 0) return all;

  const existingIdx = input.id
    ? all.findIndex((item) => item.id === input.id)
    : all.findIndex(
        (item) => item.name.toLowerCase() === name.toLowerCase()
      );

  let next: PromptWildcardItem[];
  if (existingIdx >= 0) {
    next = all.map((item, idx) =>
      idx === existingIdx
        ? {
            ...item,
            name,
            items,
          }
        : item
    );
  } else {
    next = [
      ...all,
      {
        id: createId("wc"),
        name,
        items,
      },
    ];
  }

  writeStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY, JSON.stringify(next));
  return next;
}

export function deleteWildcard(id: string): PromptWildcardItem[] {
  const next = listWildcards().filter((item) => item.id !== id);
  writeStorageRaw(PROMPT_WILDCARDS_STORAGE_KEY, JSON.stringify(next));
  return next;
}

function escapeDynamicBranchText(raw: string): string {
  return raw.replace(/([\\{}|])/g, "\\$1");
}

export function wildcardToDynamicGroup(
  wildcard: Pick<PromptWildcardItem, "items">
): string {
  const cleaned = wildcard.items.map((item) => item.trim()).filter(Boolean);
  if (cleaned.length === 0) return "";
  if (cleaned.length === 1) return cleaned[0]!;
  return `{${cleaned.map(escapeDynamicBranchText).join("|")}}`;
}

const WILDCARD_TOKEN_RE = /__([^\r\n{}|]+?)__/g;

export function expandWildcardsToDynamicSyntax(
  text: string,
  wildcards: ReadonlyArray<Pick<PromptWildcardItem, "name" | "items">>
): string {
  if (!text || !text.includes("__") || wildcards.length === 0) {
    return text;
  }

  const exactMap = new Map<string, Pick<PromptWildcardItem, "name" | "items">>();
  const lowerMap = new Map<string, Pick<PromptWildcardItem, "name" | "items">>();
  for (const wc of wildcards) {
    const key = wc.name.trim();
    if (!key || wc.items.length === 0) continue;
    exactMap.set(key, wc);
    const lower = key.toLowerCase();
    if (!lowerMap.has(lower)) {
      lowerMap.set(lower, wc);
    }
  }

  return text.replace(WILDCARD_TOKEN_RE, (fullMatch, rawName: string) => {
    const key = rawName.trim();
    if (!key) return fullMatch;
    const matched = exactMap.get(key) ?? lowerMap.get(key.toLowerCase());
    if (!matched) return fullMatch;
    const replacement = wildcardToDynamicGroup(matched);
    return replacement || fullMatch;
  });
}

export function hasExpandableWildcards(
  text: string,
  wildcards: ReadonlyArray<Pick<PromptWildcardItem, "name" | "items">>
): boolean {
  if (!text || !text.includes("__") || wildcards.length === 0) {
    return false;
  }
  return expandWildcardsToDynamicSyntax(text, wildcards) !== text;
}
