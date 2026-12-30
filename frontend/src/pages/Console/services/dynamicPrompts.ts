export interface DynamicPromptInspection {
  isDynamic: boolean;
  groupCount: number;
  combinations: number;
  error: string | null;
}

export interface DynamicPromptSegment {
  text: string;
  picked: boolean;
}

export interface DynamicPromptSample {
  text: string;
  segments: DynamicPromptSegment[];
}

type AstNode =
  | { kind: "text"; value: string }
  | {
      kind: "choice";
      minSelect: number;
      maxSelect: number;
      separator: string;
      variants: ChoiceVariant[];
    };

interface ChoiceVariant {
  weight: number;
  nodes: AstNode[];
}

const MAX_COMBINATIONS = 1e12;
const ESCAPABLE_CHARS = new Set(["{", "}", "|", "\\"]);

function unescapeLiteral(raw: string): string {
  let out = "";
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (ch === "\\" && i + 1 < raw.length && ESCAPABLE_CHARS.has(raw[i + 1]!)) {
      out += raw[i + 1]!;
      i += 1;
    } else {
      out += ch;
    }
  }
  return out;
}

function findMatchingClose(src: string, openPos: number): number {
  let depth = 1;
  for (let i = openPos + 1; i < src.length; i++) {
    const ch = src[i]!;
    if (ch === "\\") {
      if (i + 1 < src.length && ESCAPABLE_CHARS.has(src[i + 1]!)) {
        i += 1;
      }
      continue;
    }
    if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function scanTopLevelDelimiters(rawInner: string): {
  dollarPositions: number[];
  firstPipePos: number;
} {
  const dollarPositions: number[] = [];
  let firstPipePos = -1;
  let depth = 0;

  for (let i = 0; i < rawInner.length; i++) {
    const ch = rawInner[i]!;
    if (ch === "\\") {
      if (i + 1 < rawInner.length && ESCAPABLE_CHARS.has(rawInner[i + 1]!)) {
        i += 1;
      }
      continue;
    }
    if (ch === "{") {
      depth += 1;
      continue;
    }
    if (ch === "}") {
      depth = Math.max(0, depth - 1);
      continue;
    }
    if (depth === 0) {
      if (ch === "|" && firstPipePos === -1) {
        firstPipePos = i;
      } else if (
        ch === "$" &&
        rawInner[i + 1] === "$" &&
        dollarPositions.length < 2
      ) {
        dollarPositions.push(i);
        i += 1;
      }
    }
  }

  return { dollarPositions, firstPipePos };
}

function splitTopLevelBranches(body: string): string[] {
  const branches: string[] = [];
  let start = 0;
  let depth = 0;

  for (let i = 0; i < body.length; i++) {
    const ch = body[i]!;
    if (ch === "\\") {
      if (i + 1 < body.length && ESCAPABLE_CHARS.has(body[i + 1]!)) {
        i += 1;
      }
      continue;
    }
    if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth = Math.max(0, depth - 1);
    } else if (ch === "|" && depth === 0) {
      branches.push(body.slice(start, i));
      start = i + 1;
    }
  }
  branches.push(body.slice(start));
  return branches;
}

function parseSamplerSpec(rawSpec: string): {
  minSelect: number;
  maxSelect: number;
} {
  const trimmed = rawSpec.trim();
  const singleMatch = /^(\d+)$/.exec(trimmed);
  if (singleMatch) {
    const n = Number(singleMatch[1]);
    return { minSelect: n, maxSelect: n };
  }
  const rangeMatch = /^(\d*)\s*-\s*(\d*)$/.exec(trimmed);
  if (rangeMatch && (rangeMatch[1] !== "" || rangeMatch[2] !== "")) {
    const maxSelect =
      rangeMatch[2] === "" ? Number.POSITIVE_INFINITY : Number(rangeMatch[2]);
    let minSelect =
      rangeMatch[1] === "" ? (maxSelect === 0 ? 0 : 1) : Number(rangeMatch[1]);
    if (minSelect > maxSelect) {
      throw new SyntaxError(
        `多选范围 "${trimmed}" 无效（最小值不能大于最大值）`
      );
    }
    if (!Number.isFinite(minSelect) || minSelect < 0) {
      throw new SyntaxError(`多选数量 "${trimmed}" 无效`);
    }
    if (minSelect === 0 && maxSelect === 0) {
      minSelect = 0;
    }
    return { minSelect, maxSelect };
  }
  throw new SyntaxError(
    `多选语法 "${trimmed}$$" 无效，请使用如 {2$$A|B|C} 或 {1-3$$A|B|C}`
  );
}

function parseVariantWeight(rawBranch: string): {
  weight: number;
  body: string;
} {
  const negMatch = /^\s*(-\d+(?:\.\d+)?|-\.\d+)\s*::/.exec(rawBranch);
  if (negMatch) {
    throw new SyntaxError(`选项权重 "${negMatch[1]}" 不能为负数`);
  }
  const match = /^\s*(\d+(?:\.\d+)?|\.\d+)\s*::([\s\S]*)$/.exec(rawBranch);
  if (!match) {
    return { weight: 1, body: rawBranch };
  }
  const weight = Number(match[1]);
  if (!Number.isFinite(weight) || weight < 0) {
    throw new SyntaxError(`选项权重 "${match[1]}" 无效`);
  }
  return { weight, body: match[2]! };
}

class DynamicPromptParser {
  groupCount = 0;

  parse(src: string): AstNode[] {
    const nodes: AstNode[] = [];
    let buf = "";
    const flush = () => {
      if (buf.length > 0) {
        nodes.push({ kind: "text", value: buf });
        buf = "";
      }
    };

    let i = 0;
    while (i < src.length) {
      const ch = src[i]!;
      if (ch === "\\") {
        const next = src[i + 1];
        if (next !== undefined && ESCAPABLE_CHARS.has(next)) {
          buf += next;
          i += 2;
        } else {
          buf += "\\";
          i += 1;
        }
      } else if (ch === "{") {
        const closePos = findMatchingClose(src, i);
        if (closePos === -1) {
          throw new SyntaxError("存在未闭合的 '{'，请补全 '}' 或使用 '\\{' 转义");
        }
        flush();
        const rawInner = src.slice(i + 1, closePos);
        nodes.push(...this.parseBraceInner(rawInner));
        i = closePos + 1;
      } else if (ch === "}") {
        throw new SyntaxError("存在多余的 '}'，如需字面量请使用 '\\}' 转义");
      } else {
        buf += ch;
        i += 1;
      }
    }

    flush();
    return nodes;
  }

  private parseBraceInner(rawInner: string): AstNode[] {
    const { dollarPositions, firstPipePos } = scanTopLevelDelimiters(rawInner);
    const firstDollar = dollarPositions[0] ?? -1;
    const hasSampler =
      firstDollar !== -1 && (firstPipePos === -1 || firstDollar < firstPipePos);

    let minSelect = 1;
    let maxSelect = 1;
    let separator = ", ";
    let bodyStart = 0;

    if (hasSampler) {
      const spec = parseSamplerSpec(rawInner.slice(0, firstDollar));
      minSelect = spec.minSelect;
      maxSelect = spec.maxSelect;
      const secondDollar = dollarPositions[1] ?? -1;
      if (secondDollar !== -1) {
        separator = unescapeLiteral(
          rawInner.slice(firstDollar + 2, secondDollar)
        );
        bodyStart = secondDollar + 2;
      } else {
        bodyStart = firstDollar + 2;
      }
    }

    const rawBranches = splitTopLevelBranches(rawInner.slice(bodyStart));

    // Single-branch {foo} without '|' and without '$$' passes through literally
    if (!hasSampler && rawBranches.length === 1) {
      const innerNodes = this.parse(rawInner);
      return [
        { kind: "text", value: "{" },
        ...innerNodes,
        { kind: "text", value: "}" },
      ];
    }

    this.groupCount += 1;
    const variants: ChoiceVariant[] = rawBranches.map((rawBranch) => {
      const { weight, body } = parseVariantWeight(rawBranch);
      return {
        weight,
        nodes: this.parse(body),
      };
    });

    return [
      {
        kind: "choice",
        minSelect,
        maxSelect,
        separator,
        variants,
      },
    ];
  }
}

function cappedAdd(a: number, b: number): number {
  const sum = a + b;
  return sum > MAX_COMBINATIONS ? MAX_COMBINATIONS + 1 : sum;
}

function cappedMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  if (a > MAX_COMBINATIONS / b) return MAX_COMBINATIONS + 1;
  return a * b;
}

function countNodesCombinations(nodes: AstNode[]): number {
  let total = 1;
  for (const node of nodes) {
    if (node.kind === "text") continue;
    const n = node.variants.length;
    const effMax = Math.min(node.maxSelect, n);
    const effMin = Math.min(node.minSelect, effMax);
    const variantCounts = node.variants.map((v) =>
      countNodesCombinations(v.nodes)
    );

    let choiceTotal = 0;
    if (effMin === 1 && effMax === 1) {
      for (const c of variantCounts) {
        choiceTotal = cappedAdd(choiceTotal, c);
      }
    } else {
      // Elementary symmetric polynomial DP for distinct multi-select
      const dp = new Array<number>(effMax + 1).fill(0);
      dp[0] = 1;
      for (let i = 0; i < variantCounts.length; i++) {
        const c = variantCounts[i]!;
        const upper = Math.min(effMax, i + 1);
        for (let j = upper; j >= 1; j--) {
          dp[j] = cappedAdd(dp[j]!, cappedMul(dp[j - 1]!, c));
        }
      }
      for (let k = effMin; k <= effMax; k++) {
        choiceTotal = cappedAdd(choiceTotal, dp[k]!);
      }
    }

    total = cappedMul(total, Math.max(choiceTotal, 1));
    if (total > MAX_COMBINATIONS) return MAX_COMBINATIONS + 1;
  }
  return total;
}

export function inspectDynamicPrompt(text: string): DynamicPromptInspection {
  if (!text || (!text.includes("{") && !text.includes("}"))) {
    return {
      isDynamic: false,
      groupCount: 0,
      combinations: 1,
      error: null,
    };
  }

  try {
    const parser = new DynamicPromptParser();
    const ast = parser.parse(text);
    const isDynamic = parser.groupCount > 0;
    if (!isDynamic) {
      return {
        isDynamic: false,
        groupCount: 0,
        combinations: 1,
        error: null,
      };
    }
    const rawCount = countNodesCombinations(ast);
    return {
      isDynamic: true,
      groupCount: parser.groupCount,
      combinations: Math.min(rawCount, MAX_COMBINATIONS),
      error: null,
    };
  } catch (err) {
    return {
      isDynamic: false,
      groupCount: 0,
      combinations: 1,
      error: err instanceof Error ? err.message : "动态提示词语法有误",
    };
  }
}

export function formatCombinationsCount(count: number): string {
  if (!Number.isFinite(count) || count >= MAX_COMBINATIONS) {
    return ">10^12";
  }
  if (count < 10000) {
    return String(Math.max(0, Math.round(count)));
  }
  if (count < 99_995_000) {
    const wan = count / 1e4;
    const formatted =
      wan >= 1000 ? Math.round(wan).toString() : Number(wan.toFixed(1)).toString();
    return `${formatted} 万`;
  }
  const yi = count / 1e8;
  const formatted =
    yi >= 1000 ? Math.round(yi).toString() : Number(yi.toFixed(1)).toString();
  return `${formatted} 亿`;
}

function pickWeightedWithoutReplacement(
  variants: ChoiceVariant[],
  k: number
): ChoiceVariant[] {
  if (k <= 0 || variants.length === 0) return [];
  const pool = [...variants];
  const chosen: ChoiceVariant[] = [];

  for (let step = 0; step < k && pool.length > 0; step++) {
    let totalWeight = 0;
    for (const item of pool) {
      if (item.weight > 0) totalWeight += item.weight;
    }

    let pickedIdx = 0;
    if (totalWeight > 0) {
      let r = Math.random() * totalWeight;
      pickedIdx = pool.length - 1;
      for (let i = 0; i < pool.length; i++) {
        const w = pool[i]!.weight > 0 ? pool[i]!.weight : 0;
        if (w <= 0) continue;
        r -= w;
        if (r < 0) {
          pickedIdx = i;
          break;
        }
      }
    } else {
      pickedIdx = Math.floor(Math.random() * pool.length);
    }

    const [item] = pool.splice(pickedIdx, 1);
    if (item) chosen.push(item);
  }

  return chosen;
}

function expandNodes(
  nodes: AstNode[],
  inChoice: boolean,
  out: DynamicPromptSegment[]
): void {
  for (const node of nodes) {
    if (node.kind === "text") {
      if (node.value.length > 0) {
        out.push({ text: node.value, picked: inChoice });
      }
      continue;
    }

    const n = node.variants.length;
    const effMax = Math.min(node.maxSelect, n);
    const effMin = Math.min(node.minSelect, effMax);
    const k =
      effMin === effMax
        ? effMin
        : effMin + Math.floor(Math.random() * (effMax - effMin + 1));
    const chosen = pickWeightedWithoutReplacement(node.variants, k);

    chosen.forEach((variant, idx) => {
      if (idx > 0 && node.separator.length > 0) {
        out.push({ text: node.separator, picked: true });
      }
      expandNodes(variant.nodes, true, out);
    });
  }
}

function mergeSegments(raw: DynamicPromptSegment[]): DynamicPromptSegment[] {
  const merged: DynamicPromptSegment[] = [];
  for (const seg of raw) {
    if (!seg.text) continue;
    const prev = merged[merged.length - 1];
    if (prev && prev.picked === seg.picked) {
      prev.text += seg.text;
    } else {
      merged.push({ ...seg });
    }
  }
  return merged;
}

export function sampleDynamicPrompt(text: string): DynamicPromptSample {
  if (!text) {
    return { text: "", segments: [] };
  }
  try {
    const parser = new DynamicPromptParser();
    const ast = parser.parse(text);
    const rawSegments: DynamicPromptSegment[] = [];
    expandNodes(ast, false, rawSegments);
    const segments = mergeSegments(rawSegments);
    return {
      text: segments.map((s) => s.text).join(""),
      segments,
    };
  } catch {
    return {
      text,
      segments: [{ text, picked: false }],
    };
  }
}
