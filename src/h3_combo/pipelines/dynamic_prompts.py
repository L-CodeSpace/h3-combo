from __future__ import annotations

import itertools
import random
import re
import secrets
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, assert_never

DynamicPromptMode = Literal["random", "combinatorial"]

MAX_COMBINATIONS = 10**12
_UNBOUNDED_MAX = 10**9
_MAX_DEDUP_RETRIES = 16
_ESCAPABLE_CHARS = frozenset({"{", "}", "|", "\\"})
_BRACE_STOP = frozenset({"|", "}"})
_EMPTY_STOP: frozenset[str] = frozenset()

_EXACT_QUANT_RE = re.compile(r"^\s*(\d+)\s*$")
_RANGE_QUANT_RE = re.compile(r"^\s*(\d*)\s*-\s*(\d*)\s*$")
_WEIGHT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?|\.\d+)\s*::")


@dataclass(frozen=True, slots=True)
class DynamicPromptInfo:
    """动态提示词语法检测与组合空间统计摘要。"""

    is_dynamic: bool
    group_count: int
    combinations: int
    errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _LiteralNode:
    text: str


@dataclass(frozen=True, slots=True)
class _OptionNode:
    weight: float
    nodes: tuple[_AstNode, ...]


@dataclass(frozen=True, slots=True)
class _ChoiceNode:
    options: tuple[_OptionNode, ...]
    min_select: int
    max_select: int
    separator: str


type _AstNode = _LiteralNode | _ChoiceNode


def _cap_add(a: int, b: int) -> int:
    total = a + b
    return MAX_COMBINATIONS if total >= MAX_COMBINATIONS else total


def _cap_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    if a >= MAX_COMBINATIONS or b >= MAX_COMBINATIONS:
        return MAX_COMBINATIONS
    prod = a * b
    return MAX_COMBINATIONS if prod >= MAX_COMBINATIONS else prod


def _unescape(raw: str) -> str:
    if "\\" not in raw:
        return raw
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n and raw[i + 1] in _ESCAPABLE_CHARS:
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _merge_literals(nodes: list[_AstNode]) -> list[_AstNode]:
    merged: list[_AstNode] = []
    for node in nodes:
        if isinstance(node, _LiteralNode):
            if not node.text:
                continue
            if merged and isinstance(merged[-1], _LiteralNode):
                merged[-1] = _LiteralNode(merged[-1].text + node.text)
            else:
                merged.append(node)
        else:
            merged.append(node)
    return merged


def _extract_option(branch_nodes: list[_AstNode]) -> _OptionNode:
    if branch_nodes and isinstance(branch_nodes[0], _LiteralNode):
        match = _WEIGHT_RE.match(branch_nodes[0].text)
        if match is not None:
            weight = float(match.group(1))
            rest = branch_nodes[0].text[match.end() :]
            trimmed: list[_AstNode] = []
            if rest:
                trimmed.append(_LiteralNode(rest))
            trimmed.extend(branch_nodes[1:])
            return _OptionNode(weight=weight, nodes=tuple(trimmed))
    return _OptionNode(weight=1.0, nodes=tuple(branch_nodes))


class _Parser:
    """零第三方依赖的 Dynamic Prompts 递归下降解析器。"""

    def __init__(self, text: str) -> None:
        self._text = text
        self._len = len(text)
        self._pos = 0
        self.errors: list[str] = []

    def parse(self) -> tuple[_AstNode, ...]:
        return tuple(self._parse_sequence(_EMPTY_STOP))

    def _parse_sequence(self, stop_chars: frozenset[str]) -> list[_AstNode]:
        nodes: list[_AstNode] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                nodes.append(_LiteralNode("".join(buf)))
                buf.clear()

        while self._pos < self._len:
            ch = self._text[self._pos]
            if ch in stop_chars:
                break
            if ch == "\\" and self._pos + 1 < self._len:
                nxt = self._text[self._pos + 1]
                if nxt in _ESCAPABLE_CHARS:
                    buf.append(nxt)
                    self._pos += 2
                    continue
                buf.append(ch)
                self._pos += 1
                continue
            if ch == "{":
                flush()
                nodes.extend(self._parse_brace_block())
                continue
            if ch == "}":
                self.errors.append(f"第 {self._pos + 1} 个字符处存在未匹配的 '}}'")
                buf.append(ch)
                self._pos += 1
                continue
            buf.append(ch)
            self._pos += 1

        flush()
        return _merge_literals(nodes)

    def _try_parse_quantifier(self, open_pos: int) -> tuple[int, int, str] | None:
        start = self._pos
        i = start
        while i < self._len:
            ch = self._text[i]
            if ch == "\\" and i + 1 < self._len and self._text[i + 1] in _ESCAPABLE_CHARS:
                i += 2
                continue
            if ch in ("{", "|", "}"):
                break
            i += 1

        segment = self._text[start:i]
        first_dd = segment.find("$$")
        if first_dd == -1:
            return None

        q_raw = segment[:first_dd]
        lo: int
        hi: int
        exact_match = _EXACT_QUANT_RE.match(q_raw)
        if exact_match is not None:
            lo = hi = int(exact_match.group(1))
        else:
            range_match = _RANGE_QUANT_RE.match(q_raw)
            if range_match is None or (not range_match.group(1) and not range_match.group(2)):
                return None
            lo = int(range_match.group(1)) if range_match.group(1) else 0
            hi = int(range_match.group(2)) if range_match.group(2) else _UNBOUNDED_MAX
            if lo > hi:
                self.errors.append(f"第 {open_pos + 1} 个字符处的多选范围无效：{q_raw.strip()}")
                lo, hi = hi, lo

        second_dd = segment.find("$$", first_dd + 2)
        if second_dd != -1:
            separator = _unescape(segment[first_dd + 2 : second_dd])
            self._pos = start + second_dd + 2
        else:
            separator = ", "
            self._pos = start + first_dd + 2
        return lo, hi, separator

    def _parse_brace_block(self) -> list[_AstNode]:
        open_pos = self._pos
        self._pos += 1  # consume '{'
        quantifier = self._try_parse_quantifier(open_pos)
        after_quant_pos = self._pos

        branches: list[list[_AstNode]] = []
        saw_pipe = False
        closed = False

        while True:
            branch_nodes = self._parse_sequence(_BRACE_STOP)
            branches.append(branch_nodes)
            if self._pos >= self._len:
                break
            delim = self._text[self._pos]
            self._pos += 1
            if delim == "|":
                saw_pipe = True
                continue
            if delim == "}":
                closed = True
                break

        if not closed:
            self.errors.append(f"第 {open_pos + 1} 个字符处的 '{{' 未闭合")
            fallback: list[_AstNode] = [_LiteralNode(self._text[open_pos:after_quant_pos])]
            for idx, branch in enumerate(branches):
                if idx > 0:
                    fallback.append(_LiteralNode("|"))
                fallback.extend(branch)
            return _merge_literals(fallback)

        if not saw_pipe and quantifier is None:
            return _merge_literals([_LiteralNode("{"), *branches[0], _LiteralNode("}")])

        options = tuple(_extract_option(branch) for branch in branches)
        min_select, max_select, separator = quantifier if quantifier is not None else (1, 1, ", ")
        return [
            _ChoiceNode(
                options=options,
                min_select=min_select,
                max_select=max_select,
                separator=separator,
            )
        ]


def _inspect_sequence(nodes: tuple[_AstNode, ...]) -> tuple[int, int]:
    groups = 0
    combos = 1
    for node in nodes:
        if isinstance(node, _LiteralNode):
            continue
        sub_groups, sub_combos = _inspect_choice(node)
        groups += sub_groups
        combos = _cap_mul(combos, sub_combos)
    return groups, combos


def _inspect_choice(choice: _ChoiceNode) -> tuple[int, int]:
    groups = 1
    option_combos: list[int] = []
    for opt in choice.options:
        sub_groups, sub_combos = _inspect_sequence(opt.nodes)
        groups += sub_groups
        option_combos.append(sub_combos)

    n = len(option_combos)
    eff_hi = min(choice.max_select, n)
    eff_lo = min(choice.min_select, eff_hi)

    if eff_lo == 1 and eff_hi == 1:
        total = 0
        for c in option_combos:
            total = _cap_add(total, c)
        return groups, total

    dp = [0] * (eff_hi + 1)
    dp[0] = 1
    for idx, c in enumerate(option_combos):
        upper = min(eff_hi, idx + 1)
        for j in range(upper, 0, -1):
            dp[j] = _cap_add(dp[j], _cap_mul(dp[j - 1], c))

    total = 0
    for k in range(eff_lo, eff_hi + 1):
        total = _cap_add(total, dp[k])
    return groups, total


def _render_random_sequence(nodes: tuple[_AstNode, ...], rng: random.Random) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, _LiteralNode):
            parts.append(node.text)
        else:
            parts.append(_render_random_choice(node, rng))
    return "".join(parts)


def _render_random_choice(choice: _ChoiceNode, rng: random.Random) -> str:
    n = len(choice.options)
    if n == 0:
        return ""
    eff_hi = min(choice.max_select, n)
    eff_lo = min(choice.min_select, eff_hi)
    k = eff_lo if eff_lo == eff_hi else rng.randint(eff_lo, eff_hi)
    if k <= 0:
        return ""

    if k == 1:
        weights = [opt.weight for opt in choice.options]
        if sum(weights) > 0.0:
            picked = rng.choices(choice.options, weights=weights, k=1)[0]
        else:
            picked = rng.choice(choice.options)
        return _render_random_sequence(picked.nodes, rng)

    rem_indices = list(range(n))
    rem_weights = [opt.weight for opt in choice.options]
    chosen_texts: list[str] = []
    for _ in range(k):
        if sum(rem_weights) > 0.0:
            pos = rng.choices(range(len(rem_indices)), weights=rem_weights, k=1)[0]
        else:
            pos = rng.randrange(len(rem_indices))
        opt_idx = rem_indices.pop(pos)
        rem_weights.pop(pos)
        chosen_texts.append(_render_random_sequence(choice.options[opt_idx].nodes, rng))
    return choice.separator.join(chosen_texts)


def _iter_sequence(nodes: tuple[_AstNode, ...]) -> Iterator[str]:
    if not nodes:
        yield ""
        return
    first = nodes[0]
    rest = nodes[1:]
    if not rest:
        yield from _iter_node(first)
        return
    for head in _iter_node(first):
        for tail in _iter_sequence(rest):
            yield head + tail


def _iter_joined(options: tuple[_OptionNode, ...], separator: str) -> Iterator[str]:
    if not options:
        yield ""
        return
    first = options[0]
    rest = options[1:]
    if not rest:
        yield from _iter_sequence(first.nodes)
        return
    for head in _iter_sequence(first.nodes):
        for tail in _iter_joined(rest, separator):
            yield f"{head}{separator}{tail}"


def _iter_node(node: _AstNode) -> Iterator[str]:
    if isinstance(node, _LiteralNode):
        yield node.text
        return
    n = len(node.options)
    eff_hi = min(node.max_select, n)
    eff_lo = min(node.min_select, eff_hi)
    if eff_lo == 1 and eff_hi == 1:
        for opt in node.options:
            yield from _iter_sequence(opt.nodes)
        return
    for k in range(eff_lo, eff_hi + 1):
        if k == 0:
            yield ""
            continue
        for combo in itertools.combinations(node.options, k):
            yield from _iter_joined(combo, node.separator)


def inspect_dynamic_prompt(text: str) -> DynamicPromptInfo:
    """解析动态提示词模板，返回组数、理论组合总数（上限 10^12）及语法错误列表。"""
    if "{" not in text and "}" not in text:
        return DynamicPromptInfo(is_dynamic=False, group_count=0, combinations=1, errors=())
    parser = _Parser(text)
    ast = parser.parse()
    groups, combos = _inspect_sequence(ast)
    return DynamicPromptInfo(
        is_dynamic=groups > 0,
        group_count=groups,
        combinations=combos,
        errors=tuple(parser.errors),
    )


def has_dynamic_syntax(text: str) -> bool:
    """快速判断提示词是否包含有效的动态提示词选择块（如 `{A|B}` 或 `{2$$A|B}`）。"""
    if "{" not in text:
        return False
    return inspect_dynamic_prompt(text).is_dynamic


def _derive_slot_rng(base_seed: int, slot_idx: int, attempt: int) -> random.Random:
    mixed = (
        (base_seed & 0xFFFFFFFFFFFFFFFF)
        ^ ((slot_idx + 1) * 0x9E3779B97F4A7C15)
        ^ (attempt * 0xBF58476D1CE4E5B9)
    ) & 0xFFFFFFFFFFFFFFFF
    return random.Random(mixed)


def expand_dynamic_prompts(
    template: str,
    count: int,
    *,
    seeds: Sequence[int] | None = None,
    mode: DynamicPromptMode = "random",
) -> list[str]:
    """将动态提示词模板按批量数量展开为 `count` 条提示词。

    - `random` 模式：按 `(seed, idx)` 派生确定性随机数生成器，并在批内自动去重（最多重试 16 次）；
    - `combinatorial` 模式：惰性笛卡尔积按需产出前 `count` 条（O(count) 内存），超出总数后循环复用。
    """
    if count < 0:
        raise ValueError("count 不能为负数")
    if count == 0:
        return []

    parser = _Parser(template)
    ast = parser.parse()
    groups, combos = _inspect_sequence(ast)

    match mode:
        case "combinatorial":
            results: list[str] = []
            gen = _iter_sequence(ast)
            for _ in range(count):
                try:
                    results.append(next(gen))
                except StopIteration:
                    if not results:
                        results.append("")
                    else:
                        cycle_base = list(results)
                        idx = 0
                        while len(results) < count:
                            results.append(cycle_base[idx % len(cycle_base)])
                            idx += 1
                        break
            return results

        case "random":
            fallback_base = secrets.randbits(64) if not seeds else int(seeds[-1])
            seen: set[str] = set()
            max_attempts = (_MAX_DEDUP_RETRIES + 1) if (groups > 0 and combos > 1) else 1
            out: list[str] = []
            for idx in range(count):
                if seeds is not None and idx < len(seeds):
                    slot_seed = int(seeds[idx])
                else:
                    slot_seed = fallback_base ^ ((idx + 1) * 2654435761)
                candidate = ""
                for attempt in range(max_attempts):
                    rng = _derive_slot_rng(slot_seed, idx, attempt)
                    candidate = _render_random_sequence(ast, rng)
                    if candidate not in seen:
                        break
                seen.add(candidate)
                out.append(candidate)
            return out

        case _:
            assert_never(mode)


__all__ = [
    "MAX_COMBINATIONS",
    "DynamicPromptInfo",
    "DynamicPromptMode",
    "expand_dynamic_prompts",
    "has_dynamic_syntax",
    "inspect_dynamic_prompt",
]
