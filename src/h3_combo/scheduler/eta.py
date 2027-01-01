"""轻量权重载入与推理耗时估算器 + 120s 时间预算同模型亲和调度模拟。"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe, is_diffusers_image_model

logger = logging.getLogger(__name__)

Recipe = ImageRecipe | VideoRecipe
TransitionKind = Literal[
    "reuse",
    "park_resume",
    "lora_switch",
    "backbone_switch",
    "cold_ideogram",
    "cold_h3",
    "cold_diffusers",
]

# 默认防饿死时间预算（秒）：队首异模型任务最多允许被同主干或热缓存任务累计插队 120 秒。
DEFAULT_AFFINITY_JUMP_BUDGET_S: float = 120.0
# 二阶 Page Cache 热度亲和阈值：候选模型需 >=50% 权重在内存页缓存中，且比队首至少热 +25%。
PAGE_CACHE_HOT_MIN_RATIO: float = 0.50
PAGE_CACHE_HOT_MARGIN: float = 0.25

# 基于 NVIDIA L4 实测的 5 档权重载入初始经验值（秒），随实跑 EMA 自动微调。
_DEFAULT_LOAD_S: dict[TransitionKind, float] = {
    "reuse": 0.0,
    "park_resume": 5.0,
    "lora_switch": 7.0,
    "cold_ideogram": 34.0,
    "cold_h3": 68.0,
    "backbone_switch": 70.0,
    "cold_diffusers": 18.0,
}

# 初始推理耗时基线（秒，不含权重载入）
_DEFAULT_INFER_S: dict[str, float] = {
    "h3_image_1mp": 4.8,
    "h3_image_4mp": 18.0,
    "ideogram_1mp_12": 10.5,
    "diffusers_z_image_1mp": 14.5,
    "diffusers_krea2_1mp": 16.0,
    "diffusers_qwen21_1mp": 14.0,
    "diffusers_flux3_klein_1mp": 12.0,
    "video_dwd_480_3s": 25.0,
    "video_vae_480_5s": 58.0,
    "video_ref2va_480_3s": 68.0,
}

_MATTING_S: dict[str, float] = {
    "ben2": 9.5,
    "birefnet": 21.0,
}


@dataclass(frozen=True)
class AffinityState:
    """驻留会话的模型亲和指纹，用于判断切换代价与同模型优先调度。"""

    process_group: Literal["ideogram", "h3", "diffusers"]
    backbone: str
    lora: str
    parked: bool = False


def recipe_affinity(recipe: Recipe, *, parked: bool = False) -> AffinityState:
    """将图像/视频配方归一化为模型亲和状态。"""
    if isinstance(recipe, ImageRecipe):
        if recipe.model == "ideogram-4.6":
            return AffinityState(
                process_group="ideogram",
                backbone="ideogram-4.6",
                lora="",
                parked=parked,
            )
        if is_diffusers_image_model(recipe.model):
            return AffinityState(
                process_group="diffusers",
                backbone=recipe.model,
                lora="",
                parked=parked,
            )
        return AffinityState(
            process_group="h3",
            backbone=recipe.model,
            lora="",
            parked=parked,
        )
    return AffinityState(
        process_group="h3",
        backbone=recipe.model,
        lora=f"{recipe.sampler}:{recipe.decoder}",
        parked=parked,
    )


def _affinity_matches_parked(target: AffinityState, parked: AffinityState) -> bool:
    """判断目标模型是否命中已热停泊在主机 RAM 中的同槽位进程（~6s 恢复）。"""
    if target.process_group != parked.process_group or target.backbone != parked.backbone:
        return False
    target_dwd = target.lora.endswith(":dwd")
    parked_dwd = parked.lora.endswith(":dwd")
    return target_dwd == parked_dwd


def classify_transition(
    prev: AffinityState | None,
    nxt: AffinityState,
    *,
    parked_affinities: Sequence[AffinityState] = (),
) -> TransitionKind:
    """根据前后两个模型亲和状态（以及多进程热停泊池）判定权重载入/切换档位。"""
    if (
        prev is not None
        and prev.process_group == nxt.process_group
        and prev.backbone == nxt.backbone
    ):
        if prev.parked:
            return "park_resume"
        if prev.lora != nxt.lora:
            # DWD 适配器直接折叠进 DiT 权重，切换 DWD 步数或 DWD↔VAE 需重读整份 DiT（~70s）；
            # 非 DWD 的 :branch LoRA（如 π-H3 4步 VAE ↔ AnyFlow）才走 ~7s 轻切路径。
            if prev.lora.endswith(":dwd") or nxt.lora.endswith(":dwd"):
                if any(_affinity_matches_parked(nxt, p) for p in parked_affinities):
                    return "park_resume"
                return "backbone_switch"
            return "lora_switch"
        return "reuse"
    if any(_affinity_matches_parked(nxt, p) for p in parked_affinities):
        return "park_resume"
    if nxt.process_group == "diffusers":
        return "cold_diffusers"
    if prev is None or prev.process_group != nxt.process_group:
        return "cold_ideogram" if nxt.backbone == "ideogram-4.6" else "cold_h3"
    return "backbone_switch"


def recipe_bundle_ids(recipe: Recipe, payload: dict[str, Any]) -> tuple[str, ...]:
    """返回该配方运行时依赖的本地权重包 ID（用于标注缺失权重体积）。"""
    bundles: list[str] = []
    if isinstance(recipe, ImageRecipe):
        if is_diffusers_image_model(recipe.model):
            pass
        elif recipe.model == "ideogram-4.6":
            bundles.append("ideogram_46")
        elif recipe.model == "tela-image-w4a8":
            bundles.append("h3_image_int4")
        else:
            bundles.append("h3_image")
        if payload.get("remove_background"):
            m = str(payload.get("matting_model") or "ben2")
            bundles.append("matting_birefnet" if m == "birefnet" else "matting_ben2")
    else:
        if recipe.model in ("tela-viggle-swap-w4a8", "tela-viggle-edit-w4a8"):
            bundles.append("viggle_remake_int4")
        elif recipe.model == "tela-ref2va-singularity-v3":
            bundles.append("ref2va_singularity_v3")
        elif recipe.model == "tela-ref2va-w4a8":
            bundles.append("ref2va_int4")
        elif recipe.model == "tela-ref2va-int8":
            bundles.append("ref2va")
        elif recipe.model == "tela-w4a8":
            bundles.append("pih3_int4")
        elif recipe.decoder == "dwd":
            bundles.append("pih3_dwd")
        else:
            bundles.append("pih3_vae")
    return tuple(bundles)


@dataclass(frozen=True)
class QueuedJobSpec:
    """用于纯函数队列模拟与亲和选单的只读任务视图。"""

    job_id: str
    recipe: Recipe | None
    payload: dict[str, Any]
    skipped_budget_s: float = 0.0


@dataclass(frozen=True)
class JobEstimate:
    """单个排队或运行中任务的预估耗时快照。"""

    queue_position: int | None
    queue_wait_seconds: float
    estimated_load_seconds: float
    estimated_infer_seconds: float
    eta_seconds: float
    missing_weights_gib: float | None = None
    transition: TransitionKind | None = None


class QueueTimingEstimator:
    """轻量权重载入 + 推理耗时估算器（实测基准 + 指数滑动平均 EMA 自校准 + 可选落盘持久化）。"""

    def __init__(
        self,
        *,
        alpha: float = 0.3,
        storage_path: Path | None = None,
    ) -> None:
        self._alpha = alpha
        self._storage_path = storage_path
        self._load_ema: dict[TransitionKind, float] = dict(_DEFAULT_LOAD_S)
        self._infer_ema: dict[str, float] = dict(_DEFAULT_INFER_S)
        if self._storage_path is not None:
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        path = self._storage_path
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("忽略损坏或不可读的 EMA 校准文件（%s）：%s", path, exc)
            return
        if not isinstance(raw, dict):
            return

        load_raw = raw.get("load_ema")
        if isinstance(load_raw, dict):
            for load_key in _DEFAULT_LOAD_S:
                val = load_raw.get(load_key)
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                    and 0.0 <= float(val) <= 600.0
                ):
                    self._load_ema[load_key] = round(float(val), 2)

        infer_raw = raw.get("infer_ema")
        if isinstance(infer_raw, dict):
            for infer_key in _DEFAULT_INFER_S:
                val = infer_raw.get(infer_key)
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                    and 0.5 <= float(val) <= 3600.0
                ):
                    self._infer_ema[infer_key] = round(float(val), 2)

    def _save_to_disk(self) -> None:
        path = self._storage_path
        if path is None:
            return
        payload = {
            "version": 1,
            "load_ema": dict(self._load_ema),
            "infer_ema": dict(self._infer_ema),
        }
        tmp_path: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, path)
            tmp_path = None
        except OSError as exc:
            logger.debug("持久化 EMA 耗时校准文件失败（%s）：%s", path, exc)
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

    def estimate_load_s(self, transition: TransitionKind) -> float:
        return round(max(0.0, self._load_ema.get(transition, 30.0)), 1)

    def _infer_bucket(self, recipe: Recipe) -> str:
        if isinstance(recipe, ImageRecipe):
            if recipe.model == "ideogram-4.6":
                return "ideogram_1mp_12"
            if recipe.model == "z-image-turbo":
                return "diffusers_z_image_1mp"
            if recipe.model == "krea-2-turbo":
                return "diffusers_krea2_1mp"
            if recipe.model == "qwen-image-2.1-turbo":
                return "diffusers_qwen21_1mp"
            if recipe.model == "flux-3-klein":
                return "diffusers_flux3_klein_1mp"
            return "h3_image_4mp" if recipe.canvas == "min-4mp" else "h3_image_1mp"
        if recipe.model in (
            "tela-ref2va-int8",
            "tela-ref2va-w4a8",
            "tela-ref2va-singularity-v3",
            "tela-viggle-swap-w4a8",
            "tela-viggle-edit-w4a8",
        ):
            return "video_ref2va_480_3s"
        if recipe.decoder == "dwd":
            return "video_dwd_480_3s"
        return "video_vae_480_5s"

    def estimate_infer_s(
        self,
        recipe: Recipe | None,
        payload: dict[str, Any],
        *,
        cold_encoder: bool = False,
    ) -> float:
        """按模型、分辨率、步数、视频时长与抠图开关估算单条推理耗时（秒）。"""
        if recipe is None:
            return 120.0

        width = int(payload.get("width") or (1024 if isinstance(recipe, ImageRecipe) else 1280))
        height = int(payload.get("height") or (1024 if isinstance(recipe, ImageRecipe) else 768))
        if width <= 0 or height <= 0:
            width, height = 1024, 1024
        pixels = max(width * height, 256 * 256)

        if isinstance(recipe, ImageRecipe):
            bucket = self._infer_bucket(recipe)
            base = self._infer_ema[bucket]
            if recipe.model == "ideogram-4.6":
                steps = int(payload.get("steps") or recipe.steps)
                scale = (pixels / (1024 * 1024)) ** 0.7 * (steps / 12.0)
                est = max(4.0, base * max(0.45, scale))
                if cold_encoder:
                    est += 18.0
            elif is_diffusers_image_model(recipe.model):
                steps = int(payload.get("steps") or recipe.steps)
                ref_steps = {
                    "z-image-turbo": 9.0,
                    "krea-2-turbo": 8.0,
                    "qwen-image-2.1-turbo": 8.0,
                    "flux-3-klein": 16.0,
                }.get(recipe.model, 8.0)
                scale = (pixels / (1024 * 1024)) ** 0.75 * (steps / ref_steps)
                est = max(3.0, base * max(0.45, scale))
            else:
                if recipe.canvas == "min-4mp":
                    eff_pixels = max(pixels, 4_000_000)
                    scale = (eff_pixels / 4_000_000) ** 0.75
                else:
                    scale = (pixels / (1024 * 1024)) ** 0.75
                est = max(3.0, base * max(0.55, scale))
                if cold_encoder:
                    est += 11.0
            if payload.get("remove_background"):
                m = str(payload.get("matting_model") or "ben2")
                est += _MATTING_S.get(m, 9.5)
            return round(est, 1)

        # VideoRecipe
        bucket = self._infer_bucket(recipe)
        base = self._infer_ema[bucket]
        dur = float(payload.get("duration_sec") or 5.0)
        steps = int(payload.get("steps") or recipe.steps)
        base_pixels = 832 * 480
        pix_scale = (pixels / base_pixels) ** 0.85
        if bucket == "video_dwd_480_3s":
            dur_scale = dur / 3.0
            step_scale = steps / 2.0
        elif bucket == "video_ref2va_480_3s":
            dur_scale = dur / 3.0
            step_scale = steps / 4.0
        else:
            dur_scale = dur / 5.0
            step_scale = steps / 4.0
        est = max(12.0, base * max(0.5, pix_scale) * max(0.5, dur_scale) * max(0.5, step_scale))
        if cold_encoder:
            est += 12.0
        return round(est, 1)

    def record_observation(
        self,
        *,
        transition: TransitionKind,
        recipe: Recipe,
        payload: dict[str, Any],
        load_s: float,
        elapsed_s: float,
    ) -> None:
        """基于真实 CUDA 完成指标对载入与推理基准做轻量 EMA 平滑校准。"""
        a = self._alpha
        updated = False
        if transition != "reuse" and 0.2 <= load_s <= 150.0:
            old_load = self._load_ema.get(transition, load_s)
            self._load_ema[transition] = round((1.0 - a) * old_load + a * load_s, 2)
            updated = True

        if 1.0 <= elapsed_s <= 900.0:
            # 反推基准尺寸/步数下的归一化耗时再更新 EMA，避免不同分辨率互相污染
            cold_enc = transition in ("cold_ideogram", "cold_h3")
            est_now = self.estimate_infer_s(recipe, payload, cold_encoder=cold_enc)
            bucket = self._infer_bucket(recipe)
            old_base = self._infer_ema[bucket]
            if est_now > 0.5:
                ratio = min(max(elapsed_s / est_now, 0.4), 2.5)
                target_base = old_base * ratio
                self._infer_ema[bucket] = round((1.0 - a) * old_base + a * target_base, 2)
                updated = True

        if updated:
            self._save_to_disk()


def pick_next_index(
    pending: Sequence[QueuedJobSpec],
    current_state: AffinityState | None,
    estimator: QueueTimingEstimator,
    *,
    jump_budget_s: float = DEFAULT_AFFINITY_JUMP_BUDGET_S,
    hotness_fn: Callable[[Recipe], float] | None = None,
    parked_affinities: Sequence[AffinityState] = (),
) -> int:
    """确定性 120s 时间预算三层亲和选单（显存 → 热停泊池 → Page Cache）：返回出队下标。"""
    if len(pending) <= 1:
        return 0
    head = pending[0]
    if head.recipe is None:
        return 0
    if head.skipped_budget_s >= jump_budget_s:
        return 0

    head_aff = recipe_affinity(head.recipe)
    if current_state is not None:
        if head_aff.process_group == current_state.process_group and (
            head_aff.backbone == current_state.backbone
        ):
            return 0

        for idx in range(1, len(pending)):
            cand = pending[idx]
            if cand.recipe is None:
                continue
            cand_aff = recipe_affinity(cand.recipe)
            if (
                cand_aff.process_group == current_state.process_group
                and cand_aff.backbone == current_state.backbone
            ):
                trans = classify_transition(
                    current_state, cand_aff, parked_affinities=parked_affinities
                )
                cand_cost = estimator.estimate_load_s(trans) + estimator.estimate_infer_s(
                    cand.recipe, cand.payload, cold_encoder=False
                )
                if head.skipped_budget_s + cand_cost <= jump_budget_s:
                    return idx

    # Tier-1.5 亲和：队首未命中热停泊池时，优先调度已热停泊在主机 RAM 中的模型（~6s 秒切）
    if parked_affinities:
        if any(_affinity_matches_parked(head_aff, p) for p in parked_affinities):
            return 0
        for idx in range(1, len(pending)):
            cand = pending[idx]
            if cand.recipe is None:
                continue
            cand_aff = recipe_affinity(cand.recipe)
            if any(_affinity_matches_parked(cand_aff, p) for p in parked_affinities):
                cand_cost = estimator.estimate_load_s("park_resume") + estimator.estimate_infer_s(
                    cand.recipe, cand.payload, cold_encoder=False
                )
                if head.skipped_budget_s + cand_cost <= jump_budget_s:
                    return idx

    # 二阶亲和：无同主干驻留或热停泊任务时，优先切向 Linux Page Cache 中仍热的模型
    if hotness_fn is not None:
        head_hot = max(0.0, min(1.0, float(hotness_fn(head.recipe))))
        best_idx = 0
        best_hot = head_hot
        for idx in range(1, len(pending)):
            cand = pending[idx]
            if cand.recipe is None:
                continue
            cand_hot = max(0.0, min(1.0, float(hotness_fn(cand.recipe))))
            if cand_hot < PAGE_CACHE_HOT_MIN_RATIO or cand_hot < head_hot + PAGE_CACHE_HOT_MARGIN:
                continue
            cand_aff = recipe_affinity(cand.recipe)
            trans = classify_transition(
                current_state, cand_aff, parked_affinities=parked_affinities
            )
            cold_enc = trans in ("cold_ideogram", "cold_h3")
            cand_cost = estimator.estimate_load_s(trans) + estimator.estimate_infer_s(
                cand.recipe, cand.payload, cold_encoder=cold_enc
            )
            if head.skipped_budget_s + cand_cost <= jump_budget_s and cand_hot > best_hot:
                best_hot = cand_hot
                best_idx = idx
        if best_idx > 0:
            return best_idx

    return 0


def simulate_queue(
    *,
    running_job_id: str | None,
    running_recipe: Recipe | None,
    running_payload: dict[str, Any] | None,
    running_elapsed_s: float,
    running_step: int,
    running_total_steps: int,
    running_step_duration_s: float | None,
    running_load_s: float,
    resident_state: AffinityState | None,
    pending: Sequence[QueuedJobSpec],
    estimator: QueueTimingEstimator,
    jump_budget_s: float = DEFAULT_AFFINITY_JUMP_BUDGET_S,
    missing_gib_fn: Callable[[Recipe, dict[str, Any]], float] | None = None,
    hotness_fn: Callable[[Recipe], float] | None = None,
    parked_affinities: Sequence[AffinityState] = (),
) -> tuple[dict[str, JobEstimate], float]:
    """按确定性亲和调度顺序模拟全队列，返回每个任务的预估快照与队列总剩余秒数。"""
    estimates: dict[str, JobEstimate] = {}
    cursor_s = 0.0
    sim_state = resident_state
    sim_parked: list[AffinityState] = list(parked_affinities)

    # 1. 估算当前正在运行任务的剩余秒数
    if running_job_id is not None:
        r_infer = estimator.estimate_infer_s(
            running_recipe,
            running_payload or {},
            cold_encoder=running_load_s >= 25.0,
        )
        if (
            running_step > 0
            and running_total_steps > 0
            and running_step_duration_s is not None
            and running_step_duration_s > 0.0
        ):
            steps_left = max(0, running_total_steps - running_step)
            tail_s = 2.0 if isinstance(running_recipe, ImageRecipe) else 4.0
            if (
                isinstance(running_recipe, ImageRecipe)
                and running_payload
                and running_payload.get("remove_background")
            ):
                m = str(running_payload.get("matting_model") or "ben2")
                tail_s += _MATTING_S.get(m, 9.5)
            rem_s = max(1.0, steps_left * running_step_duration_s + tail_s)
        else:
            est_total = running_load_s + r_infer
            rem_s = max(2.0, est_total - max(0.0, running_elapsed_s))
        rem_s = round(rem_s, 1)
        miss_r = (
            missing_gib_fn(running_recipe, running_payload or {})
            if (missing_gib_fn and running_recipe is not None)
            else 0.0
        )
        estimates[running_job_id] = JobEstimate(
            queue_position=None,
            queue_wait_seconds=0.0,
            estimated_load_seconds=round(running_load_s, 1),
            estimated_infer_seconds=round(r_infer, 1),
            eta_seconds=rem_s,
            missing_weights_gib=round(miss_r, 2) if miss_r > 0.01 else None,
        )
        cursor_s = rem_s
        if running_recipe is not None:
            sim_state = recipe_affinity(running_recipe, parked=False)

    # 2. 按同一亲和规则依次模拟剩余排队任务的真实执行顺序与耗时
    sim_pending = list(pending)
    position = 0
    while sim_pending:
        pick_idx = pick_next_index(
            sim_pending,
            sim_state,
            estimator,
            jump_budget_s=jump_budget_s,
            hotness_fn=hotness_fn,
            parked_affinities=sim_parked,
        )
        chosen = sim_pending.pop(pick_idx)
        position += 1

        trans_out: TransitionKind | None = None
        if chosen.recipe is not None:
            next_aff = recipe_affinity(chosen.recipe, parked=False)
            trans = classify_transition(sim_state, next_aff, parked_affinities=sim_parked)
            trans_out = trans
            load_s = estimator.estimate_load_s(trans)
            cold_enc = trans in ("cold_ideogram", "cold_h3")
            infer_s = estimator.estimate_infer_s(
                chosen.recipe, chosen.payload, cold_encoder=cold_enc
            )
            miss_gib = (
                missing_gib_fn(chosen.recipe, chosen.payload) if missing_gib_fn is not None else 0.0
            )
            if sim_state is not None and not _affinity_matches_parked(next_aff, sim_state):
                sim_parked = [
                    p
                    for p in sim_parked
                    if not _affinity_matches_parked(next_aff, p)
                    and not _affinity_matches_parked(sim_state, p)
                ]
                sim_parked.insert(
                    0,
                    AffinityState(
                        process_group=sim_state.process_group,
                        backbone=sim_state.backbone,
                        lora=sim_state.lora,
                        parked=True,
                    ),
                )
                sim_parked = sim_parked[:2]
            else:
                sim_parked = [p for p in sim_parked if not _affinity_matches_parked(next_aff, p)]
            sim_state = next_aff
        else:
            load_s = 0.0
            infer_s = 120.0
            miss_gib = 0.0

        # 如果发生了插队（pick_idx > 0），同步累减队首（模拟前序）的防饿死预算
        if pick_idx > 0 and sim_pending:
            head = sim_pending[0]
            sim_pending[0] = QueuedJobSpec(
                job_id=head.job_id,
                recipe=head.recipe,
                payload=head.payload,
                skipped_budget_s=head.skipped_budget_s + load_s + infer_s,
            )

        wait_s = round(cursor_s, 1)
        eta_s = round(cursor_s + load_s + infer_s, 1)
        estimates[chosen.job_id] = JobEstimate(
            queue_position=position,
            queue_wait_seconds=wait_s,
            estimated_load_seconds=round(load_s, 1),
            estimated_infer_seconds=round(infer_s, 1),
            eta_seconds=eta_s,
            missing_weights_gib=round(miss_gib, 2) if miss_gib > 0.01 else None,
            transition=trans_out,
        )
        cursor_s = eta_s

    return estimates, round(cursor_s, 1)
