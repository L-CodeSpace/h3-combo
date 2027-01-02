import { HTTPError } from "ky";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import {
  batchDeleteJobs as batchDeleteJobsApi,
  cancelJob,
  deleteJob,
  getJobProgress,
  listJobs,
  type ListJobsArgs,
} from "@/api/generated/operations";
import {
  ADMIN_SECRET_CHANGED_EVENT,
  ADMIN_SECRET_STORAGE_KEY,
  USER_ID_OVERRIDE_STORAGE_KEY,
  getAdminSecret,
  getBrowserFingerprint,
  getOrInitUserId,
  isUsingCustomUserId,
  resetToBrowserFingerprint,
  setCustomUserId,
} from "../services/clientIdentity";
import { subscribeJobEvents } from "../services/h3Api";
import {
  RECENT_FETCH_LIMIT,
  mergeStoredJobArtifacts,
  readDynamicPrompt,
  readStoredJobs,
  readNoise,
  readTelaRecipe,
  readImageRecipe,
  upsertStoredJob,
  writeStoredJobs,
} from "../services/jobStorage";
import { evictCachedMediaForJob } from "../services/mediaCache";
import { generateImageThumbnail } from "../services/thumbnailCache";
import type {
  CachedArtifactSummary,
  JobCacheEntry,
  JobOwnerSummary,
  JobProgressSnapshot,
  QualityPreset,
  ServerJobFilterParams,
  StoredJobEntry,
  StoredJobParams,
} from "../types";

function buildListJobsQuery(
  offset: number,
  activeFilter: string,
  activeQuery: ServerJobFilterParams
): NonNullable<ListJobsArgs["query"]> {
  const query: NonNullable<ListJobsArgs["query"]> = {
    limit: SERVER_PAGE_SIZE,
    offset,
  };
  if (activeFilter !== "__all__" && activeFilter.trim()) {
    query.owner_id = activeFilter.trim();
  }
  if (activeQuery.job_id?.trim()) query.job_id = activeQuery.job_id.trim();
  if (activeQuery.modality && activeQuery.modality !== "all") {
    query.modality = activeQuery.modality;
  }
  if (
    typeof activeQuery.started_after === "number" &&
    Number.isFinite(activeQuery.started_after)
  ) {
    query.started_after = String(activeQuery.started_after);
  }
  if (
    typeof activeQuery.started_before === "number" &&
    Number.isFinite(activeQuery.started_before)
  ) {
    query.started_before = String(activeQuery.started_before);
  }
  if (activeQuery.q?.trim()) query.q = activeQuery.q.trim();
  return query;
}

const VALID_QUALITY_PRESETS = new Set<QualityPreset>([
  "480p",
  "720p",
  "1080p",
  "1k",
  "2k",
  "4k",
]);

function snapshotToStoredParams(
  snap: JobProgressSnapshot
): StoredJobParams | undefined {
  const raw = snap.params_summary;
  if (!raw || typeof raw !== "object") return undefined;
  const tab = snap.feature_id.startsWith("image") ? "image_tela" : "tela";
  const params: StoredJobParams = {
    tab,
    ...readNoise(raw),
    ...readDynamicPrompt(raw),
  };
  const recipe = readTelaRecipe(raw.tela_recipe);
  const imageRecipe = readImageRecipe(raw.tela_recipe);
  if (imageRecipe) {
    params.tab = "image_tela";
    params.image_recipe = imageRecipe;
  }
  if (recipe) {
    params.tab = "tela";
    params.tela_recipe = recipe;
  }
  if (typeof raw.width === "number" && Number.isFinite(raw.width)) {
    params.width = raw.width;
  }
  if (typeof raw.height === "number" && Number.isFinite(raw.height)) {
    params.height = raw.height;
  }
  if (
    typeof raw.duration_sec === "number" &&
    Number.isFinite(raw.duration_sec)
  ) {
    params.duration_sec = raw.duration_sec;
  }
  if (typeof raw.steps === "number" && Number.isFinite(raw.steps)) {
    params.steps = raw.steps;
  }
  if (typeof raw.generate_audio === "boolean") {
    params.generate_audio = raw.generate_audio;
  }
  if (
    raw.mode === "t2v" ||
    raw.mode === "fl2va" ||
    raw.mode === "ref2va" ||
    raw.mode === "remake"
  ) {
    params.video_mode = raw.mode;
  }
  if (typeof raw.remake_pins === "string" && raw.remake_pins.trim()) {
    params.remake_pins = raw.remake_pins.trim();
  }
  if (
    raw.audio_mode === "auto" ||
    raw.audio_mode === "generate" ||
    raw.audio_mode === "forced" ||
    raw.audio_mode === "none"
  ) {
    params.audio_mode = raw.audio_mode;
  }
  if (typeof raw.match_ref_size === "boolean") {
    params.match_ref_size = raw.match_ref_size;
  }
  if (typeof raw.remove_background === "boolean") {
    params.remove_background = raw.remove_background;
  }
  if (raw.matting_model === "ben2" || raw.matting_model === "birefnet") {
    params.matting_model = raw.matting_model;
  }
  if (typeof raw.ref_count === "number" && Number.isFinite(raw.ref_count)) {
    params.ref_count = raw.ref_count;
  }
  if (
    typeof raw.ref_video_count === "number" &&
    Number.isFinite(raw.ref_video_count)
  ) {
    params.ref_video_count = raw.ref_video_count;
  }
  if (
    typeof raw.ref_audio_count === "number" &&
    Number.isFinite(raw.ref_audio_count)
  ) {
    params.ref_audio_count = raw.ref_audio_count;
  }
  if (typeof raw.has_first_frame === "boolean") {
    params.has_first_frame = raw.has_first_frame;
  }
  if (typeof raw.has_last_frame === "boolean") {
    params.has_last_frame = raw.has_last_frame;
  }
  if (
    typeof raw.quality_preset === "string" &&
    VALID_QUALITY_PRESETS.has(raw.quality_preset as QualityPreset)
  ) {
    params.quality_preset = raw.quality_preset as QualityPreset;
  }
  return params;
}

function snapshotToStoredEntry(snap: JobProgressSnapshot): StoredJobEntry {
  const artifacts: CachedArtifactSummary[] = snap.artifacts
    .filter((a) => a.filename !== "thumb.webp")
    .map((a) => ({
      filename: a.filename,
      content_type: a.content_type,
      size_bytes: a.size_bytes,
      download_url: a.download_url,
    }));
  return {
    job_id: snap.job_id,
    owner_id: snap.owner_id ?? null,
    feature_id: snap.feature_id,
    prompt: snap.prompt_preview ?? "",
    source: "server",
    saved_at: snap.created_at,
    params: snapshotToStoredParams(snap),
    artifacts: artifacts.length > 0 ? artifacts : undefined,
    references:
      snap.references && snap.references.length > 0
        ? snap.references
        : undefined,
  };
}

const SERVER_PAGE_SIZE = 100;

export function useJobMonitor(onJobTerminal: () => void) {
  const [storedJobs, setStoredJobs] = useState<StoredJobEntry[]>(readStoredJobs);
  const [serverJobs, setServerJobs] = useState<StoredJobEntry[]>([]);
  const [serverTotal, setServerTotal] = useState<number>(0);
  const [jobCache, setJobCache] = useState<Record<string, JobCacheEntry>>({});
  const [fetchedWindowSize, setFetchedWindowSize] =
    useState<number>(RECENT_FETCH_LIMIT);
  const [lookupJobId, setLookupJobId] = useState<string>("");
  const [isLookingUp, setIsLookingUp] = useState(false);

  const [viewerRole, setViewerRole] = useState<"user" | "admin">("user");
  const [viewerUserId, setViewerUserId] = useState<string | null>(null);
  const [browserFingerprint, setBrowserFingerprint] = useState<string | null>(
    null
  );
  const [isCustomUserId, setIsCustomUserId] = useState<boolean>(
    isUsingCustomUserId
  );
  const [serverOwners, setServerOwners] = useState<JobOwnerSummary[]>([]);
  const [adminOwnerFilter, setAdminOwnerFilterState] =
    useState<string>("__all__");
  const [isSyncingServerJobs, setIsSyncingServerJobs] = useState(false);

  const activeStreamsRef = useRef<Map<string, () => void>>(new Map());
  const cachedThumbJobsRef = useRef<Set<string>>(new Set());
  const warnedInvalidSecretRef = useRef<string | null>(null);
  const adminOwnerFilterRef = useRef<string>("__all__");
  adminOwnerFilterRef.current = adminOwnerFilter;
  const serverFilterRef = useRef<ServerJobFilterParams>({});
  const onJobTerminalRef = useRef(onJobTerminal);
  onJobTerminalRef.current = onJobTerminal;

  const cacheArtifactsForJob = useCallback((snap: JobProgressSnapshot) => {
    if (snap.status !== "completed" || snap.artifacts.length === 0) return;
    if (cachedThumbJobsRef.current.has(snap.job_id)) return;
    cachedThumbJobsRef.current.add(snap.job_id);

    // 优先使用服务端已生成的轻量 thumb.webp，避免重复下载整张大图或视频
    const thumbArt = snap.artifacts.find((a) => a.filename === "thumb.webp");
    const primaryArtifacts = snap.artifacts.some((a) =>
      a.content_type.startsWith("video/")
    )
      ? snap.artifacts.filter((a) => a.filename !== "thumb.webp")
      : snap.artifacts;

    const baseSummaries: CachedArtifactSummary[] = primaryArtifacts.map(
      (art) => ({
        filename: art.filename,
        content_type: art.content_type,
        size_bytes: art.size_bytes,
        download_url: art.download_url,
      })
    );
    setStoredJobs((prev) =>
      mergeStoredJobArtifacts(prev, snap.job_id, baseSummaries)
    );

    void Promise.all(
      primaryArtifacts.map(async (art): Promise<CachedArtifactSummary> => {
        const isImage = art.content_type.startsWith("image/");
        const isVideo = art.content_type.startsWith("video/");
        const thumbSourceUrl = isImage
          ? art.download_url
          : isVideo && thumbArt
            ? thumbArt.download_url
            : null;
        const thumbnail_data_url = thumbSourceUrl
          ? await generateImageThumbnail(thumbSourceUrl)
          : undefined;
        return {
          filename: art.filename,
          content_type: art.content_type,
          size_bytes: art.size_bytes,
          download_url: art.download_url,
          thumbnail_data_url,
        };
      })
    ).then((withThumbs) => {
      setStoredJobs((prev) =>
        mergeStoredJobArtifacts(prev, snap.job_id, withThumbs)
      );
    });
  }, []);

  const closeStream = useCallback((jobId: string) => {
    const close = activeStreamsRef.current.get(jobId);
    if (close) {
      close();
      activeStreamsRef.current.delete(jobId);
    }
  }, []);

  const watchJobStream = useCallback(
    (jobId: string) => {
      if (activeStreamsRef.current.has(jobId)) return;
      const unsubscribe = subscribeJobEvents(
        jobId,
        (snap) => {
          setJobCache((prev) => ({
            ...prev,
            [jobId]: { kind: "snapshot", snapshot: snap },
          }));
          if (snap.status === "completed") {
            cacheArtifactsForJob(snap);
          }
        },
        () => {
          activeStreamsRef.current.delete(jobId);
          onJobTerminalRef.current();
        }
      );
      activeStreamsRef.current.set(jobId, unsubscribe);
    },
    [cacheArtifactsForJob]
  );

  const fetchJobSnapshot = useCallback(
    async (jobId: string): Promise<JobProgressSnapshot> => {
      const snap = await getJobProgress({
        path: { job_id: jobId },
      }).json();
      setJobCache((prev) => ({
        ...prev,
        [jobId]: { kind: "snapshot", snapshot: snap },
      }));
      if (snap.status === "completed") {
        cacheArtifactsForJob(snap);
      } else if (snap.status === "queued" || snap.status === "running") {
        watchJobStream(jobId);
      }
      return snap;
    },
    [cacheArtifactsForJob, watchJobStream]
  );

  const syncServerJobs = useCallback(
    async (
      ownerFilterOverride?: string,
      filterOverride?: ServerJobFilterParams
    ) => {
      const activeFilter = ownerFilterOverride ?? adminOwnerFilterRef.current;
      const activeQuery = filterOverride ?? serverFilterRef.current;
      setIsSyncingServerJobs(true);
      try {
        const [nativeFp, uid] = await Promise.all([
          getBrowserFingerprint(),
          getOrInitUserId(),
        ]);
        setBrowserFingerprint(nativeFp);
        setViewerUserId(uid);
        setIsCustomUserId(isUsingCustomUserId());
        const resp = await listJobs({
          query: buildListJobsQuery(0, activeFilter, activeQuery),
        }).json();
        setViewerRole(resp.viewer_role);
        setViewerUserId(resp.viewer_user_id ?? uid);
        setServerTotal(resp.total);
        setServerOwners(resp.owners ?? []);

        if (resp.admin_secret_invalid) {
          const curSecret = getAdminSecret() ?? "";
          if (curSecret && warnedInvalidSecretRef.current !== curSecret) {
            warnedInvalidSecretRef.current = curSecret;
            toast.warning("管理员密钥未生效", {
              description:
                "服务端未配置 H3_ADMIN_SECRET 或密钥不匹配，当前仅展示本人产物。",
            });
          }
        } else {
          warnedInvalidSecretRef.current = null;
        }

        const respJobs = resp.jobs ?? [];
        const mapped = respJobs.map(snapshotToStoredEntry);
        setServerJobs(mapped);

        setJobCache((prev) => {
          const next = { ...prev };
          for (const snap of respJobs) {
            next[snap.job_id] = { kind: "snapshot", snapshot: snap };
          }
          return next;
        });

        for (const snap of respJobs) {
          if (snap.status === "queued" || snap.status === "running") {
            watchJobStream(snap.job_id);
          } else if (
            snap.status === "completed" &&
            resp.viewer_role === "user" &&
            snap.owner_id !== null
          ) {
            cacheArtifactsForJob(snap);
          }
        }
      } catch {
        // 服务端离线或旧版无 /jobs 接口时平稳回退本地记录
      } finally {
        setIsSyncingServerJobs(false);
      }
    },
    [cacheArtifactsForJob, watchJobStream]
  );

  const setAdminOwnerFilter = useCallback(
    (nextFilter: string) => {
      setAdminOwnerFilterState(nextFilter);
      adminOwnerFilterRef.current = nextFilter;
      void syncServerJobs(nextFilter);
    },
    [syncServerJobs]
  );

  const applyServerFilters = useCallback(
    (nextFilters: ServerJobFilterParams) => {
      serverFilterRef.current = nextFilters;
      void syncServerJobs(undefined, nextFilters);
    },
    [syncServerJobs]
  );

  const hydrateSlice = useCallback(
    async (entries: StoredJobEntry[]) => {
      await Promise.all(
        entries.map(async (item) => {
          try {
            await fetchJobSnapshot(item.job_id);
          } catch (err) {
            const msg = err instanceof Error ? err.message : "查询失败";
            setJobCache((prev) => ({
              ...prev,
              [item.job_id]: { kind: "error", message: msg },
            }));
          }
        })
      );
    },
    [fetchJobSnapshot]
  );

  // 首屏初始化用户指纹 ID、同步服务端作品列表（含管理员全员视角），并兼容分享链接 ?job_id=...
  useEffect(() => {
    void syncServerJobs("__all__");
    const initial = readStoredJobs().slice(0, RECENT_FETCH_LIMIT);
    if (initial.length > 0) {
      void hydrateSlice(initial);
    }
    const params = new URLSearchParams(window.location.search);
    const sharedJobId = params.get("job_id")?.trim();
    if (sharedJobId) {
      setLookupJobId(sharedJobId);
      setIsLookingUp(true);
      void fetchJobSnapshot(sharedJobId)
        .then(() => {
          toast.success(`已通过分享链接加载任务 ${sharedJobId.slice(0, 12)}`);
        })
        .catch((err: unknown) => {
          const msg = err instanceof Error ? err.message : "查询失败";
          setJobCache((prev) => ({
            ...prev,
            [sharedJobId]: { kind: "error", message: msg },
          }));
        })
        .finally(() => {
          setIsLookingUp(false);
        });
    }

    const handleStorageChange = (evt: StorageEvent) => {
      if (
        evt.key === ADMIN_SECRET_STORAGE_KEY ||
        evt.key === USER_ID_OVERRIDE_STORAGE_KEY ||
        evt.key === null
      ) {
        void syncServerJobs();
      }
    };
    const handleAdminChanged = () => {
      void syncServerJobs();
    };
    window.addEventListener("storage", handleStorageChange);
    window.addEventListener(ADMIN_SECRET_CHANGED_EVENT, handleAdminChanged);

    const streams = activeStreamsRef.current;
    return () => {
      window.removeEventListener("storage", handleStorageChange);
      window.removeEventListener(
        ADMIN_SECRET_CHANGED_EVENT,
        handleAdminChanged
      );
      for (const close of streams.values()) {
        close();
      }
      streams.clear();
    };
  }, [fetchJobSnapshot, hydrateSlice, syncServerJobs]);

  // 合并展示列表：管理员视角优先展示全员服务端产物（不污染本地 localStorage）；普通用户合并本地缓存与服务端本人产物
  const displayedJobs = useMemo<StoredJobEntry[]>(() => {
    const localById = new Map(storedJobs.map((item) => [item.job_id, item]));
    if (viewerRole === "admin") {
      return serverJobs.map((srv) => {
        const local = localById.get(srv.job_id);
        if (!local) return srv;
        return {
          ...srv,
          prompt: srv.prompt || local.prompt,
          params: local.params ?? srv.params,
          artifacts: local.artifacts ?? srv.artifacts,
          references: srv.references ?? local.references,
        };
      });
    }

    const merged: StoredJobEntry[] = [];
    const seen = new Set<string>();
    for (const srv of serverJobs) {
      seen.add(srv.job_id);
      const local = localById.get(srv.job_id);
      if (local) {
        merged.push({
          ...local,
          owner_id: srv.owner_id ?? local.owner_id,
          prompt: local.prompt || srv.prompt,
          params: local.params ?? srv.params,
          artifacts: local.artifacts ?? srv.artifacts,
          references: srv.references ?? local.references,
        });
      } else {
        merged.push(srv);
      }
    }
    for (const local of storedJobs) {
      if (seen.has(local.job_id)) continue;
      if (local.source === "manual") {
        merged.push(local);
        continue;
      }
      if (viewerUserId && local.owner_id && local.owner_id !== viewerUserId) {
        continue;
      }
      if (isCustomUserId && local.owner_id !== viewerUserId) {
        continue;
      }
      merged.push(local);
    }
    return merged;
  }, [viewerRole, viewerUserId, isCustomUserId, serverJobs, storedJobs]);

  const registerSubmittedJob = useCallback(
    (
      snapshot: JobProgressSnapshot,
      prompt: string,
      params?: StoredJobParams
    ) => {
      setJobCache((prev) => ({
        ...prev,
        [snapshot.job_id]: { kind: "snapshot", snapshot },
      }));
      setStoredJobs((prev) =>
        upsertStoredJob(prev, {
          job_id: snapshot.job_id,
          owner_id: snapshot.owner_id ?? viewerUserId,
          feature_id: snapshot.feature_id,
          prompt,
          source: "local",
          params,
        })
      );
      setServerJobs((prev) => {
        const entry = snapshotToStoredEntry(snapshot);
        const filtered = prev.filter((item) => item.job_id !== snapshot.job_id);
        return [
          {
            ...entry,
            prompt: prompt || entry.prompt,
            params: params ?? entry.params,
          },
          ...filtered,
        ];
      });
      if (snapshot.status === "completed") {
        cacheArtifactsForJob(snapshot);
      } else if (snapshot.status === "queued" || snapshot.status === "running") {
        watchJobStream(snapshot.job_id);
      }
    },
    [cacheArtifactsForJob, viewerUserId, watchJobStream]
  );

  const lookupJob = useCallback(
    async (rawJobId: string, saveToLocal: boolean) => {
      const jobId = rawJobId.trim();
      if (!jobId) return;
      setLookupJobId(jobId);
      setIsLookingUp(true);
      try {
        const snap = await fetchJobSnapshot(jobId);
        if (saveToLocal) {
          setStoredJobs((prev) =>
            upsertStoredJob(prev, {
              job_id: jobId,
              owner_id: snap.owner_id ?? null,
              feature_id: snap.feature_id,
              prompt: snap.prompt_preview || `外部查询 (${snap.feature_id})`,
              source: "manual",
              params: snapshotToStoredParams(snap),
            })
          );
          if (snap.status === "completed") {
            cachedThumbJobsRef.current.delete(jobId);
            cacheArtifactsForJob(snap);
          }
        }
        toast.success(`已获取任务 ${jobId.slice(0, 12)} 状态`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "查询失败";
        setJobCache((prev) => ({
          ...prev,
          [jobId]: { kind: "error", message: msg },
        }));
        toast.error("查询任务失败", { description: msg });
      } finally {
        setIsLookingUp(false);
      }
    },
    [cacheArtifactsForJob, fetchJobSnapshot]
  );

  const refreshOneJob = useCallback(
    async (jobId: string) => {
      try {
        await fetchJobSnapshot(jobId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "刷新失败";
        setJobCache((prev) => ({
          ...prev,
          [jobId]: { kind: "error", message: msg },
        }));
        toast.error("刷新任务状态失败", { description: msg });
      }
    },
    [fetchJobSnapshot]
  );

  const cancelOneJob = useCallback(async (jobId: string) => {
    try {
      const snap = await cancelJob({
        path: { job_id: jobId },
      }).json();
      setJobCache((prev) => ({
        ...prev,
        [jobId]: { kind: "snapshot", snapshot: snap },
      }));
      toast.info("已发送取消请求");
      onJobTerminalRef.current();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "取消任务失败";
      toast.error("取消任务失败", { description: msg });
    }
  }, []);

  const purgeLocalIds = useCallback(
    (ids: Iterable<string>) => {
      const idSet = new Set(ids);
      if (idSet.size === 0) return;
      for (const jid of idSet) {
        closeStream(jid);
        cachedThumbJobsRef.current.delete(jid);
        void evictCachedMediaForJob(jid);
      }
      setJobCache((prev) => {
        const next = { ...prev };
        for (const jid of idSet) delete next[jid];
        return next;
      });
      setServerJobs((prev) => prev.filter((item) => !idSet.has(item.job_id)));
      setStoredJobs((prev) => {
        const next = prev.filter((item) => !idSet.has(item.job_id));
        writeStoredJobs(next);
        return next;
      });
      setLookupJobId((prev) => (idSet.has(prev) ? "" : prev));
    },
    [closeStream]
  );

  const removeJob = useCallback(
    async (jobId: string) => {
      try {
        await deleteJob({ path: { job_id: jobId } });
      } catch (err) {
        if (!(err instanceof HTTPError && err.response.status === 404)) {
          const msg = err instanceof Error ? err.message : "删除任务产物失败";
          toast.error("删除任务失败", { description: msg });
          return;
        }
      }
      purgeLocalIds([jobId]);
      setServerTotal((prev) => Math.max(0, prev - 1));
      toast.success(`已永久删除任务 #${jobId.slice(0, 8)} 及其磁盘产物`);
      void syncServerJobs();
    },
    [purgeLocalIds, syncServerJobs]
  );

  const batchDeleteJobs = useCallback(
    async (jobIds: string[]) => {
      if (jobIds.length === 0) return;
      try {
        const res = await batchDeleteJobsApi({
          body: { job_ids: jobIds },
        }).json();
        const missingButLocal = res.denied_or_missing_ids.filter(
          (id) => !serverJobs.some((item) => item.job_id === id)
        );
        purgeLocalIds([...res.deleted_ids, ...missingButLocal]);
        if (res.deleted_count > 0 || missingButLocal.length > 0) {
          toast.success(res.message);
        } else {
          toast.warning(res.message);
        }
        await syncServerJobs();
      } catch (err) {
        const msg = err instanceof Error ? err.message : "批量删除产物失败";
        toast.error("批量删除失败", { description: msg });
      }
    },
    [purgeLocalIds, serverJobs, syncServerJobs]
  );

  const switchUserId = useCallback(
    async (rawId: string): Promise<boolean> => {
      try {
        const nextId = setCustomUserId(rawId);
        for (const close of activeStreamsRef.current.values()) {
          close();
        }
        activeStreamsRef.current.clear();
        setIsCustomUserId(true);
        setViewerUserId(nextId);
        setFetchedWindowSize(RECENT_FETCH_LIMIT);
        setServerJobs([]);
        setServerTotal(0);
        setJobCache({});
        await syncServerJobs();
        toast.success(`已切换至指纹 ID：${nextId.slice(0, 14)}`);
        return true;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "切换指纹 ID 失败";
        toast.error("切换指纹 ID 失败", { description: msg });
        return false;
      }
    },
    [syncServerJobs]
  );

  const resetUserId = useCallback(async () => {
    const nativeId = await resetToBrowserFingerprint();
    for (const close of activeStreamsRef.current.values()) {
      close();
    }
    activeStreamsRef.current.clear();
    setIsCustomUserId(false);
    setViewerUserId(nativeId);
    setFetchedWindowSize(RECENT_FETCH_LIMIT);
    setServerJobs([]);
    setServerTotal(0);
    setJobCache({});
    await syncServerJobs();
    toast.success(`已恢复本机浏览器指纹：${nativeId.slice(0, 14)}`);
  }, [syncServerJobs]);

  const loadMoreHistory = useCallback(async () => {
    const start = fetchedWindowSize;
    const nextWindow = fetchedWindowSize + RECENT_FETCH_LIMIT;
    setFetchedWindowSize(nextWindow);

    if (nextWindow > serverJobs.length && serverJobs.length < serverTotal) {
      try {
        const activeFilter = adminOwnerFilterRef.current;
        const activeQuery = serverFilterRef.current;
        const resp = await listJobs({
          query: buildListJobsQuery(
            serverJobs.length,
            activeFilter,
            activeQuery
          ),
        }).json();
        const respJobs = resp.jobs ?? [];
        setServerTotal(resp.total);
        const mapped = respJobs.map(snapshotToStoredEntry);
        setServerJobs((prev) => {
          const seen = new Set(prev.map((item) => item.job_id));
          const extra = mapped.filter((item) => !seen.has(item.job_id));
          return extra.length > 0 ? [...prev, ...extra] : prev;
        });
        setJobCache((prev) => {
          const next = { ...prev };
          for (const snap of respJobs) {
            next[snap.job_id] = { kind: "snapshot", snapshot: snap };
          }
          return next;
        });
        for (const snap of respJobs) {
          if (snap.status === "queued" || snap.status === "running") {
            watchJobStream(snap.job_id);
          }
        }
      } catch {
        // 服务端翻页失败时继续展示已缓存条目
      }
    }

    const slice = displayedJobs.slice(start, nextWindow);
    if (slice.length > 0) {
      await hydrateSlice(slice);
    }
  }, [
    fetchedWindowSize,
    serverJobs.length,
    serverTotal,
    displayedJobs,
    hydrateSlice,
    watchJobStream,
  ]);

  const clearHistory = useCallback(async () => {
    try {
      const targetOwner =
        viewerRole === "admin" && adminOwnerFilterRef.current !== "__all__"
          ? adminOwnerFilterRef.current
          : null;
      const res = await batchDeleteJobsApi({
        body: {
          job_ids: null,
          owner_id: targetOwner,
        },
      }).json();
      const keepRunning = new Set(res.skipped_running_ids);
      const localOnlyIds = storedJobs
        .map((item) => item.job_id)
        .filter((id) => !keepRunning.has(id));
      purgeLocalIds([...res.deleted_ids, ...localOnlyIds]);
      setFetchedWindowSize(RECENT_FETCH_LIMIT);
      toast.success(res.message);
      await syncServerJobs();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "清空任务产物失败";
      toast.error("清空产物失败", { description: msg });
    }
  }, [purgeLocalIds, storedJobs, syncServerJobs, viewerRole]);

  return {
    storedJobs: displayedJobs,
    localStoredCount: storedJobs.length,
    serverTotal,
    jobCache,
    fetchedWindowSize,
    lookupJobId,
    isLookingUp,
    viewerRole,
    viewerUserId,
    browserFingerprint,
    isCustomUserId,
    serverOwners,
    adminOwnerFilter,
    isSyncingServerJobs,
    setAdminOwnerFilter,
    applyServerFilters,
    syncServerJobs,
    switchUserId,
    resetUserId,
    clearLookup: () => setLookupJobId(""),
    registerSubmittedJob,
    lookupJob,
    refreshOneJob,
    cancelOneJob,
    removeJob,
    batchDeleteJobs,
    loadMoreHistory,
    clearHistory,
  };
}
