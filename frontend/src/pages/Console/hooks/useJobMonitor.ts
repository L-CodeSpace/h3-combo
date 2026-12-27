import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import {
  cancelJob,
  getJobProgress,
  subscribeJobEvents,
} from "../services/h3Api";
import {
  RECENT_FETCH_LIMIT,
  mergeStoredJobArtifacts,
  readStoredJobs,
  upsertStoredJob,
  writeStoredJobs,
} from "../services/jobStorage";
import { generateImageThumbnail } from "../services/thumbnailCache";
import type {
  CachedArtifactSummary,
  JobCacheEntry,
  JobProgressSnapshot,
  StoredJobEntry,
  StoredJobParams,
} from "../types";

export function useJobMonitor(onJobTerminal: () => void) {
  const [storedJobs, setStoredJobs] = useState<StoredJobEntry[]>(readStoredJobs);
  const [jobCache, setJobCache] = useState<Record<string, JobCacheEntry>>({});
  const [fetchedWindowSize, setFetchedWindowSize] =
    useState<number>(RECENT_FETCH_LIMIT);
  const [lookupJobId, setLookupJobId] = useState<string>("");
  const [isLookingUp, setIsLookingUp] = useState(false);

  const activeStreamsRef = useRef<Map<string, () => void>>(new Map());
  const cachedThumbJobsRef = useRef<Set<string>>(new Set());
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
      const snap = await getJobProgress(jobId);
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

  // 首屏仅拉取近 5 条历史任务（省流保护），并自动响应分享链接 ?job_id=...
  useEffect(() => {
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
    const streams = activeStreamsRef.current;
    return () => {
      for (const close of streams.values()) {
        close();
      }
      streams.clear();
    };
  }, [fetchJobSnapshot, hydrateSlice]);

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
          feature_id: snapshot.feature_id,
          prompt,
          source: "local",
          params,
        })
      );
      if (snapshot.status === "completed") {
        cacheArtifactsForJob(snapshot);
      } else if (snapshot.status === "queued" || snapshot.status === "running") {
        watchJobStream(snapshot.job_id);
      }
    },
    [cacheArtifactsForJob, watchJobStream]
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
              feature_id: snap.feature_id,
              prompt: `外部查询 (${snap.feature_id})`,
              source: "manual",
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
      const snap = await cancelJob(jobId);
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

  const removeJob = useCallback(
    (jobId: string) => {
      closeStream(jobId);
      cachedThumbJobsRef.current.delete(jobId);
      setJobCache((prev) => {
        const next = { ...prev };
        delete next[jobId];
        return next;
      });
      setStoredJobs((prev) => {
        const next = prev.filter((item) => item.job_id !== jobId);
        writeStoredJobs(next);
        return next;
      });
    },
    [closeStream]
  );

  const loadMoreHistory = useCallback(async () => {
    const start = fetchedWindowSize;
    const nextWindow = fetchedWindowSize + RECENT_FETCH_LIMIT;
    setFetchedWindowSize(nextWindow);
    const slice = storedJobs.slice(start, nextWindow);
    if (slice.length > 0) {
      await hydrateSlice(slice);
    }
  }, [fetchedWindowSize, storedJobs, hydrateSlice]);

  const clearHistory = useCallback(() => {
    for (const close of activeStreamsRef.current.values()) {
      close();
    }
    activeStreamsRef.current.clear();
    cachedThumbJobsRef.current.clear();
    setJobCache({});
    setStoredJobs([]);
    writeStoredJobs([]);
    setFetchedWindowSize(RECENT_FETCH_LIMIT);
    setLookupJobId("");
    toast.success("已清空本地任务历史记录");
  }, []);

  return {
    storedJobs,
    jobCache,
    fetchedWindowSize,
    lookupJobId,
    isLookingUp,
    clearLookup: () => setLookupJobId(""),
    registerSubmittedJob,
    lookupJob,
    refreshOneJob,
    cancelOneJob,
    removeJob,
    loadMoreHistory,
    clearHistory,
  };
}
