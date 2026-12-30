/**
 * Persistent browser-side media cache (Cache Storage API + in-memory ObjectURL pool).
 *
 * Videos fetched via <video> Range requests are poorly cached by Chrome's default HTTP
 * cache, causing repeated downloads on reload, tab switches, or filter toggles.
 * Storing complete MP4 blobs once in Cache Storage gives instant 0ms playback and
 * offline scrubbing across page reloads.
 */

const MEDIA_CACHE_NAME = "h3-combo-media-v1";
const MAX_CACHED_ENTRIES = 40;

const objectUrlPool = new Map<string, string>();
const inFlightLoads = new Map<string, Promise<string>>();

function hasCacheStorage(): boolean {
  return (
    typeof window !== "undefined" &&
    "caches" in window &&
    typeof window.caches?.open === "function"
  );
}

export function buildVersionedMediaUrl(url: string, sha256?: string): string {
  if (!sha256) return url;
  const tag = sha256.slice(0, 12);
  if (!tag) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}v=${encodeURIComponent(tag)}`;
}

function buildCacheKey(url: string, sha256?: string): string {
  const versioned = buildVersionedMediaUrl(url, sha256);
  if (typeof window === "undefined") return versioned;
  try {
    return new URL(versioned, window.location.origin).toString();
  } catch {
    return versioned;
  }
}

export function peekCachedMediaUrl(
  url: string,
  sha256?: string
): string | null {
  const key = buildCacheKey(url, sha256);
  return objectUrlPool.get(key) ?? null;
}

export async function lookupCachedMediaUrl(
  url: string,
  sha256?: string
): Promise<string | null> {
  const key = buildCacheKey(url, sha256);
  const existing = objectUrlPool.get(key);
  if (existing) return existing;
  if (!hasCacheStorage()) return null;

  try {
    const cache = await window.caches.open(MEDIA_CACHE_NAME);
    const matched = await cache.match(key);
    if (!matched) return null;
    const blob = await matched.blob();
    if (blob.size === 0) {
      await cache.delete(key);
      return null;
    }
    const blobUrl = URL.createObjectURL(blob);
    objectUrlPool.set(key, blobUrl);
    return blobUrl;
  } catch {
    return null;
  }
}

async function pruneOldCacheEntries(cache: Cache): Promise<void> {
  try {
    const keys = await cache.keys();
    if (keys.length <= MAX_CACHED_ENTRIES) return;
    const removeCount = keys.length - MAX_CACHED_ENTRIES;
    for (let i = 0; i < removeCount; i++) {
      const req = keys[i];
      if (!req) continue;
      await cache.delete(req);
      const oldBlobUrl = objectUrlPool.get(req.url);
      if (oldBlobUrl) {
        URL.revokeObjectURL(oldBlobUrl);
        objectUrlPool.delete(req.url);
      }
    }
  } catch {
    // 忽略浏览器配额清理异常
  }
}

export async function ensureCachedMediaUrl(
  url: string,
  sha256?: string
): Promise<string> {
  const key = buildCacheKey(url, sha256);
  const memHit = objectUrlPool.get(key);
  if (memHit) return memHit;

  const pending = inFlightLoads.get(key);
  if (pending) return pending;

  const task = (async (): Promise<string> => {
    const diskHit = await lookupCachedMediaUrl(url, sha256);
    if (diskHit) return diskHit;

    const versionedUrl = buildVersionedMediaUrl(url, sha256);
    try {
      const resp = await fetch(versionedUrl, { cache: "force-cache" });
      if (!resp.ok) {
        return versionedUrl;
      }
      const contentType =
        resp.headers.get("content-type") || "application/octet-stream";
      const buf = await resp.arrayBuffer();
      if (buf.byteLength === 0) {
        return versionedUrl;
      }
      const blob = new Blob([buf], { type: contentType });
      if (hasCacheStorage()) {
        try {
          const cache = await window.caches.open(MEDIA_CACHE_NAME);
          const headers = new Headers({
            "Content-Type": contentType,
            "Content-Length": String(buf.byteLength),
            "Cache-Control": "public, max-age=31536000, immutable",
          });
          await cache.put(key, new Response(blob, { status: 200, headers }));
          void pruneOldCacheEntries(cache);
        } catch {
          // 浏览器隐私模式或空间不足时仅保留内存 ObjectURL
        }
      }
      const blobUrl = URL.createObjectURL(blob);
      objectUrlPool.set(key, blobUrl);
      return blobUrl;
    } catch {
      return versionedUrl;
    } finally {
      inFlightLoads.delete(key);
    }
  })();

  inFlightLoads.set(key, task);
  return task;
}

export async function evictCachedMediaForJob(jobId: string): Promise<void> {
  const needle = `/jobs/${encodeURIComponent(jobId)}/`;
  for (const [key, blobUrl] of Array.from(objectUrlPool.entries())) {
    if (key.includes(needle)) {
      URL.revokeObjectURL(blobUrl);
      objectUrlPool.delete(key);
    }
  }
  if (!hasCacheStorage()) return;
  try {
    const cache = await window.caches.open(MEDIA_CACHE_NAME);
    const keys = await cache.keys();
    await Promise.all(
      keys
        .filter((req) => req.url.includes(needle))
        .map((req) => cache.delete(req))
    );
  } catch {
    // 忽略清理异常
  }
}
