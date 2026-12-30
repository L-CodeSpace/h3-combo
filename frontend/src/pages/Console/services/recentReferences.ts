/**
 * 纯前端 IndexedDB 最近参考图缓存（无服务端接口依赖）。
 * - 自动记录 Ideogram 4.6 / FL2VA / Ref2VA 中上传、拖拽或复用的参考图
 * - 原始图片 Blob 存入 IndexedDB（LRU 上限 16 张，单张上限 20MB），同时保存轻量缩略图用于瞬时展示
 * - 浏览器不支持 IndexedDB 或受限时优雅降级为内存缓存
 */

export interface RecentReferenceMeta {
  sourceJobId?: string;
  sourceFilename?: string;
  sourceKind?: "artifact" | "reference";
}

export interface RecentReferenceItem extends RecentReferenceMeta {
  id: string;
  fingerprint: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  thumbDataUrl: string;
  addedAt: number;
}

interface StoredRecentReference extends RecentReferenceItem {
  blob: Blob;
}

const DB_NAME = "h3_combo_recent_refs_db";
const DB_VERSION = 1;
const STORE_NAME = "refs";
const MAX_RECENT_REFS = 16;
const MAX_FILE_BYTES = 20 * 1024 * 1024;
const THUMB_MAX_DIM = 160;

const memoryFallback = new Map<string, StoredRecentReference>();
const listeners = new Set<() => void>();
let dbPromise: Promise<IDBDatabase | null> | null = null;

function notifyListeners(): void {
  for (const listener of listeners) {
    try {
      listener();
    } catch {
      // ignore subscriber errors
    }
  }
}

export function subscribeRecentReferences(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function openDb(): Promise<IDBDatabase | null> {
  if (typeof window === "undefined" || !("indexedDB" in window)) {
    return Promise.resolve(null);
  }
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      const req = window.indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function toPublicItem(rec: StoredRecentReference): RecentReferenceItem {
  const { blob: _blob, ...rest } = rec;
  void _blob;
  return rest;
}

async function createImageThumbnailDataUrl(blob: Blob): Promise<string> {
  if (typeof document === "undefined") return "";
  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("thumbnail decode failed"));
      el.src = objectUrl;
    });
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    if (iw <= 0 || ih <= 0) return "";
    const scale = Math.min(1, THUMB_MAX_DIM / Math.max(iw, ih));
    const tw = Math.max(1, Math.round(iw * scale));
    const th = Math.max(1, Math.round(ih * scale));
    const canvas = document.createElement("canvas");
    canvas.width = tw;
    canvas.height = th;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "";
    ctx.drawImage(img, 0, 0, tw, th);
    const webp = canvas.toDataURL("image/webp", 0.78);
    if (webp.startsWith("data:image/webp")) return webp;
    return canvas.toDataURL("image/jpeg", 0.8);
  } catch {
    return "";
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

function buildFingerprint(file: File, meta?: RecentReferenceMeta): string {
  if (meta?.sourceJobId && meta?.sourceFilename) {
    return `srv:${meta.sourceJobId}:${meta.sourceFilename}`;
  }
  return `file:${file.name}:${file.size}:${file.lastModified}`;
}

function isImageFile(file: File): boolean {
  if (file.type.startsWith("image/")) return true;
  return /\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(file.name);
}

async function readAllRecordsFromDb(
  db: IDBDatabase
): Promise<StoredRecentReference[]> {
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => {
        const list = Array.isArray(req.result)
          ? (req.result as StoredRecentReference[])
          : [];
        resolve(list);
      };
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });
}

export async function listRecentReferences(): Promise<RecentReferenceItem[]> {
  const db = await openDb();
  const records = db
    ? await readAllRecordsFromDb(db)
    : Array.from(memoryFallback.values());
  return records
    .sort((a, b) => b.addedAt - a.addedAt)
    .slice(0, MAX_RECENT_REFS)
    .map(toPublicItem);
}

export async function recordRecentReferenceFiles(
  files: ReadonlyArray<File>,
  meta?: RecentReferenceMeta
): Promise<void> {
  const validFiles = files.filter(
    (file) => isImageFile(file) && file.size > 0 && file.size <= MAX_FILE_BYTES
  );
  if (validFiles.length === 0) return;

  const db = await openDb();
  const existing = db
    ? await readAllRecordsFromDb(db)
    : Array.from(memoryFallback.values());

  const byFingerprint = new Map<string, StoredRecentReference>();
  for (const item of existing) {
    byFingerprint.set(item.fingerprint, item);
  }

  let changed = false;
  const nowBase = Date.now();
  const toPut: StoredRecentReference[] = [];

  for (let idx = 0; idx < validFiles.length; idx++) {
    const file = validFiles[idx];
    if (!file) continue;
    const fingerprint = buildFingerprint(file, meta);
    const prev =
      byFingerprint.get(fingerprint) ??
      existing.find(
        (it) => it.name === file.name && it.sizeBytes === file.size
      );
    const thumbDataUrl =
      prev?.thumbDataUrl || (await createImageThumbnailDataUrl(file));
    const id =
      prev?.id ??
      `${nowBase.toString(36)}-${Math.random().toString(36).slice(2, 8)}-${idx}`;
    const record: StoredRecentReference = {
      id,
      fingerprint: prev?.fingerprint ?? fingerprint,
      name: file.name || "reference.png",
      mimeType: file.type || "image/png",
      sizeBytes: file.size,
      blob: file,
      thumbDataUrl,
      addedAt: nowBase + idx,
      sourceJobId: meta?.sourceJobId ?? prev?.sourceJobId,
      sourceFilename: meta?.sourceFilename ?? prev?.sourceFilename,
      sourceKind: meta?.sourceKind ?? prev?.sourceKind,
    };
    byFingerprint.set(record.fingerprint, record);
    toPut.push(record);
    changed = true;
  }

  if (!changed) return;

  const merged = Array.from(byFingerprint.values()).sort(
    (a, b) => b.addedAt - a.addedAt
  );
  const keepIds = new Set(merged.slice(0, MAX_RECENT_REFS).map((r) => r.id));
  const toDeleteIds = merged
    .slice(MAX_RECENT_REFS)
    .map((r) => r.id);

  if (!db) {
    memoryFallback.clear();
    for (const rec of merged.slice(0, MAX_RECENT_REFS)) {
      memoryFallback.set(rec.id, rec);
    }
    notifyListeners();
    return;
  }

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      for (const rec of toPut) {
        if (keepIds.has(rec.id)) {
          store.put(rec);
        }
      }
      for (const delId of toDeleteIds) {
        store.delete(delId);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
  notifyListeners();
}

export async function restoreRecentReferenceFile(
  id: string
): Promise<File | null> {
  const db = await openDb();
  let rec: StoredRecentReference | undefined;

  if (!db) {
    rec = memoryFallback.get(id);
  } else {
    rec = await new Promise<StoredRecentReference | undefined>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readonly");
        const req = tx.objectStore(STORE_NAME).get(id);
        req.onsuccess = () =>
          resolve(req.result as StoredRecentReference | undefined);
        req.onerror = () => resolve(undefined);
      } catch {
        resolve(undefined);
      }
    });
  }

  if (!rec?.blob) return null;
  const mime = rec.mimeType || rec.blob.type || "image/png";
  return new File([rec.blob], rec.name || "reference.png", {
    type: mime,
    lastModified: rec.addedAt,
  });
}

export async function removeRecentReference(id: string): Promise<void> {
  const db = await openDb();
  if (!db) {
    memoryFallback.delete(id);
    notifyListeners();
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
  notifyListeners();
}

export async function clearRecentReferences(): Promise<void> {
  const db = await openDb();
  if (!db) {
    memoryFallback.clear();
    notifyListeners();
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
  notifyListeners();
}
