import {
  b64urlJson,
  decodeBase64Bytes,
  encodeBase64Bytes,
  sha256Hex,
} from "../shared/http";
import { flyTo, getMapCenter, setStreetWays, StreetWay } from "./map";

type WasmRunner = (header: object, pixels?: Uint8Array) => any;

interface QueuedPacket {
  id: string;
  b64: string;
  telemetry: Record<string, unknown>;
}

const DB_NAME = "SkySolveConsumerCache";
const STORE_NAME = "kv";

async function cacheOp(key: string, val?: unknown): Promise<any> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE_NAME);
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const tx = req.result.transaction(
        STORE_NAME,
        val === undefined ? "readonly" : "readwrite",
      );
      const store = tx.objectStore(STORE_NAME);
      const op =
        val === undefined
          ? store.get(key)
          : val === null
            ? store.delete(key)
            : store.put(val, key);
      op.onerror = () => reject(op.error);
      op.onsuccess = () => resolve(op.result);
      tx.oncomplete = () => req.result.close();
    };
  });
}

let mountedAtlasHash = "";

function applyCoveragePayload(
  run: WasmRunner,
  payload: Record<string, any> | null | undefined,
  autoCenterIfEmpty: boolean,
): void {
  if (!payload) return;
  if (Array.isArray(payload.ways)) {
    const ways = payload.ways as StreetWay[];
    setStreetWays(ways);
    if (autoCenterIfEmpty && ways.length > 0 && ways[0].nodes.length > 0) {
      const [curLat, curLon] = getMapCenter();
      if (Math.abs(curLat - 20) < 0.01 && Math.abs(curLon) < 0.01) {
        const pt = ways[0].nodes[0];
        flyTo(pt[0], pt[1], 14);
      }
    }
  }
  if (payload.atlas && typeof payload.atlas === "object") {
    const raw = JSON.stringify(payload.atlas);
    const key = `${raw.length}:${raw.slice(0, 48)}`;
    if (key !== mountedAtlasHash) {
      try {
        run({ op: "atlas" }, new TextEncoder().encode(raw));
        mountedAtlasHash = key;
      } catch {}
    }
  }
}

/**
 * Hydrates cached perception weights & street/scene coverage from IndexedDB immediately,
 * then silently checks the server for updates via ETag in the background.
 */
export async function startSilentAssetSync(
  run: WasmRunner,
  isFileProtocol: boolean,
): Promise<void> {
  // 1. Instant offline hydration from IndexedDB
  try {
    const cachedModelB64 = await cacheOp("model_b64");
    if (typeof cachedModelB64 === "string" && cachedModelB64.length > 100) {
      run({ op: "set_model" }, decodeBase64Bytes(cachedModelB64));
    }
  } catch {}

  try {
    const cachedCoverage = await cacheOp("coverage_payload");
    if (cachedCoverage) {
      applyCoveragePayload(run, cachedCoverage, true);
    }
  } catch {}

  if (isFileProtocol) return;

  // 2. Silent background ETag check for latest perception weights
  (async () => {
    try {
      const prevEtag = (await cacheOp("model_etag").catch(() => "")) || "";
      const headers: Record<string, string> = {};
      if (prevEtag) headers["If-None-Match"] = String(prevEtag);
      const res = await fetch("/api/public/model", {
        credentials: "same-origin",
        headers,
      });
      if (res.status === 200) {
        const bytes = new Uint8Array(await res.arrayBuffer());
        run({ op: "set_model" }, bytes);
        const etag = res.headers.get("etag") || "";
        await cacheOp("model_b64", encodeBase64Bytes(bytes)).catch(() => {});
        if (etag) await cacheOp("model_etag", etag).catch(() => {});
      }
    } catch {}
  })();

  // 3. Silent background ETag check for regional street & scene coverage
  await syncCoverageForCenter(run, true);
}

let coverageSyncInflight = false;

export async function syncCoverageForCenter(
  run: WasmRunner,
  autoCenterIfEmpty = false,
): Promise<void> {
  if (location.protocol === "file:" || coverageSyncInflight) return;
  coverageSyncInflight = true;
  try {
    const [lat, lon] = getMapCenter();
    const prevEtag = (await cacheOp("coverage_etag").catch(() => "")) || "";
    const headers: Record<string, string> = { Accept: "application/json" };
    if (prevEtag) headers["If-None-Match"] = String(prevEtag);
    const res = await fetch(
      `/api/public/coverage?lat=${lat.toFixed(3)}&lon=${lon.toFixed(3)}`,
      { credentials: "same-origin", headers },
    );
    if (res.status === 200) {
      const data = await res.json();
      applyCoveragePayload(run, data, autoCenterIfEmpty);
      const etag = res.headers.get("etag") || data?.etag || "";
      await cacheOp("coverage_payload", data).catch(() => {});
      if (etag) await cacheOp("coverage_etag", etag).catch(() => {});
    }
  } catch {
  } finally {
    coverageSyncInflight = false;
  }
}

async function sendSkyPackBytes(
  bytes: Uint8Array,
  telemetry: Record<string, unknown>,
): Promise<boolean> {
  const digest = await sha256Hex(bytes);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const res = await fetch("/api/telemetry/skypack", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-SkySolve-Content-SHA256": digest,
      "Idempotency-Key": digest,
      "X-SkySolve-Weather": "auto",
      "X-SkySolve-Telemetry": b64urlJson(telemetry),
    },
    body: copy.buffer,
  });
  return res.ok;
}

export async function flushQueuedTelemetry(): Promise<void> {
  if (location.protocol === "file:" || !navigator.onLine) return;
  try {
    const queue = ((await cacheOp("telemetry_queue")) as QueuedPacket[]) || [];
    if (!Array.isArray(queue) || queue.length === 0) return;
    const remaining: QueuedPacket[] = [];
    for (const item of queue) {
      const ok = await sendSkyPackBytes(
        decodeBase64Bytes(item.b64),
        item.telemetry,
      ).catch(() => false);
      if (!ok) remaining.push(item);
    }
    await cacheOp("telemetry_queue", remaining);
  } catch {}
}

export async function enqueueOrSyncTelemetry(
  skypackB64: string,
  telemetry: Record<string, unknown>,
): Promise<void> {
  if (location.protocol === "file:") return;
  const bytes = decodeBase64Bytes(skypackB64);
  const ok = await sendSkyPackBytes(bytes, telemetry).catch(() => false);
  if (ok) {
    flushQueuedTelemetry();
    return;
  }
  try {
    const queue = ((await cacheOp("telemetry_queue")) as QueuedPacket[]) || [];
    const next = [...queue, { id: String(Date.now()), b64: skypackB64, telemetry }].slice(
      -8,
    );
    await cacheOp("telemetry_queue", next);
  } catch {}
}
