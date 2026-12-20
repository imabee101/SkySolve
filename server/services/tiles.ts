import { Database } from "bun:sqlite";
import { deflateSync } from "node:zlib";
import { existsSync, mkdirSync, readFileSync, unlinkSync } from "node:fs";
import { dirname, join } from "node:path";
import { randomBytes } from "node:crypto";
import {
  Compression,
  FileSource as NodeFileSource,
  PMTiles,
  SharedPromiseCache,
  type RangeResponse,
  type Source,
} from "pmtiles";
import {
  MAPTERHORN_UPSTREAM_TILE_URL,
  PROTOMAPS_UPSTREAM_PLANET_URL,
  TILE_L1_MAX_BYTES,
  TILE_L2_MAX_BYTES,
  TILE_UPSTREAM_READTHROUGH,
  TILES_DIR,
} from "../config";
import {
  atomicWriteBytes,
  atomicWriteJson,
  sanitizeTag,
  sha256Hex,
} from "../http/response";
import { publishServerEvent } from "./events";
import {
  resolveS3Config,
  s3CheckHealth,
  s3DeleteObject,
  s3GetObjectBytes,
  s3PutObjectBytes,
  S3RangeSource,
} from "./s3";

const USER_AGENT = "SkySolve-TileEngine/2.3 (+https://skysolve.imabee.com)";

export interface RegionalPackMeta {
  id: string;
  name: string;
  s3_key: string | null;
  local_file: string | null;
  sha256: string;
  bytes: number;
  min_zoom: number;
  max_zoom: number;
  bbox: [number, number, number, number]; // [minLon, minLat, maxLon, maxLat]
  uploaded_by: string;
  uploaded_at: string;
}

export interface TileManifestDoc {
  version: 1;
  updated_at: string;
  planet_vector_key: string | null;
  base_vector_key: string | null;
  base_terrain_key: string | null;
  gazetteer_key: string | null;
  planet_sync?: {
    status: "idle" | "syncing" | "completed" | "failed";
    target_key?: string;
    uploaded_bytes?: number;
    total_bytes?: number;
    updated_at?: string;
    error?: string;
  };
  regions: RegionalPackMeta[];
}

export interface TileEngineStatus {
  s3: {
    configured: boolean;
    healthy: boolean;
    endpoint: string | null;
    bucket: string | null;
    latency_ms: number | null;
    error?: string;
  };
  manifest: TileManifestDoc;
  upstream_readthrough: boolean;
  cache: {
    l1_entries: number;
    l1_bytes: number;
    l1_max_bytes: number;
    l2_entries: number;
    l2_bytes: number;
    l2_max_bytes: number;
    hits_l1: number;
    hits_l2: number;
    hits_s3_pmtiles: number;
    hits_s3_cache: number;
    fills_upstream: number;
  };
}

/**
 * Deterministic minimal 1x1 PNG encoder (used for hermetic offline fallback DEM & empty sprite).
 */
function encode1x1Png(r: number, g: number, b: number, a: number): Uint8Array {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf: Uint8Array): number => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Uint8Array): Uint8Array => {
    const out = new Uint8Array(12 + data.length);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, data.length, false);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
    return out;
  };
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, 1, false);
  idv.setUint32(4, 1, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const rawScanline = new Uint8Array([0, r & 255, g & 255, b & 255, a & 255]);
  const idat = new Uint8Array(deflateSync(rawScanline));
  const cIhdr = chunk("IHDR", ihdr);
  const cIdat = chunk("IDAT", idat);
  const cIend = chunk("IEND", new Uint8Array(0));
  const total = new Uint8Array(sig.length + cIhdr.length + cIdat.length + cIend.length);
  let off = 0;
  for (const part of [sig, cIhdr, cIdat, cIend]) {
    total.set(part, off);
    off += part.length;
  }
  return total;
}

const TRANSPARENT_1X1_PNG = encode1x1Png(0, 0, 0, 0);
// Terrarium encoding: height_m = (R * 256 + G + B / 256) - 32768 -> (128, 0, 0) = 0.0 m
const NEUTRAL_TERRARIUM_PNG = encode1x1Png(128, 0, 0, 255);

/**
 * Native Bun C/Zig decompression callback for PMTiles v3 directory & tile blocks.
 */
async function bunPmtilesDecompress(
  buf: ArrayBuffer,
  compression: Compression,
): Promise<ArrayBuffer> {
  if (compression === Compression.None || compression === undefined) {
    return buf;
  }
  if (compression === Compression.Gzip) {
    const raw = new Uint8Array(buf);
    if (raw.length >= 2 && raw[0] === 0x1f && raw[1] === 0x8b) {
      const unzipped = Bun.gunzipSync(raw);
      const out = new ArrayBuffer(unzipped.byteLength);
      new Uint8Array(out).set(unzipped);
      return out;
    }
    return buf;
  }
  throw new Error(`Unsupported PMTiles compression: ${compression}`);
}

/**
 * Custom HTTP Range source with explicit User-Agent (avoids Cloudflare 403 on upstream reads).
 */
class HttpRangeSource implements Source {
  constructor(private readonly url: string) {}

  getKey(): string {
    return this.url;
  }

  async getBytes(
    offset: number,
    length: number,
    signal?: AbortSignal,
  ): Promise<RangeResponse> {
    const res = await fetch(this.url, {
      headers: {
        Range: `bytes=${offset}-${offset + length - 1}`,
        "User-Agent": USER_AGENT,
      },
      signal,
    });
    if (!res.ok && res.status !== 206) {
      throw new Error(`Upstream PMTiles HTTP ${res.status} on ${this.url}`);
    }
    return {
      data: await res.arrayBuffer(),
      etag: res.headers.get("etag") || undefined,
    };
  }
}

class LocalFileRangeSource implements Source {
  constructor(private readonly filePath: string) {}

  getKey(): string {
    return `file://${this.filePath}`;
  }

  async getBytes(offset: number, length: number): Promise<RangeResponse> {
    const slice = Bun.file(this.filePath).slice(offset, offset + length);
    return {
      data: await slice.arrayBuffer(),
    };
  }
}

void NodeFileSource;

interface L1Entry {
  bytes: Uint8Array;
  etag: string;
  contentType: string;
  isGzipped: boolean;
}

class ByteBoundedLru {
  private map = new Map<string, L1Entry>();
  private currentBytes = 0;

  constructor(private readonly maxBytes: number) {}

  get size(): number {
    return this.map.size;
  }

  get bytes(): number {
    return this.currentBytes;
  }

  get(key: string): L1Entry | undefined {
    const hit = this.map.get(key);
    if (!hit) return undefined;
    this.map.delete(key);
    this.map.set(key, hit);
    return hit;
  }

  set(key: string, entry: L1Entry): void {
    const existing = this.map.get(key);
    if (existing) {
      this.currentBytes -= existing.bytes.byteLength;
      this.map.delete(key);
    }
    if (entry.bytes.byteLength > this.maxBytes * 0.25) return;
    this.map.set(key, entry);
    this.currentBytes += entry.bytes.byteLength;
    while (this.currentBytes > this.maxBytes && this.map.size > 0) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.map.get(oldestKey)!;
      this.currentBytes -= oldest.bytes.byteLength;
      this.map.delete(oldestKey);
    }
  }
}

const l1Cache = new ByteBoundedLru(TILE_L1_MAX_BYTES);
const pmtilesDirCache = new SharedPromiseCache(256, true, bunPmtilesDecompress);
const pmtilesInstances = new Map<string, PMTiles>();
const inflightTiles = new Map<string, Promise<L1Entry | null>>();

let hitsL1 = 0;
let hitsL2 = 0;
let hitsS3Pmtiles = 0;
let hitsS3Cache = 0;
let fillsUpstream = 0;

let l2Db: Database | null = null;
let l2TotalBytes = 0;
let l2TotalEntries = 0;
let writesSincePrune = 0;

function ensureL2Db(): Database {
  if (l2Db) return l2Db;
  mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
  const dbPath = join(TILES_DIR, "l2-cache.sqlite");
  const db = new Database(dbPath, { create: true });
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA temp_store = MEMORY;
    CREATE TABLE IF NOT EXISTS tile_cache (
      cache_key TEXT PRIMARY KEY,
      content_type TEXT NOT NULL,
      is_gzip INTEGER NOT NULL,
      etag TEXT NOT NULL,
      byte_len INTEGER NOT NULL,
      last_hit INTEGER NOT NULL,
      payload BLOB NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_tile_cache_hit ON tile_cache(last_hit);
  `);
  const row = db
    .query("SELECT COUNT(*) as cnt, COALESCE(SUM(byte_len), 0) as total FROM tile_cache")
    .get() as { cnt: number; total: number } | null;
  l2TotalEntries = Number(row?.cnt || 0);
  l2TotalBytes = Number(row?.total || 0);
  l2Db = db;
  return db;
}

function l2Get(cacheKey: string): L1Entry | null {
  try {
    const db = ensureL2Db();
    const row = db
      .query(
        "SELECT content_type, is_gzip, etag, payload FROM tile_cache WHERE cache_key = ?1",
      )
      .get(cacheKey) as
      | {
          content_type: string;
          is_gzip: number;
          etag: string;
          payload: Uint8Array;
        }
      | null;
    if (!row) return null;
    db.query("UPDATE tile_cache SET last_hit = ?2 WHERE cache_key = ?1").run(
      cacheKey,
      Date.now(),
    );
    return {
      bytes: new Uint8Array(row.payload),
      etag: row.etag,
      contentType: row.content_type,
      isGzipped: row.is_gzip === 1,
    };
  } catch {
    return null;
  }
}

function l2Put(cacheKey: string, entry: L1Entry): void {
  try {
    const db = ensureL2Db();
    const prev = db
      .query("SELECT byte_len FROM tile_cache WHERE cache_key = ?1")
      .get(cacheKey) as { byte_len: number } | null;
    db.query(
      `INSERT OR REPLACE INTO tile_cache
        (cache_key, content_type, is_gzip, etag, byte_len, last_hit, payload)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)`,
    ).run(
      cacheKey,
      entry.contentType,
      entry.isGzipped ? 1 : 0,
      entry.etag,
      entry.bytes.byteLength,
      Date.now(),
      entry.bytes,
    );
    if (prev) {
      l2TotalBytes += entry.bytes.byteLength - prev.byte_len;
    } else {
      l2TotalEntries += 1;
      l2TotalBytes += entry.bytes.byteLength;
    }
    writesSincePrune++;
    if (l2TotalBytes > TILE_L2_MAX_BYTES && writesSincePrune >= 32) {
      writesSincePrune = 0;
      const targetBytes = Math.floor(TILE_L2_MAX_BYTES * 0.88);
      while (l2TotalBytes > targetBytes) {
        const victims = db
          .query(
            "SELECT cache_key, byte_len FROM tile_cache ORDER BY last_hit ASC LIMIT 128",
          )
          .all() as Array<{ cache_key: string; byte_len: number }>;
        if (victims.length === 0) break;
        const delStmt = db.query("DELETE FROM tile_cache WHERE cache_key = ?1");
        const tx = db.transaction((items: typeof victims) => {
          for (const v of items) {
            delStmt.run(v.cache_key);
            l2TotalBytes -= v.byte_len;
            l2TotalEntries = Math.max(0, l2TotalEntries - 1);
          }
        });
        tx(victims);
      }
    }
  } catch {}
}

const LOCAL_MANIFEST_FILE = join(TILES_DIR, "manifest.json");
let cachedManifest: TileManifestDoc | null = null;
let lastManifestSyncMs = 0;

function defaultManifest(): TileManifestDoc {
  return {
    version: 1,
    updated_at: new Date(0).toISOString(),
    planet_vector_key: null,
    base_vector_key: null,
    base_terrain_key: null,
    gazetteer_key: null,
    planet_sync: { status: "idle" },
    regions: [],
  };
}

function readLocalManifest(): TileManifestDoc {
  if (!existsSync(LOCAL_MANIFEST_FILE)) return defaultManifest();
  try {
    const parsed = JSON.parse(readFileSync(LOCAL_MANIFEST_FILE, "utf8"));
    if (parsed && parsed.version === 1) {
      return {
        ...defaultManifest(),
        ...parsed,
        regions: Array.isArray(parsed.regions) ? parsed.regions : [],
      };
    }
  } catch {}
  return defaultManifest();
}

export async function getActiveTileManifest(forceRefresh = false): Promise<TileManifestDoc> {
  const now = Date.now();
  if (cachedManifest && !forceRefresh && now - lastManifestSyncMs < 30_000) {
    return cachedManifest;
  }
  lastManifestSyncMs = now;
  const localDoc = readLocalManifest();
  const s3Cfg = resolveS3Config();
  if (s3Cfg) {
    try {
      const remote = await s3GetObjectBytes("manifest.json", s3Cfg);
      if (remote) {
        const parsed = JSON.parse(new TextDecoder().decode(remote.bytes));
        if (parsed && parsed.version === 1) {
          // Merge any local-only uploaded regions with S3 manifest
          const remoteRegions: RegionalPackMeta[] = Array.isArray(parsed.regions)
            ? parsed.regions
            : [];
          const seenIds = new Set(remoteRegions.map((r) => r.id));
          for (const lr of localDoc.regions) {
            if (!seenIds.has(lr.id)) remoteRegions.push(lr);
          }
          cachedManifest = {
            ...defaultManifest(),
            ...parsed,
            regions: remoteRegions,
          };
          mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
          atomicWriteJson(LOCAL_MANIFEST_FILE, cachedManifest);
          return cachedManifest;
        }
      }
    } catch {}
  }
  cachedManifest = localDoc;
  return cachedManifest;
}

export async function saveTileManifest(doc: TileManifestDoc): Promise<void> {
  doc.updated_at = new Date().toISOString();
  mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
  atomicWriteJson(LOCAL_MANIFEST_FILE, doc);
  cachedManifest = doc;
  lastManifestSyncMs = Date.now();
  const s3Cfg = resolveS3Config();
  if (s3Cfg) {
    const bytes = new TextEncoder().encode(JSON.stringify(doc, null, 2));
    await s3PutObjectBytes("manifest.json", bytes, "application/json", s3Cfg).catch(
      () => {},
    );
  }
}

function getS3Pmtiles(s3Key: string): PMTiles | null {
  const cfg = resolveS3Config();
  if (!cfg) return null;
  const cacheKey = `s3:${cfg.bucket}:${s3Key}`;
  let pm = pmtilesInstances.get(cacheKey);
  if (!pm) {
    pm = new PMTiles(
      new S3RangeSource(cfg, s3Key),
      pmtilesDirCache,
      bunPmtilesDecompress,
    );
    pmtilesInstances.set(cacheKey, pm);
  }
  return pm;
}

function getLocalPmtiles(relFile: string): PMTiles | null {
  const full = join(TILES_DIR, relFile);
  if (!existsSync(full)) return null;
  const cacheKey = `file:${full}`;
  let pm = pmtilesInstances.get(cacheKey);
  if (!pm) {
    pm = new PMTiles(
      new LocalFileRangeSource(full),
      pmtilesDirCache,
      bunPmtilesDecompress,
    );
    pmtilesInstances.set(cacheKey, pm);
  }
  return pm;
}

function getUpstreamProtomapsPmtiles(): PMTiles {
  const cacheKey = `http:${PROTOMAPS_UPSTREAM_PLANET_URL}`;
  let pm = pmtilesInstances.get(cacheKey);
  if (!pm) {
    pm = new PMTiles(
      new HttpRangeSource(PROTOMAPS_UPSTREAM_PLANET_URL),
      pmtilesDirCache,
      bunPmtilesDecompress,
    );
    pmtilesInstances.set(cacheKey, pm);
  }
  return pm;
}

function tileIntersectsBbox(
  z: number,
  x: number,
  y: number,
  bbox: [number, number, number, number],
): boolean {
  const n = 2 ** z;
  const minLon = (x / n) * 360 - 180;
  const maxLon = ((x + 1) / n) * 360 - 180;
  const latRadTop = Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n)));
  const latRadBot = Math.atan(Math.sinh(Math.PI * (1 - (2 * (y + 1)) / n)));
  const maxLat = (latRadTop * 180) / Math.PI;
  const minLat = (latRadBot * 180) / Math.PI;
  return !(
    maxLon < bbox[0] ||
    minLon > bbox[2] ||
    maxLat < bbox[1] ||
    minLat > bbox[3]
  );
}

function ensureGzipped(rawOrGz: Uint8Array): Uint8Array {
  if (rawOrGz.length >= 2 && rawOrGz[0] === 0x1f && rawOrGz[1] === 0x8b) {
    return rawOrGz;
  }
  return new Uint8Array(Bun.gzipSync(rawOrGz));
}

function makeTileEntry(
  bytes: Uint8Array,
  contentType: string,
  isGzipped: boolean,
): L1Entry {
  const digest = sha256Hex(bytes).slice(0, 24);
  return {
    bytes,
    etag: `"tile-${digest}"`,
    contentType,
    isGzipped,
  };
}

async function resolveVectorTileInternal(
  z: number,
  x: number,
  y: number,
): Promise<L1Entry | null> {
  const cacheKey = `vec:v4:${z}:${x}:${y}`;
  const l1 = l1Cache.get(cacheKey);
  if (l1) {
    hitsL1++;
    return l1;
  }

  const l2 = l2Get(cacheKey);
  if (l2) {
    hitsL2++;
    l1Cache.set(cacheKey, l2);
    return l2;
  }

  const manifest = await getActiveTileManifest();

  // 1. Check Regional z0-z15 PMTiles archives (Local or NUC S3)
  for (const reg of manifest.regions) {
    if (z < reg.min_zoom || z > reg.max_zoom) continue;
    if (!tileIntersectsBbox(z, x, y, reg.bbox)) continue;
    const pm =
      (reg.local_file ? getLocalPmtiles(reg.local_file) : null) ||
      (reg.s3_key ? getS3Pmtiles(reg.s3_key) : null);
    if (!pm) continue;
    try {
      const tile = await pm.getZxy(z, x, y);
      if (tile && tile.data.byteLength > 0) {
        hitsS3Pmtiles++;
        const gz = ensureGzipped(new Uint8Array(tile.data));
        const entry = makeTileEntry(gz, "application/vnd.mapbox-vector-tile", true);
        l1Cache.set(cacheKey, entry);
        l2Put(cacheKey, entry);
        return entry;
      }
    } catch {}
  }

  // 2. Check Full Planet PMTiles on NUC S3 (z0-z15) or Global Base PMTiles
  const s3ArchiveKey =
    manifest.planet_vector_key || manifest.base_vector_key;
  if (s3ArchiveKey) {
    const pm = getS3Pmtiles(s3ArchiveKey);
    if (pm) {
      try {
        const hdr = await pm.getHeader();
        if (z >= hdr.minZoom && z <= hdr.maxZoom) {
          const tile = await pm.getZxy(z, x, y);
          if (tile && tile.data.byteLength > 0) {
            hitsS3Pmtiles++;
            const gz = ensureGzipped(new Uint8Array(tile.data));
            const entry = makeTileEntry(gz, "application/vnd.mapbox-vector-tile", true);
            l1Cache.set(cacheKey, entry);
            l2Put(cacheKey, entry);
            return entry;
          }
          return null;
        }
      } catch {}
    }
  }

  // 3. Check NUC S3 Individual Read-Through Object Cache (`cache/vector/v4/{z}/{x}/{y}.mvt.gz`)
  const s3Cfg = resolveS3Config();
  const s3TileKey = `cache/vector/v4/${z}/${x}/${y}.mvt.gz`;
  if (s3Cfg) {
    try {
      const cachedObj = await s3GetObjectBytes(s3TileKey, s3Cfg);
      if (cachedObj && cachedObj.bytes.byteLength > 0) {
        hitsS3Cache++;
        const gz = ensureGzipped(cachedObj.bytes);
        const entry = makeTileEntry(gz, "application/vnd.mapbox-vector-tile", true);
        l1Cache.set(cacheKey, entry);
        l2Put(cacheKey, entry);
        return entry;
      }
    } catch {}
  }

  // 4. Upstream Protomaps v4.15.2 HTTP Range Read-Through + Permanent S3 & L2 Write-Back
  if (TILE_UPSTREAM_READTHROUGH) {
    try {
      const upstreamPm = getUpstreamProtomapsPmtiles();
      const tile = await upstreamPm.getZxy(z, x, y);
      if (tile && tile.data.byteLength > 0) {
        fillsUpstream++;
        const gz = ensureGzipped(new Uint8Array(tile.data));
        const entry = makeTileEntry(gz, "application/vnd.mapbox-vector-tile", true);
        l1Cache.set(cacheKey, entry);
        l2Put(cacheKey, entry);
        if (s3Cfg) {
          s3PutObjectBytes(
            s3TileKey,
            gz,
            "application/vnd.mapbox-vector-tile",
            s3Cfg,
          ).catch(() => {});
        }
        return entry;
      }
    } catch {}
  }

  return null;
}

async function resolveTerrainTileInternal(
  z: number,
  x: number,
  y: number,
): Promise<L1Entry | null> {
  const cacheKey = `dem:mh:${z}:${x}:${y}`;
  const l1 = l1Cache.get(cacheKey);
  if (l1) {
    hitsL1++;
    return l1;
  }

  const l2 = l2Get(cacheKey);
  if (l2) {
    hitsL2++;
    l1Cache.set(cacheKey, l2);
    return l2;
  }

  const manifest = await getActiveTileManifest();

  // 1. Check Global Base Mapterhorn 512px WebP Terrain PMTiles in NUC S3
  if (manifest.base_terrain_key) {
    const pm = getS3Pmtiles(manifest.base_terrain_key);
    if (pm) {
      try {
        const hdr = await pm.getHeader();
        if (z >= hdr.minZoom && z <= hdr.maxZoom) {
          const tile = await pm.getZxy(z, x, y);
          if (tile && tile.data.byteLength > 0) {
            hitsS3Pmtiles++;
            const entry = makeTileEntry(new Uint8Array(tile.data), "image/webp", false);
            l1Cache.set(cacheKey, entry);
            l2Put(cacheKey, entry);
            return entry;
          }
        }
      } catch {}
    }
  }

  // 2. Check NUC S3 Terrain Read-Through Cache (`cache/terrain/{z}/{x}/{y}.webp`)
  const s3Cfg = resolveS3Config();
  const s3DemKey = `cache/terrain/${z}/${x}/${y}.webp`;
  if (s3Cfg) {
    try {
      const cached = await s3GetObjectBytes(s3DemKey, s3Cfg);
      if (cached && cached.bytes.byteLength > 0) {
        hitsS3Cache++;
        const entry = makeTileEntry(cached.bytes, "image/webp", false);
        l1Cache.set(cacheKey, entry);
        l2Put(cacheKey, entry);
        return entry;
      }
    } catch {}
  }

  // 3. Upstream Mapterhorn Copernicus GLO-30 + LiDAR 512px WebP Read-Through + S3 Write-Back
  if (TILE_UPSTREAM_READTHROUGH) {
    try {
      const url = `${MAPTERHORN_UPSTREAM_TILE_URL}/${z}/${x}/${y}.webp`;
      const res = await fetch(url, {
        headers: { "User-Agent": USER_AGENT },
        signal: AbortSignal.timeout(7000),
      });
      if (res.ok) {
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (bytes.byteLength > 0) {
          fillsUpstream++;
          const entry = makeTileEntry(bytes, "image/webp", false);
          l1Cache.set(cacheKey, entry);
          l2Put(cacheKey, entry);
          if (s3Cfg) {
            s3PutObjectBytes(s3DemKey, bytes, "image/webp", s3Cfg).catch(() => {});
          }
          return entry;
        }
      }
    } catch {}
  }

  return null;
}

function coalesceTile(
  key: string,
  loader: () => Promise<L1Entry | null>,
): Promise<L1Entry | null> {
  const existing = inflightTiles.get(key);
  if (existing) return existing;
  const p = loader().finally(() => {
    inflightTiles.delete(key);
  });
  inflightTiles.set(key, p);
  return p;
}

function validateTileCoords(z: number, x: number, y: number, maxZ: number): boolean {
  if (!Number.isInteger(z) || !Number.isInteger(x) || !Number.isInteger(y)) return false;
  if (z < 0 || z > maxZ) return false;
  const limit = 2 ** z;
  return x >= 0 && x < limit && y >= 0 && y < limit;
}

export async function serveVectorTileHttp(
  req: Request,
  z: number,
  x: number,
  y: number,
  isHttps: boolean,
  cors: Record<string, string>,
): Promise<Response> {
  if (!validateTileCoords(z, x, y, 16)) {
    return new Response("Invalid tile coordinates", { status: 400, headers: cors });
  }
  const entry = await coalesceTile(`vec:${z}:${x}:${y}`, () =>
    resolveVectorTileInternal(z, x, y),
  );
  if (!entry) {
    return new Response(null, {
      status: 204,
      headers: {
        "Cache-Control": "public, max-age=3600",
        "X-Content-Type-Options": "nosniff",
        ...cors,
      },
    });
  }
  if (req.headers.get("if-none-match") === entry.etag) {
    return new Response(null, {
      status: 304,
      headers: { ETag: entry.etag, "Vary": "Accept-Encoding", ...cors },
    });
  }
  const acceptsGzip = (req.headers.get("accept-encoding") || "").includes("gzip");
  const bodyBytes =
    entry.isGzipped && !acceptsGzip
      ? new Uint8Array(Bun.gunzipSync(entry.bytes))
      : entry.bytes;

  const headers: Record<string, string> = {
    "Content-Type": entry.contentType,
    "Cache-Control": "public, max-age=86400, stale-while-revalidate=604800",
    ETag: entry.etag,
    Vary: "Accept-Encoding",
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (entry.isGzipped && acceptsGzip) {
    headers["Content-Encoding"] = "gzip";
  }
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(bodyBytes as unknown as BodyInit, { status: 200, headers });
}

export async function serveTerrainTileHttp(
  req: Request,
  z: number,
  x: number,
  y: number,
  isHttps: boolean,
  cors: Record<string, string>,
): Promise<Response> {
  if (!validateTileCoords(z, x, y, 15)) {
    return new Response("Invalid DEM coordinates", { status: 400, headers: cors });
  }
  const entry = await coalesceTile(`dem:${z}:${x}:${y}`, () =>
    resolveTerrainTileInternal(z, x, y),
  );
  if (!entry) {
    return new Response(NEUTRAL_TERRARIUM_PNG as unknown as BodyInit, {
      status: 200,
      headers: {
        "Content-Type": "image/png",
        "Cache-Control": "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        ...cors,
      },
    });
  }
  if (req.headers.get("if-none-match") === entry.etag) {
    return new Response(null, {
      status: 304,
      headers: { ETag: entry.etag, ...cors },
    });
  }
  const headers: Record<string, string> = {
    "Content-Type": entry.contentType,
    "Cache-Control": "public, max-age=604800, stale-while-revalidate=2592000",
    ETag: entry.etag,
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(entry.bytes as unknown as BodyInit, { status: 200, headers });
}

async function resolveStaticMapAsset(
  relAssetPath: string,
  s3AssetKey: string,
  contentType: string,
  upstreamFallbackUrl?: string,
): Promise<L1Entry | null> {
  const cacheKey = `asset:${relAssetPath}`;
  const l1 = l1Cache.get(cacheKey);
  if (l1) {
    hitsL1++;
    return l1;
  }

  const localPath = join(TILES_DIR, "assets", relAssetPath);
  if (existsSync(localPath)) {
    try {
      const bytes = new Uint8Array(readFileSync(localPath));
      const entry = makeTileEntry(bytes, contentType, false);
      l1Cache.set(cacheKey, entry);
      return entry;
    } catch {}
  }

  const s3Cfg = resolveS3Config();
  if (s3Cfg) {
    try {
      const obj = await s3GetObjectBytes(s3AssetKey, s3Cfg);
      if (obj && obj.bytes.byteLength > 0) {
        hitsS3Cache++;
        mkdirSync(dirname(localPath), { recursive: true, mode: 0o700 });
        atomicWriteBytes(localPath, obj.bytes, 0o600);
        const entry = makeTileEntry(obj.bytes, contentType, false);
        l1Cache.set(cacheKey, entry);
        return entry;
      }
    } catch {}
  }

  if (TILE_UPSTREAM_READTHROUGH && upstreamFallbackUrl) {
    try {
      const res = await fetch(upstreamFallbackUrl, {
        headers: { "User-Agent": USER_AGENT },
        signal: AbortSignal.timeout(6000),
      });
      if (res.ok) {
        const bytes = new Uint8Array(await res.arrayBuffer());
        mkdirSync(dirname(localPath), { recursive: true, mode: 0o700 });
        atomicWriteBytes(localPath, bytes, 0o600);
        if (s3Cfg) {
          s3PutObjectBytes(s3AssetKey, bytes, contentType, s3Cfg).catch(() => {});
        }
        const entry = makeTileEntry(bytes, contentType, false);
        l1Cache.set(cacheKey, entry);
        return entry;
      }
    } catch {}
  }

  return null;
}

export async function serveGlyphRangeHttp(
  req: Request,
  fontstackRaw: string,
  rangeRaw: string,
  isHttps: boolean,
  cors: Record<string, string>,
): Promise<Response> {
  const fontstack = decodeURIComponent(fontstackRaw).replace(/[^a-zA-Z0-9 _-]/g, "");
  const range = decodeURIComponent(rangeRaw).replace(/\.pbf$/i, "");
  if (!fontstack || !/^\d+-\d+$/.test(range)) {
    return new Response("Invalid glyph range", { status: 400, headers: cors });
  }
  const rel = `fonts/${fontstack}/${range}.pbf`;
  const s3Key = `assets/${rel}`;
  const upstreamUrl = `https://protomaps.github.io/basemaps-assets/fonts/${encodeURIComponent(
    fontstack,
  )}/${range}.pbf`;

  const entry = await coalesceTile(`glyph:${fontstack}:${range}`, () =>
    resolveStaticMapAsset(rel, s3Key, "application/x-protobuf", upstreamUrl),
  );

  if (!entry) {
    // Valid empty protobuf payload for hermetic offline CI
    return new Response(new Uint8Array(0), {
      status: 200,
      headers: {
        "Content-Type": "application/x-protobuf",
        "Cache-Control": "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        ...cors,
      },
    });
  }

  if (req.headers.get("if-none-match") === entry.etag) {
    return new Response(null, { status: 304, headers: { ETag: entry.etag, ...cors } });
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/x-protobuf",
    "Cache-Control": "public, max-age=604800, immutable",
    ETag: entry.etag,
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(entry.bytes as unknown as BodyInit, { status: 200, headers });
}

export async function serveSpriteAssetHttp(
  req: Request,
  assetNameRaw: string,
  isHttps: boolean,
  cors: Record<string, string>,
): Promise<Response> {
  const asset = decodeURIComponent(assetNameRaw);
  if (!/^(light|dark|white|grayscale|black)(@2x)?\.(json|png)$/.test(asset)) {
    return new Response("Invalid sprite asset", { status: 400, headers: cors });
  }
  const isJson = asset.endsWith(".json");
  const ct = isJson ? "application/json; charset=utf-8" : "image/png";
  const rel = `sprites/v4/${asset}`;
  const s3Key = `assets/${rel}`;
  const upstreamUrl = `https://protomaps.github.io/basemaps-assets/sprites/v4/${asset}`;

  const entry = await coalesceTile(`sprite:${asset}`, () =>
    resolveStaticMapAsset(rel, s3Key, ct, upstreamUrl),
  );

  if (!entry) {
    const fallback = isJson
      ? new TextEncoder().encode("{}")
      : TRANSPARENT_1X1_PNG;
    return new Response(fallback as unknown as BodyInit, {
      status: 200,
      headers: {
        "Content-Type": ct,
        "Cache-Control": "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        ...cors,
      },
    });
  }

  if (req.headers.get("if-none-match") === entry.etag) {
    return new Response(null, { status: 304, headers: { ETag: entry.etag, ...cors } });
  }

  const headers: Record<string, string> = {
    "Content-Type": ct,
    "Cache-Control": "public, max-age=604800, immutable",
    ETag: entry.etag,
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(entry.bytes as unknown as BodyInit, { status: 200, headers });
}

/**
 * Ingests an Admin-uploaded `.pmtiles` vector archive into local disk + NUC RustFS S3 (`s3://skysolve-maps/basemaps/regions/`),
 * validates its PMTiles v3 magic & zoom bounds, and registers it in the live tile cascade.
 */
export async function ingestRegionalPmtilesPack(opts: {
  name: string;
  pmtilesBytes: Uint8Array;
  uploadedBy: string;
}): Promise<RegionalPackMeta> {
  if (opts.pmtilesBytes.byteLength < 127) {
    throw new Error("File is too small to be a valid PMTiles v3 archive.");
  }
  const magic = new TextDecoder().decode(opts.pmtilesBytes.subarray(0, 7));
  if (magic !== "PMTiles") {
    throw new Error("Invalid PMTiles v3 header magic.");
  }

  const digest = sha256Hex(opts.pmtilesBytes);
  const manifest = await getActiveTileManifest(true);
  const existing = manifest.regions.find((r) => r.sha256 === digest);
  if (existing) return existing;

  const slug = sanitizeTag(opts.name || "regional-pack", "regional-pack");
  const id = `pmtiles_${slug}_${digest.slice(0, 10)}_${randomBytes(2).toString("hex")}`;
  const relLocal = `regions/${id}.pmtiles`;
  const fullLocal = join(TILES_DIR, relLocal);
  mkdirSync(dirname(fullLocal), { recursive: true, mode: 0o700 });
  atomicWriteBytes(fullLocal, opts.pmtilesBytes, 0o600);

  const pm = new PMTiles(
    new LocalFileRangeSource(fullLocal),
    pmtilesDirCache,
    bunPmtilesDecompress,
  );
  const hdr = await pm.getHeader();
  const bbox: [number, number, number, number] = [
    Number.isFinite(hdr.minLon) ? hdr.minLon : -180,
    Number.isFinite(hdr.minLat) ? hdr.minLat : -85,
    Number.isFinite(hdr.maxLon) ? hdr.maxLon : 180,
    Number.isFinite(hdr.maxLat) ? hdr.maxLat : 85,
  ];

  let s3Key: string | null = null;
  const s3Cfg = resolveS3Config();
  if (s3Cfg) {
    const targetKey = `basemaps/regions/${id}.pmtiles`;
    await s3PutObjectBytes(
      targetKey,
      opts.pmtilesBytes,
      "application/vnd.pmtiles",
      s3Cfg,
    );
    s3Key = targetKey;
  }

  const meta: RegionalPackMeta = {
    id,
    name: opts.name.trim().slice(0, 80) || slug,
    s3_key: s3Key,
    local_file: relLocal,
    sha256: digest,
    bytes: opts.pmtilesBytes.byteLength,
    min_zoom: hdr.minZoom,
    max_zoom: hdr.maxZoom,
    bbox,
    uploaded_by: opts.uploadedBy,
    uploaded_at: new Date().toISOString(),
  };

  manifest.regions.unshift(meta);
  await saveTileManifest(manifest);
  publishServerEvent("coverage_updated", { action: "pmtiles_added", pack: meta });
  return meta;
}

export async function deleteRegionalPmtilesPack(packId: string): Promise<boolean> {
  if (!/^pmtiles_[a-zA-Z0-9_-]+$/.test(packId)) return false;
  const manifest = await getActiveTileManifest(true);
  const idx = manifest.regions.findIndex((r) => r.id === packId);
  if (idx < 0) return false;
  const [removed] = manifest.regions.splice(idx, 1);

  if (removed.local_file) {
    const full = join(TILES_DIR, removed.local_file);
    try {
      if (existsSync(full)) unlinkSync(full);
    } catch {}
    pmtilesInstances.delete(`file:${full}`);
  }
  const s3Cfg = resolveS3Config();
  if (removed.s3_key && s3Cfg) {
    pmtilesInstances.delete(`s3:${s3Cfg.bucket}:${removed.s3_key}`);
    await s3DeleteObject(removed.s3_key, s3Cfg).catch(() => {});
  }

  await saveTileManifest(manifest);
  publishServerEvent("coverage_updated", { action: "pmtiles_deleted", id: packId });
  return true;
}

export async function getTileEngineStatus(): Promise<TileEngineStatus> {
  ensureL2Db();
  const [s3Health, manifest] = await Promise.all([
    s3CheckHealth(),
    getActiveTileManifest(),
  ]);
  return {
    s3: s3Health,
    manifest,
    upstream_readthrough: TILE_UPSTREAM_READTHROUGH,
    cache: {
      l1_entries: l1Cache.size,
      l1_bytes: l1Cache.bytes,
      l1_max_bytes: TILE_L1_MAX_BYTES,
      l2_entries: l2TotalEntries,
      l2_bytes: l2TotalBytes,
      l2_max_bytes: TILE_L2_MAX_BYTES,
      hits_l1: hitsL1,
      hits_l2: hitsL2,
      hits_s3_pmtiles: hitsS3Pmtiles,
      hits_s3_cache: hitsS3Cache,
      fills_upstream: fillsUpstream,
    },
  };
}
