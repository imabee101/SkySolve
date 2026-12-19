import { existsSync, readFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";
import { randomBytes } from "node:crypto";
import { LAYERS_DIR } from "../config";
import {
  atomicWriteBytes,
  atomicWriteJson,
  sanitizeTag,
  sha256Hex,
} from "../http/response";
import { publishServerEvent } from "./events";

export type LatLon = [number, number];

export interface StreetWay {
  nodes: LatLon[];
  name: string;
  type: string;
}

export interface CoverageLayerMeta {
  id: string;
  kind: "osm" | "atlas";
  name: string;
  sha256: string;
  bytes: number;
  feature_count: number;
  bbox: [number, number, number, number] | null; // [minLat, minLon, maxLat, maxLon]
  global_registered: boolean;
  uploaded_by: string;
  uploaded_at: string;
  payload_file: string;
}

interface LayersIndexDoc {
  version: 1;
  layers: CoverageLayerMeta[];
}

interface CachedCoverageBundle {
  etag: string;
  updated_at: string;
  layers: CoverageLayerMeta[];
  waysByLayer: Map<string, StreetWay[]>;
  atlasRawByLayer: Map<string, string>;
}

const INDEX_FILE = join(LAYERS_DIR, "layers-index.json");
let cache: CachedCoverageBundle | null = null;

function readIndex(): LayersIndexDoc {
  if (!existsSync(INDEX_FILE)) {
    return { version: 1, layers: [] };
  }
  try {
    const parsed = JSON.parse(readFileSync(INDEX_FILE, "utf8"));
    if (Array.isArray(parsed?.layers)) {
      return { version: 1, layers: parsed.layers };
    }
  } catch {}
  return { version: 1, layers: [] };
}

function writeIndex(doc: LayersIndexDoc): void {
  atomicWriteJson(INDEX_FILE, doc);
  cache = null;
}

function decodeXmlEntities(s: string): string {
  return s
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">");
}

function parseAttributes(attrText: string): Record<string, string> {
  const out: Record<string, string> = {};
  const re = /([a-zA-Z0-9_:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(attrText)) !== null) {
    out[m[1]] = decodeXmlEntities(m[2] ?? m[3] ?? "");
  }
  return out;
}

/**
 * Server-side OpenStreetMap XML vector compiler.
 * Pre-indexes street, building, park, and water ways + WGS-84 bounding box on upload
 * so consumer web & mobile clients never download or parse raw XML.
 */
export function compileOsmXmlToWays(xml: string): {
  ways: StreetWay[];
  bbox: [number, number, number, number];
} {
  if (!xml.includes("<osm") || (!xml.includes("<node") && !xml.includes("<way"))) {
    throw new Error("Invalid OpenStreetMap XML document.");
  }

  const nodes = new Map<string, LatLon>();
  const nodeRe = /<node\b([^>]*?)\/?>/g;
  let nm: RegExpExecArray | null;
  while ((nm = nodeRe.exec(xml)) !== null) {
    const attrs = parseAttributes(nm[1]);
    const id = attrs.id;
    const lat = Number(attrs.lat);
    const lon = Number(attrs.lon);
    if (
      id &&
      Number.isFinite(lat) &&
      Number.isFinite(lon) &&
      Math.abs(lat) <= 85 &&
      Math.abs(lon) <= 180
    ) {
      nodes.set(id, [
        Math.round(lat * 1e6) / 1e6,
        Math.round(lon * 1e6) / 1e6,
      ]);
    }
  }

  if (nodes.size === 0) {
    throw new Error("OSM extract contains no valid geographic nodes.");
  }

  let minLat = 90;
  let minLon = 180;
  let maxLat = -90;
  let maxLon = -180;
  const ways: StreetWay[] = [];

  const wayRe = /<way\b[^>]*>([\s\S]*?)<\/way>/g;
  let wm: RegExpExecArray | null;
  while ((wm = wayRe.exec(xml)) !== null) {
    const body = wm[1];
    const tags: Record<string, string> = {};
    const tagRe = /<tag\b([^>]*?)\/?>/g;
    let tm: RegExpExecArray | null;
    while ((tm = tagRe.exec(body)) !== null) {
      const a = parseAttributes(tm[1]);
      if (a.k && a.v !== undefined) tags[a.k] = a.v;
    }

    const type =
      tags.highway ||
      (tags.building
        ? "building"
        : tags.leisure === "park"
          ? "park"
          : tags.natural === "water" || tags.waterway
            ? "water"
            : "");
    if (!type) continue;

    const pts: LatLon[] = [];
    const ndRe = /<nd\b([^>]*?)\/?>/g;
    let ndm: RegExpExecArray | null;
    while ((ndm = ndRe.exec(body)) !== null) {
      const a = parseAttributes(ndm[1]);
      if (a.ref) {
        const pt = nodes.get(a.ref);
        if (pt) {
          pts.push(pt);
          if (pt[0] < minLat) minLat = pt[0];
          if (pt[0] > maxLat) maxLat = pt[0];
          if (pt[1] < minLon) minLon = pt[1];
          if (pt[1] > maxLon) maxLon = pt[1];
        }
      }
    }

    if (pts.length >= 2) {
      ways.push({
        nodes: pts,
        name: (tags.name || "").slice(0, 80),
        type: type.slice(0, 32),
      });
    }
  }

  if (ways.length === 0) {
    throw new Error("No street, building, park, or water geometry found in OSM extract.");
  }

  return {
    ways,
    bbox: [minLat, minLon, maxLat, maxLon],
  };
}

export function ingestOsmLayer(opts: {
  name: string;
  xmlBytes: Uint8Array;
  uploadedBy: string;
}): CoverageLayerMeta {
  if (opts.xmlBytes.length > 32 * 1024 * 1024) {
    throw new Error("OSM XML extract exceeds 32 MB limit.");
  }
  const digest = sha256Hex(opts.xmlBytes);
  const xmlText = new TextDecoder("utf-8", { fatal: false }).decode(opts.xmlBytes);
  const { ways, bbox } = compileOsmXmlToWays(xmlText);

  const doc = readIndex();
  const existing = doc.layers.find((l) => l.sha256 === digest && l.kind === "osm");
  if (existing) {
    return existing;
  }

  const cleanName = sanitizeTag(opts.name || "street-coverage", "street-coverage");
  const id = `osm_${digest.slice(0, 14)}_${randomBytes(2).toString("hex")}`;
  const payloadFile = `${id}.streets.json`;
  const payloadBytes = Buffer.from(JSON.stringify(ways), "utf8");
  atomicWriteBytes(join(LAYERS_DIR, payloadFile), payloadBytes, 0o600);

  const meta: CoverageLayerMeta = {
    id,
    kind: "osm",
    name: opts.name.trim().slice(0, 80) || cleanName,
    sha256: digest,
    bytes: payloadBytes.length,
    feature_count: ways.length,
    bbox,
    global_registered: true,
    uploaded_by: opts.uploadedBy,
    uploaded_at: new Date().toISOString(),
    payload_file: payloadFile,
  };

  doc.layers.unshift(meta);
  writeIndex(doc);
  publishServerEvent("coverage_updated", { action: "added", layer: meta });
  return meta;
}

export function ingestAtlasLayer(opts: {
  name: string;
  atlasBytes: Uint8Array;
  uploadedBy: string;
}): CoverageLayerMeta {
  if (opts.atlasBytes.length > 32 * 1024 * 1024) {
    throw new Error("3D scene atlas exceeds 32 MB limit.");
  }
  const digest = sha256Hex(opts.atlasBytes);
  const text = new TextDecoder("utf-8", { fatal: true }).decode(opts.atlasBytes);
  let parsed: any;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error("Scene atlas must be valid SkySolve JSON.");
  }
  if (!Array.isArray(parsed?.views) || parsed.views.length < 1) {
    throw new Error("Scene atlas must contain at least one calibrated view.");
  }

  const doc = readIndex();
  const existing = doc.layers.find((l) => l.sha256 === digest && l.kind === "atlas");
  if (existing) {
    return existing;
  }

  let bbox: [number, number, number, number] | null = null;
  let globalReg = false;
  if (
    Array.isArray(parsed.origin) &&
    parsed.origin.length >= 2 &&
    typeof parsed.origin[0] === "number" &&
    typeof parsed.origin[1] === "number" &&
    Math.abs(parsed.origin[0]) <= 85 &&
    Math.abs(parsed.origin[1]) <= 180
  ) {
    const [lat, lon] = parsed.origin;
    bbox = [lat - 0.02, lon - 0.02, lat + 0.02, lon + 0.02];
    globalReg = true;
  }

  const id = `atlas_${digest.slice(0, 14)}_${randomBytes(2).toString("hex")}`;
  const payloadFile = `${id}.atlas.json`;
  const compact = Buffer.from(JSON.stringify(parsed), "utf8");
  atomicWriteBytes(join(LAYERS_DIR, payloadFile), compact, 0o600);

  const label =
    (opts.name.trim() || String(parsed.name || "").trim() || "scene-atlas").slice(0, 80);

  const meta: CoverageLayerMeta = {
    id,
    kind: "atlas",
    name: label,
    sha256: digest,
    bytes: compact.length,
    feature_count: parsed.views.length,
    bbox,
    global_registered: globalReg,
    uploaded_by: opts.uploadedBy,
    uploaded_at: new Date().toISOString(),
    payload_file: payloadFile,
  };

  doc.layers.unshift(meta);
  writeIndex(doc);
  publishServerEvent("coverage_updated", { action: "added", layer: meta });
  return meta;
}

export function listCoverageLayers(): CoverageLayerMeta[] {
  return readIndex().layers;
}

export function deleteCoverageLayer(layerId: string): boolean {
  if (!/^(osm|atlas)_[a-zA-Z0-9_]+$/.test(layerId)) return false;
  const doc = readIndex();
  const idx = doc.layers.findIndex((l) => l.id === layerId);
  if (idx < 0) return false;
  const [removed] = doc.layers.splice(idx, 1);
  try {
    const p = join(LAYERS_DIR, removed.payload_file);
    if (existsSync(p)) unlinkSync(p);
  } catch {}
  writeIndex(doc);
  publishServerEvent("coverage_updated", { action: "deleted", id: layerId });
  return true;
}

function ensureCache(): CachedCoverageBundle {
  if (cache) return cache;
  const doc = readIndex();
  const waysByLayer = new Map<string, StreetWay[]>();
  const atlasRawByLayer = new Map<string, string>();
  const activeLayers: CoverageLayerMeta[] = [];

  for (const l of doc.layers) {
    const p = join(LAYERS_DIR, l.payload_file);
    if (!existsSync(p)) continue;
    try {
      const txt = readFileSync(p, "utf8");
      if (l.kind === "osm") {
        const parsed = JSON.parse(txt) as StreetWay[];
        if (Array.isArray(parsed)) {
          waysByLayer.set(l.id, parsed);
          activeLayers.push(l);
        }
      } else {
        atlasRawByLayer.set(l.id, txt);
        activeLayers.push(l);
      }
    } catch {}
  }

  const fingerprint = activeLayers.map((l) => `${l.id}:${l.sha256}`).join("|");
  const etag = `"cov-${sha256Hex(Buffer.from(fingerprint, "utf8")).slice(0, 24)}"`;

  cache = {
    etag,
    updated_at: activeLayers[0]?.uploaded_at ?? new Date(0).toISOString(),
    layers: activeLayers,
    waysByLayer,
    atlasRawByLayer,
  };
  return cache;
}

export function getPublicCoveragePayload(
  lat?: number | null,
  lon?: number | null,
): {
  etag: string;
  body: {
    ok: true;
    etag: string;
    ways: StreetWay[];
    atlas: Record<string, unknown> | null;
    regions: Array<{
      id: string;
      kind: "osm" | "atlas";
      name: string;
      bbox: [number, number, number, number] | null;
      feature_count: number;
    }>;
  };
} {
  const c = ensureCache();
  const hasCoords =
    typeof lat === "number" &&
    typeof lon === "number" &&
    Number.isFinite(lat) &&
    Number.isFinite(lon);

  const ways: StreetWay[] = [];
  let selectedAtlasRaw: string | null = null;
  let bestAtlasDist = Infinity;

  for (const l of c.layers) {
    if (l.kind === "osm") {
      const layerWays = c.waysByLayer.get(l.id) || [];
      const inRange =
        !hasCoords ||
        !l.bbox ||
        (lat! >= l.bbox[0] - 2.0 &&
          lat! <= l.bbox[2] + 2.0 &&
          lon! >= l.bbox[1] - 2.0 &&
          lon! <= l.bbox[3] + 2.0);
      if (inRange && ways.length + layerWays.length <= 35_000) {
        for (const w of layerWays) ways.push(w);
      }
    } else if (l.kind === "atlas") {
      const raw = c.atlasRawByLayer.get(l.id);
      if (!raw) continue;
      if (hasCoords && l.bbox) {
        const cLat = 0.5 * (l.bbox[0] + l.bbox[2]);
        const cLon = 0.5 * (l.bbox[1] + l.bbox[3]);
        const dist = Math.hypot(lat! - cLat, lon! - cLon);
        if (dist <= 0.5 && dist < bestAtlasDist) {
          bestAtlasDist = dist;
          selectedAtlasRaw = raw;
        }
      } else if (!selectedAtlasRaw) {
        selectedAtlasRaw = raw;
      }
    }
  }

  // If user hadn't centered near a region yet and ways is still empty, serve first available street region up to 20k ways
  if (ways.length === 0) {
    for (const l of c.layers) {
      if (l.kind !== "osm") continue;
      const layerWays = c.waysByLayer.get(l.id) || [];
      if (ways.length + layerWays.length <= 20_000) {
        for (const w of layerWays) ways.push(w);
      }
    }
  }

  return {
    etag: c.etag,
    body: {
      ok: true,
      etag: c.etag,
      ways,
      atlas: selectedAtlasRaw ? JSON.parse(selectedAtlasRaw) : null,
      regions: c.layers.map((l) => ({
        id: l.id,
        kind: l.kind,
        name: l.name,
        bbox: l.bbox,
        feature_count: l.feature_count,
      })),
    },
  };
}
