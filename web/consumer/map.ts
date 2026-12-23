import type * as GeoJSON from "geojson";
import * as maplibregl from "maplibre-gl";
import type { GeoJSONSource } from "maplibre-gl";
import {
  buildSkySolveStyle,
  landsToGeoJson,
  resolveRuntimeOrigin,
} from "./style";

export type LatLon = [number, number];

export interface StreetWay {
  nodes: LatLon[];
  name: string;
  type: string;
}

export interface PlaceSuggestion {
  name: string;
  subtitle: string;
  lat: number;
  lon: number;
  zoom: number;
  kind: "coordinates" | "street" | "city" | "airport" | "landmark";
}

const mapContainer = document.getElementById("map") as HTMLElement;
const lands: number[][][] = JSON.parse(
  document.getElementById("land")!.textContent || "[]",
);
const offlineEarthGeoJson = landsToGeoJson(lands);
const runtimeOrigin = resolveRuntimeOrigin();

if (runtimeOrigin) {
  maplibregl.setWorkerUrl(`${runtimeOrigin}/maplibre-worker.js`);
  maplibregl
    .setRTLTextPlugin(`${runtimeOrigin}/rtl-text.js`, true)
    .catch(() => {});
}

let center: LatLon = [20, 0];
let z = 1.65;
let fix: LatLon | null = null;
let coarse = false;
let sigmaM = 0;
let headingDeg: number | null = null;
let ways: StreetWay[] = [];
const panListeners: Array<(center: LatLon) => void> = [];

const majorPlaces: Array<[string, string, number, number, number]> = [
  ["Buenos Aires", "Argentina", -34.6037, -58.3816, 12],
  ["São Paulo", "Brazil", -23.5505, -46.6333, 11.5],
  ["Santiago", "Chile", -33.4489, -70.6693, 12],
  ["Montevideo", "Uruguay", -34.9011, -56.1645, 12.5],
  ["New York", "New York, US", 40.7128, -74.006, 12],
  ["San Francisco", "California, US", 37.7749, -122.4194, 12.5],
  ["Los Angeles", "California, US", 34.0522, -118.2437, 11.5],
  ["Chicago", "Illinois, US", 41.8781, -87.6298, 12],
  ["Seattle", "Washington, US", 47.6062, -122.3321, 12.5],
  ["Toronto", "Ontario, CA", 43.6532, -79.3832, 12],
  ["London", "United Kingdom", 51.5072, -0.1276, 12],
  ["Paris", "France", 48.8566, 2.3522, 12],
  ["Berlin", "Germany", 52.52, 13.405, 12],
  ["Zurich", "Switzerland", 47.3769, 8.5417, 13],
  ["Tokyo", "Japan", 35.6762, 139.6503, 11.5],
  ["Seoul", "South Korea", 37.5665, 126.978, 11.5],
  ["Singapore", "Singapore", 1.3521, 103.8198, 12],
  ["Sydney", "Australia", -33.8688, 151.2093, 12],
];

const clamp = (v: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, v));

function normalizeAscii(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function geodesicDestination(
  latDeg: number,
  lonDeg: number,
  bearingDeg: number,
  distMeters: number,
): [number, number] {
  const R = 6371008.8;
  const angDist = distMeters / R;
  const lat1 = (latDeg * Math.PI) / 180;
  const lon1 = (lonDeg * Math.PI) / 180;
  const brng = (bearingDeg * Math.PI) / 180;

  const sinLat1 = Math.sin(lat1);
  const cosLat1 = Math.cos(lat1);
  const sinD = Math.sin(angDist);
  const cosD = Math.cos(angDist);

  const sinLat2 = sinLat1 * cosD + cosLat1 * sinD * Math.cos(brng);
  const lat2 = Math.asin(clamp(sinLat2, -1, 1));
  const y = Math.sin(brng) * sinD * cosLat1;
  const x = cosD - sinLat1 * Math.sin(lat2);
  let lon2 = ((lon1 + Math.atan2(y, x)) * 180) / Math.PI;
  if (lon2 > 180) lon2 -= 360;
  if (lon2 < -180) lon2 += 360;
  return [lon2, (lat2 * 180) / Math.PI];
}

function buildWaysGeoJson(streetWays: StreetWay[]): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  for (const w of streetWays) {
    if (w.nodes.length < 2) continue;
    const coords = w.nodes.map(([lat, lon]) => [lon, lat]);
    const isPoly = ["building", "park", "water"].includes(w.type) && coords.length >= 3;
    if (isPoly) {
      const first = coords[0];
      const last = coords[coords.length - 1];
      const ring =
        first[0] === last[0] && first[1] === last[1]
          ? coords
          : [...coords, first];
      features.push({
        type: "Feature",
        properties: { name: w.name || undefined, featureType: w.type },
        geometry: { type: "Polygon", coordinates: [ring] },
      });
    } else {
      features.push({
        type: "Feature",
        properties: { name: w.name || undefined, featureType: w.type },
        geometry: { type: "LineString", coordinates: coords },
      });
    }
  }
  return { type: "FeatureCollection", features };
}

function buildFixGeoJson(): GeoJSON.FeatureCollection {
  if (!fix) {
    return { type: "FeatureCollection", features: [] };
  }
  const [lat, lon] = fix;
  const radiusM = clamp(
    sigmaM > 0 ? sigmaM : coarse ? 2500 : 28,
    12,
    450_000,
  );

  const ring: number[][] = [];
  const steps = 64;
  for (let i = 0; i <= steps; i++) {
    const brg = (i * 360) / steps;
    ring.push(geodesicDestination(lat, lon, brg, radiusM));
  }

  const features: GeoJSON.Feature[] = [
    {
      type: "Feature",
      properties: { role: "halo", coarse },
      geometry: { type: "Polygon", coordinates: [ring] },
    },
  ];

  if (headingDeg !== null && Number.isFinite(headingDeg)) {
    const coneDist = clamp(radiusM * 1.15, 35, 180_000);
    const coneRing: number[][] = [[lon, lat]];
    for (let a = -24; a <= 24; a += 4) {
      coneRing.push(geodesicDestination(lat, lon, headingDeg + a, coneDist));
    }
    coneRing.push([lon, lat]);
    features.push({
      type: "Feature",
      properties: { role: "cone", coarse },
      geometry: { type: "Polygon", coordinates: [coneRing] },
    });
  }

  features.push({
    type: "Feature",
    properties: { role: "dot", coarse },
    geometry: { type: "Point", coordinates: [lon, lat] },
  });

  return { type: "FeatureCollection", features };
}

function canCreateWebGL2(): boolean {
  try {
    const testCanvas = document.createElement("canvas");
    const gl = testCanvas.getContext("webgl2");
    return Boolean(gl);
  } catch {
    return false;
  }
}

const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");
let isDarkTheme = darkMedia.matches;
document.documentElement.dataset.theme = isDarkTheme ? "dark" : "light";

let glMap: maplibregl.Map | null = null;
let fallbackRedraw: (() => void) | null = null;

function syncNorthCompassNeedle(): void {
  const northBtn = document.getElementById("north");
  const svg = northBtn?.querySelector("svg") as SVGElement | null;
  if (!svg || !glMap) return;
  const bearing = glMap.getBearing();
  svg.style.transform = `rotate(${(-bearing).toFixed(1)}deg)`;
}

function pushOverlaySources(): void {
  if (!glMap) {
    fallbackRedraw?.();
    return;
  }
  const osmSrc = glMap.getSource("skysolve-osm") as GeoJSONSource | undefined;
  if (osmSrc) {
    osmSrc.setData(buildWaysGeoJson(ways));
  }
  const fixSrc = glMap.getSource("skysolve-fix") as GeoJSONSource | undefined;
  if (fixSrc) {
    fixSrc.setData(buildFixGeoJson());
  }
}

function initFallback2dCanvas(): void {
  const canvas = document.createElement("canvas");
  canvas.style.width = "100%";
  canvas.style.height = "100%";
  canvas.style.display = "block";
  mapContainer.replaceChildren(canvas);
  const ctx = canvas.getContext("2d")!;

  const merc = (lat: number) =>
    (Math.asinh(Math.tan((clamp(lat, -85, 85) * Math.PI) / 180)) * 180) /
    Math.PI;
  const scale = () =>
    Math.max(innerWidth / 360, innerHeight / 306) * 2 ** (z - 1);
  const xy = ([lat, lon]: LatLon): LatLon => [
    innerWidth * 0.5 + (lon - center[1]) * scale(),
    innerHeight * 0.5 + (merc(center[0]) - merc(lat)) * scale(),
  ];

  fallbackRedraw = () => {
    const d = Math.min(2, devicePixelRatio || 1);
    canvas.width = innerWidth * d;
    canvas.height = innerHeight * d;
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.fillStyle = isDarkTheme ? "#0d1826" : "#9cc8e4";
    ctx.fillRect(0, 0, innerWidth, innerHeight);
    ctx.fillStyle = isDarkTheme ? "#17202b" : "#f3f1ec";
    ctx.strokeStyle = isDarkTheme ? "#2a3b50" : "#8fb3c9";
    ctx.lineWidth = 0.85;
    for (const ring of lands) {
      ctx.beginPath();
      ring.forEach(([lon, lat], i) => {
        const [px, py] = xy([lat, lon]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    if (fix) {
      const [fx, fy] = xy(fix);
      ctx.fillStyle = coarse ? "#f29900" : "#1a73e8";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(fx, fy, 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  };
  window.addEventListener("resize", () => fallbackRedraw?.());
  fallbackRedraw();
}

if (canCreateWebGL2()) {
  try {
    glMap = new maplibregl.Map({
      container: mapContainer,
      center: [center[1], center[0]],
      zoom: z,
      maxPitch: 72,
      renderWorldCopies: true,
      attributionControl: false,
      localIdeographFontFamily:
        "'Noto Sans CJK SC', 'PingFang SC', 'Hiragino Sans', 'Apple SD Gothic Neo', 'Microsoft YaHei', sans-serif",
      style: buildSkySolveStyle({
        origin: runtimeOrigin,
        isDark: isDarkTheme,
        offlineEarthGeoJson,
        osmOverlayGeoJson: buildWaysGeoJson(ways),
        fixGeoJson: buildFixGeoJson(),
      }),
    });

    glMap.addControl(
      new maplibregl.AttributionControl({ compact: true }),
      "bottom-right",
    );
    glMap.addControl(
      new maplibregl.ScaleControl({ maxWidth: 110, unit: "metric" }),
      "bottom-right",
    );

    glMap.on("style.load", () => {
      pushOverlaySources();
    });

    glMap.on("move", () => {
      if (!glMap) return;
      const c = glMap.getCenter();
      center = [clamp(c.lat, -85, 85), ((c.lng + 540) % 360) - 180];
      z = glMap.getZoom();
      syncNorthCompassNeedle();
    });

    glMap.on("moveend", () => {
      for (const cb of panListeners) cb(center);
    });
  } catch {
    glMap = null;
    initFallback2dCanvas();
  }
} else {
  initFallback2dCanvas();
}

darkMedia.addEventListener("change", (ev) => {
  isDarkTheme = ev.matches;
  document.documentElement.dataset.theme = isDarkTheme ? "dark" : "light";
  if (glMap) {
    glMap.setStyle(
      buildSkySolveStyle({
        origin: runtimeOrigin,
        isDark: isDarkTheme,
        offlineEarthGeoJson,
        osmOverlayGeoJson: buildWaysGeoJson(ways),
        fixGeoJson: buildFixGeoJson(),
      }),
    );
  } else {
    fallbackRedraw?.();
  }
});

export function getMapCenter(): LatLon {
  return center;
}

export function onMapMoved(cb: (center: LatLon) => void): void {
  panListeners.push(cb);
}

export function setStreetWays(nextWays: StreetWay[]): void {
  ways = nextWays;
  pushOverlaySources();
}

export function flyTo(lat: number, lon: number, targetZoom?: number): void {
  center = [clamp(lat, -84, 84), clamp(lon, -180, 180)];
  if (typeof targetZoom === "number") {
    z = clamp(targetZoom, 1, 20.5);
  }
  if (glMap) {
    const desiredPitch = z >= 15.6 ? Math.max(glMap.getPitch(), 36) : glMap.getPitch();
    glMap.flyTo({
      center: [center[1], center[0]],
      zoom: z,
      pitch: desiredPitch,
      duration: 1100,
      essential: true,
    });
  } else {
    fallbackRedraw?.();
  }
}

function localPlaceSearch(rawQuery: string, limit = 6): PlaceSuggestion[] {
  const q = rawQuery.trim();
  if (!q) return [];
  const results: PlaceSuggestion[] = [];

  const m = q.match(/^\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (m) {
    const lat = Number(m[1]);
    const lon = Number(m[2]);
    if (Math.abs(lat) <= 85 && Math.abs(lon) <= 180) {
      results.push({
        name: `${lat.toFixed(5)}°, ${lon.toFixed(5)}°`,
        subtitle: "Coordinates",
        lat,
        lon,
        zoom: 15,
        kind: "coordinates",
      });
    }
  }

  const normQ = normalizeAscii(q);
  for (const w of ways) {
    if (w.name && normalizeAscii(w.name).includes(normQ) && w.nodes.length > 0) {
      const mid = w.nodes[Math.floor(w.nodes.length / 2)];
      results.push({
        name: w.name,
        subtitle: "Street",
        lat: mid[0],
        lon: mid[1],
        zoom: 16.5,
        kind: "street",
      });
      if (results.length >= limit) return results;
    }
  }

  for (const [name, sub, lat, lon, zoom] of majorPlaces) {
    const nName = normalizeAscii(name);
    if (nName.includes(normQ) || normQ.includes(nName)) {
      results.push({
        name,
        subtitle: sub,
        lat,
        lon,
        zoom,
        kind: "city",
      });
      if (results.length >= limit) return results;
    }
  }
  return results;
}

export async function queryPlaceSuggestions(
  rawQuery: string,
  signal?: AbortSignal,
): Promise<PlaceSuggestion[]> {
  const q = rawQuery.trim();
  if (!q) return [];
  const localHits = localPlaceSearch(q, 6);
  if (!runtimeOrigin) return localHits;

  try {
    const [lat, lon] = center;
    const url = `${runtimeOrigin}/api/public/geocode?q=${encodeURIComponent(
      q,
    )}&lat=${lat.toFixed(3)}&lon=${lon.toFixed(3)}&limit=7`;
    const res = await fetch(url, { credentials: "same-origin", signal });
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data?.results) && data.results.length > 0) {
        return data.results as PlaceSuggestion[];
      }
    }
  } catch {}
  return localHits;
}

export function searchAndJump(rawQuery: string): boolean {
  const local = localPlaceSearch(rawQuery, 1);
  if (local.length > 0) {
    flyTo(local[0].lat, local[0].lon, local[0].zoom);
    return true;
  }
  if (runtimeOrigin && rawQuery.trim()) {
    queryPlaceSuggestions(rawQuery).then((hits) => {
      if (hits.length > 0) {
        flyTo(hits[0].lat, hits[0].lon, hits[0].zoom);
        for (const cb of panListeners) cb([hits[0].lat, hits[0].lon]);
      }
    });
    return true;
  }
  return false;
}

let lastReverseCoord: LatLon | null = null;
let lastReverseLabel = "";

export async function fetchReversePlaceContext(
  lat: number,
  lon: number,
): Promise<string> {
  if (
    lastReverseCoord &&
    Math.hypot(lat - lastReverseCoord[0], lon - lastReverseCoord[1]) < 0.0015
  ) {
    return lastReverseLabel;
  }
  lastReverseCoord = [lat, lon];
  if (runtimeOrigin) {
    try {
      const res = await fetch(
        `${runtimeOrigin}/api/public/geocode/reverse?lat=${lat.toFixed(
          5,
        )}&lon=${lon.toFixed(5)}`,
        { credentials: "same-origin" },
      );
      if (res.ok) {
        const data = await res.json();
        if (typeof data?.label === "string") {
          lastReverseLabel = data.label;
          return lastReverseLabel;
        }
      }
    } catch {}
  }
  return lastReverseLabel;
}

export function redraw(): void {
  pushOverlaySources();
}

export function setFix(
  p: LatLon | null,
  rough = false,
  stdMeters = 0,
  heading: number | null = null,
  recenter = true,
): void {
  fix = p;
  coarse = rough;
  sigmaM = stdMeters;
  headingDeg = heading;
  pushOverlaySources();

  if (p && recenter) {
    let nextZoom = 16.8;
    if (stdMeters > 25000) nextZoom = 6;
    else if (stdMeters > 2500) nextZoom = 10.5;
    else if (stdMeters > 250) nextZoom = 13.5;
    else if (rough) nextZoom = 8.5;
    flyTo(p[0], p[1], nextZoom);
  }
}

function zoomBy(delta: number): void {
  if (glMap) {
    const next = clamp(glMap.getZoom() + delta, 1, 20.5);
    glMap.easeTo({ zoom: next, duration: 240 });
  } else {
    z = clamp(z + delta, 1, 20.5);
    fallbackRedraw?.();
  }
}

const onClick = (id: string, fn: () => void) =>
  document.getElementById(id)?.addEventListener("click", fn);

onClick("plus", () => zoomBy(1));
onClick("minus", () => zoomBy(-1));
onClick("north", () => {
  if (glMap) {
    const rotatedOrTilted =
      Math.abs(glMap.getBearing()) > 1.5 || glMap.getPitch() > 2;
    if (rotatedOrTilted) {
      glMap.easeTo({ bearing: 0, pitch: 0, duration: 420 });
    } else {
      center = [20, 0];
      z = 1.65;
      glMap.flyTo({
        center: [0, 20],
        zoom: 1.65,
        bearing: 0,
        pitch: 0,
        duration: 950,
      });
    }
  } else {
    center = [20, 0];
    z = 1.65;
    fallbackRedraw?.();
  }
});
onClick("follow", () => {
  if (fix) setFix(fix, coarse, sigmaM, headingDeg, true);
  else document.getElementById("openVisorBtn")?.click();
});
