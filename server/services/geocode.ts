import { Database } from "bun:sqlite";
import { existsSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { TILES_DIR } from "../config";
import { atomicWriteBytes } from "../http/response";
import { getPublicCoveragePayload } from "./layers";
import { resolveS3Config, s3GetObjectBytes } from "./s3";

export interface GeocodeResult {
  name: string;
  subtitle: string;
  lat: number;
  lon: number;
  zoom: number;
  kind: "coordinates" | "street" | "city" | "airport" | "landmark";
}

export interface ReverseGeocodeResult {
  ok: true;
  label: string;
  street: string | null;
  city: string | null;
  country: string | null;
  distance_m: number | null;
}

const FALLBACK_PLACES: Array<{
  name: string;
  subtitle: string;
  country: string;
  lat: number;
  lon: number;
  pop: number;
  zoom: number;
}> = [
  { name: "Buenos Aires", subtitle: "Argentina", country: "AR", lat: -34.6037, lon: -58.3816, pop: 15154000, zoom: 12 },
  { name: "São Paulo", subtitle: "Brazil", country: "BR", lat: -23.5505, lon: -46.6333, pop: 22043000, zoom: 11.5 },
  { name: "Rio de Janeiro", subtitle: "Brazil", country: "BR", lat: -22.9068, lon: -43.1729, pop: 13458000, zoom: 12 },
  { name: "Santiago", subtitle: "Chile", country: "CL", lat: -33.4489, lon: -70.6693, pop: 6811000, zoom: 12 },
  { name: "Montevideo", subtitle: "Uruguay", country: "UY", lat: -34.9011, lon: -56.1645, pop: 1750000, zoom: 12.5 },
  { name: "Lima", subtitle: "Peru", country: "PE", lat: -12.0464, lon: -77.0428, pop: 10719000, zoom: 12 },
  { name: "Bogotá", subtitle: "Colombia", country: "CO", lat: 4.711, lon: -74.0721, pop: 10978000, zoom: 12 },
  { name: "Mexico City", subtitle: "Mexico", country: "MX", lat: 19.4326, lon: -99.1332, pop: 21804000, zoom: 11.5 },
  { name: "New York", subtitle: "New York, US", country: "US", lat: 40.7128, lon: -74.006, pop: 18823000, zoom: 12 },
  { name: "San Francisco", subtitle: "California, US", country: "US", lat: 37.7749, lon: -122.4194, pop: 3318000, zoom: 12.5 },
  { name: "Los Angeles", subtitle: "California, US", country: "US", lat: 34.0522, lon: -118.2437, pop: 12458000, zoom: 11.5 },
  { name: "Chicago", subtitle: "Illinois, US", country: "US", lat: 41.8781, lon: -87.6298, pop: 8865000, zoom: 12 },
  { name: "Seattle", subtitle: "Washington, US", country: "US", lat: 47.6062, lon: -122.3321, pop: 3433000, zoom: 12.5 },
  { name: "Miami", subtitle: "Florida, US", country: "US", lat: 25.7617, lon: -80.1918, pop: 6166000, zoom: 12 },
  { name: "Toronto", subtitle: "Ontario, CA", country: "CA", lat: 43.6532, lon: -79.3832, pop: 6202000, zoom: 12 },
  { name: "Vancouver", subtitle: "British Columbia, CA", country: "CA", lat: 49.2827, lon: -123.1207, pop: 2632000, zoom: 12.5 },
  { name: "London", subtitle: "United Kingdom", country: "GB", lat: 51.5072, lon: -0.1276, pop: 9304000, zoom: 12 },
  { name: "Paris", subtitle: "France", country: "FR", lat: 48.8566, lon: 2.3522, pop: 11017000, zoom: 12 },
  { name: "Berlin", subtitle: "Germany", country: "DE", lat: 52.52, lon: 13.405, pop: 3645000, zoom: 12 },
  { name: "Madrid", subtitle: "Spain", country: "ES", lat: 40.4168, lon: -3.7038, pop: 6642000, zoom: 12 },
  { name: "Rome", subtitle: "Italy", country: "IT", lat: 41.9028, lon: 12.4964, pop: 4257000, zoom: 12 },
  { name: "Zurich", subtitle: "Switzerland", country: "CH", lat: 47.3769, lon: 8.5417, pop: 1402000, zoom: 13 },
  { name: "Amsterdam", subtitle: "Netherlands", country: "NL", lat: 52.3676, lon: 4.9041, pop: 1149000, zoom: 12.5 },
  { name: "Stockholm", subtitle: "Sweden", country: "SE", lat: 59.3293, lon: 18.0686, pop: 1633000, zoom: 12.5 },
  { name: "Istanbul", subtitle: "Türkiye", country: "TR", lat: 41.0082, lon: 28.9784, pop: 15462000, zoom: 11.5 },
  { name: "Cairo", subtitle: "Egypt", country: "EG", lat: 30.0444, lon: 31.2357, pop: 20901000, zoom: 11.5 },
  { name: "Dubai", subtitle: "United Arab Emirates", country: "AE", lat: 25.2048, lon: 55.2708, pop: 3331000, zoom: 12 },
  { name: "Tel Aviv", subtitle: "Israel", country: "IL", lat: 32.0853, lon: 34.7818, pop: 4181000, zoom: 12.5 },
  { name: "Nairobi", subtitle: "Kenya", country: "KE", lat: -1.2921, lon: 36.8219, pop: 4735000, zoom: 12 },
  { name: "Cape Town", subtitle: "South Africa", country: "ZA", lat: -33.9249, lon: 18.4241, pop: 4618000, zoom: 12 },
  { name: "Mumbai", subtitle: "India", country: "IN", lat: 19.076, lon: 72.8777, pop: 20411000, zoom: 11.5 },
  { name: "Bengaluru", subtitle: "India", country: "IN", lat: 12.9716, lon: 77.5946, pop: 12327000, zoom: 12 },
  { name: "Singapore", subtitle: "Singapore", country: "SG", lat: 1.3521, lon: 103.8198, pop: 5686000, zoom: 12 },
  { name: "Bangkok", subtitle: "Thailand", country: "TH", lat: 13.7563, lon: 100.5018, pop: 10539000, zoom: 11.5 },
  { name: "Hong Kong", subtitle: "Hong Kong", country: "HK", lat: 22.3193, lon: 114.1694, pop: 7482000, zoom: 12 },
  { name: "Taipei", subtitle: "Taiwan", country: "TW", lat: 25.033, lon: 121.5654, pop: 2646000, zoom: 12.5 },
  { name: "Seoul", subtitle: "South Korea", country: "KR", lat: 37.5665, lon: 126.978, pop: 9963000, zoom: 11.5 },
  { name: "Tokyo", subtitle: "Japan", country: "JP", lat: 35.6762, lon: 139.6503, pop: 37393000, zoom: 11.5 },
  { name: "Osaka", subtitle: "Japan", country: "JP", lat: 34.6937, lon: 135.5023, pop: 19165000, zoom: 12 },
  { name: "Beijing", subtitle: "China", country: "CN", lat: 39.9042, lon: 116.4074, pop: 20463000, zoom: 11.5 },
  { name: "Shanghai", subtitle: "China", country: "CN", lat: 31.2304, lon: 121.4737, pop: 27058000, zoom: 11.5 },
  { name: "Sydney", subtitle: "Australia", country: "AU", lat: -33.8688, lon: 151.2093, pop: 5312000, zoom: 12 },
  { name: "Melbourne", subtitle: "Australia", country: "AU", lat: -37.8136, lon: 144.9631, pop: 5078000, zoom: 12 },
  { name: "Auckland", subtitle: "New Zealand", country: "NZ", lat: -36.8509, lon: 174.7645, pop: 1657000, zoom: 12.5 },
];

const PLACES_DB_PATH = join(TILES_DIR, "places.sqlite");
let placesDb: Database | null = null;
let placesCountCached: number | null = null;
let s3HydrateStarted = false;

function haversineMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371008.8;
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

function normalizeAscii(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function ensurePlacesDb(): Database | null {
  if (placesDb) return placesDb;
  if (existsSync(PLACES_DB_PATH)) {
    try {
      const db = new Database(PLACES_DB_PATH, { readonly: true });
      const row = db.query("SELECT COUNT(*) as c FROM places").get() as { c: number } | null;
      placesCountCached = Number(row?.c || 0);
      placesDb = db;
      return db;
    } catch {}
  }

  // Lazy background hydration from NUC RustFS S3 (`s3://skysolve-maps/gazetteer/places.sqlite`)
  if (!s3HydrateStarted) {
    const cfg = resolveS3Config();
    if (cfg) {
      s3HydrateStarted = true;
      s3GetObjectBytes("gazetteer/places.sqlite", cfg)
        .then((obj) => {
          if (obj && obj.bytes.byteLength > 4096) {
            mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
            atomicWriteBytes(PLACES_DB_PATH, obj.bytes, 0o600);
            placesDb = null;
          }
        })
        .catch(() => {
          s3HydrateStarted = false;
        });
    }
  }
  return null;
}

export function reloadGazetteerDb(): void {
  if (placesDb) {
    try {
      placesDb.close();
    } catch {}
    placesDb = null;
    placesCountCached = null;
  }
  ensurePlacesDb();
}

export function getGazetteerStats(): {
  sqlite_ready: boolean;
  indexed_places: number;
} {
  const db = ensurePlacesDb();
  return {
    sqlite_ready: Boolean(db),
    indexed_places: db ? placesCountCached || 0 : FALLBACK_PLACES.length,
  };
}

function zoomForPopulation(pop: number, featureCode: string): number {
  if (featureCode === "AIRP") return 14.5;
  if (pop >= 5_000_000) return 11.2;
  if (pop >= 1_000_000) return 12.0;
  if (pop >= 150_000) return 12.8;
  if (pop >= 25_000) return 13.6;
  return 14.2;
}

export function searchGazetteer(
  rawQuery: string,
  biasLat?: number | null,
  biasLon?: number | null,
  limit = 8,
): GeocodeResult[] {
  const q = rawQuery.trim();
  if (!q) return [];
  const cap = Math.max(1, Math.min(15, limit));
  const out: GeocodeResult[] = [];

  // 1. Direct WGS-84 coordinate pair ("37.7749, -122.4194")
  const coordMatch = q.match(
    /^\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*$/,
  );
  if (coordMatch) {
    const lat = Number(coordMatch[1]);
    const lon = Number(coordMatch[2]);
    if (Math.abs(lat) <= 85 && Math.abs(lon) <= 180) {
      out.push({
        name: `${lat.toFixed(5)}°, ${lon.toFixed(5)}°`,
        subtitle: "WGS-84 Coordinates",
        lat,
        lon,
        zoom: 15,
        kind: "coordinates",
      });
    }
  }

  const normQ = normalizeAscii(q);
  const hasBias =
    typeof biasLat === "number" &&
    typeof biasLon === "number" &&
    Number.isFinite(biasLat) &&
    Number.isFinite(biasLon);

  // 2. Match Admin-published regional `.osm` streets & facilities
  const cov = getPublicCoveragePayload(biasLat ?? null, biasLon ?? null);
  const seenStreets = new Set<string>();
  for (const w of cov.body.ways) {
    if (!w.name || w.nodes.length === 0) continue;
    const normName = normalizeAscii(w.name);
    if (!normName.includes(normQ)) continue;
    const dedupeKey = `${normName}:${Math.round(w.nodes[0][0] * 100)}:${Math.round(w.nodes[0][1] * 100)}`;
    if (seenStreets.has(dedupeKey)) continue;
    seenStreets.add(dedupeKey);
    const mid = w.nodes[Math.floor(w.nodes.length / 2)];
    out.push({
      name: w.name,
      subtitle: w.type === "building" || w.type === "park" ? "Landmark" : "Street",
      lat: mid[0],
      lon: mid[1],
      zoom: 16.5,
      kind: w.type === "building" || w.type === "park" ? "landmark" : "street",
    });
    if (out.length >= cap) return out;
  }

  // 3. Query SQLite FTS5 global gazetteer (`places.sqlite`, 160,000+ cities/airports)
  const db = ensurePlacesDb();
  if (db) {
    const tokens = normQ
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 5);
    if (tokens.length > 0) {
      const ftsExpr = tokens.map((t) => `"${t}"*`).join(" AND ");
      try {
        const rows = db
          .query(
            `SELECT p.name, p.admin1, p.country_code, p.lat, p.lon, p.population, p.feature_code,
                    bm25(places_fts, 10.0, 10.0, 0.35, 1.0) as rank
             FROM places_fts
             JOIN places p ON p.rowid = places_fts.rowid
             WHERE places_fts MATCH ?1
             ORDER BY p.population DESC
             LIMIT 120`,
          )
          .all(ftsExpr) as Array<{
          name: string;
          admin1: string;
          country_code: string;
          lat: number;
          lon: number;
          population: number;
          feature_code: string;
          rank: number;
        }>;

        const scored = rows.map((r) => {
          const normName = normalizeAscii(r.name);
          const exactPrefix = normName.startsWith(normQ) ? 14 : 0;
          const exactMatch = normName === normQ ? 26 : 0;
          const popScore = Math.log10(Math.max(100, r.population || 1000)) * 8.5;
          let proxScore = 0;
          if (hasBias) {
            const distKm = haversineMeters(biasLat!, biasLon!, r.lat, r.lon) / 1000;
            proxScore = Math.max(0, 10 - Math.log10(Math.max(10, distKm)) * 3.0);
          }
          const bm25Clamped = Math.min(25, Math.max(0, -r.rank * 0.25));
          const score = bm25Clamped + exactPrefix + exactMatch + popScore + proxScore;
          return { r, score };
        });

        scored.sort((a, b) => b.score - a.score);
        for (const { r } of scored) {
          if (out.length >= cap) break;
          const subtitle = [r.admin1, r.country_code].filter(Boolean).join(", ");
          out.push({
            name: r.name,
            subtitle: subtitle || r.country_code,
            lat: r.lat,
            lon: r.lon,
            zoom: zoomForPopulation(r.population, r.feature_code),
            kind: r.feature_code === "AIRP" ? "airport" : "city",
          });
        }
        if (out.length > 0) return out;
      } catch {}
    }
  }

  // 4. Built-in fallback cities (guarantees deterministic behavior in unseeded CI sandboxes)
  const fallbackMatches = FALLBACK_PLACES.filter(
    (p) =>
      normalizeAscii(p.name).includes(normQ) ||
      normalizeAscii(p.subtitle).includes(normQ),
  );
  fallbackMatches.sort((a, b) => b.pop - a.pop);
  for (const p of fallbackMatches) {
    if (out.length >= cap) break;
    out.push({
      name: p.name,
      subtitle: p.subtitle,
      lat: p.lat,
      lon: p.lon,
      zoom: p.zoom,
      kind: "city",
    });
  }
  return out;
}

export function reverseGeocode(lat: number, lon: number): ReverseGeocodeResult {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    return { ok: true, label: "", street: null, city: null, country: null, distance_m: null };
  }

  // 1. Closest synced street / facility way within 220 meters
  let bestStreet: string | null = null;
  let bestStreetDist = 220;
  const cov = getPublicCoveragePayload(lat, lon);
  for (const w of cov.body.ways) {
    if (!w.name) continue;
    for (const [nLat, nLon] of w.nodes) {
      if (Math.abs(nLat - lat) > 0.004 || Math.abs(nLon - lon) > 0.004) continue;
      const d = haversineMeters(lat, lon, nLat, nLon);
      if (d < bestStreetDist) {
        bestStreetDist = d;
        bestStreet = w.name;
      }
    }
  }

  // 2. Nearest populated city from `places.sqlite` spatial integer grid (`lat_bucket`, `lon_bucket`)
  let bestCity: string | null = null;
  let bestCountry: string | null = null;
  let bestCityDist = Infinity;

  const db = ensurePlacesDb();
  if (db) {
    const latB = Math.round(lat);
    const lonB = Math.round(lon);
    try {
      const candidates = db
        .query(
          `SELECT name, admin1, country_code, lat, lon, population
           FROM places
           WHERE lat_bucket BETWEEN ?1 AND ?2
             AND lon_bucket BETWEEN ?3 AND ?4`,
        )
        .all(latB - 2, latB + 2, lonB - 2, lonB + 2) as Array<{
        name: string;
        admin1: string;
        country_code: string;
        lat: number;
        lon: number;
        population: number;
      }>;

      for (const c of candidates) {
        const d = haversineMeters(lat, lon, c.lat, c.lon);
        // Weight slightly toward major cities when directly inside metro envelope
        const effectiveDist = d / (1 + Math.min(0.6, Math.log10(Math.max(1000, c.population)) * 0.06));
        if (effectiveDist < bestCityDist && d < 180_000) {
          bestCityDist = effectiveDist;
          bestCity = c.name;
          bestCountry = c.country_code;
        }
      }
    } catch {}
  }

  if (!bestCity) {
    for (const p of FALLBACK_PLACES) {
      const d = haversineMeters(lat, lon, p.lat, p.lon);
      if (d < bestCityDist && d < 180_000) {
        bestCityDist = d;
        bestCity = p.name;
        bestCountry = p.country;
      }
    }
  }

  const parts: string[] = [];
  if (bestStreet) parts.push(bestStreet);
  if (bestCity) {
    parts.push(bestCountry ? `${bestCity}, ${bestCountry}` : bestCity);
  }
  return {
    ok: true,
    label: parts.join(" · "),
    street: bestStreet,
    city: bestCity,
    country: bestCountry,
    distance_m: Number.isFinite(bestCityDist) ? Math.round(bestCityDist) : null,
  };
}
