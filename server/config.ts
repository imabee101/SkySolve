import { mkdirSync } from "node:fs";
import { join } from "node:path";

export function normalizeOriginUrl(raw: string): string {
  const u = new URL(raw.trim());
  if (u.protocol !== "https:" && u.protocol !== "http:") {
    throw new Error(`Invalid origin protocol in '${raw}'`);
  }
  return `${u.protocol}//${u.host}${u.pathname.replace(/\/+$/, "")}`;
}

export const DATA_DIR = process.env.SKYSOLVE_DATA_DIR || "var/skysolve";
export const AUTH_DIR = join(DATA_DIR, "auth");
export const CAPTURES_DIR = join(DATA_DIR, "captures");
export const MODELS_DIR = join(DATA_DIR, "models");
export const JOBS_DIR = join(DATA_DIR, "jobs");
export const LAYERS_DIR = join(DATA_DIR, "layers");
export const TILES_DIR = join(DATA_DIR, "tiles");

export const S3_ENDPOINT = process.env.S3_ENDPOINT
  ? normalizeOriginUrl(process.env.S3_ENDPOINT)
  : undefined;
export const S3_BUCKET = (process.env.S3_BUCKET || "skysolve-maps").trim();
export const S3_REGION = (process.env.S3_REGION || "us-east-1").trim();
export const S3_ACCESS_KEY_ID = process.env.S3_ACCESS_KEY_ID?.trim() || undefined;
export const S3_SECRET_ACCESS_KEY = process.env.S3_SECRET_ACCESS_KEY?.trim() || undefined;

export const TILE_L1_MAX_BYTES = Math.max(
  16 * 1024 * 1024,
  Number(process.env.TILE_L1_MAX_BYTES || 128 * 1024 * 1024),
);
export const TILE_L2_MAX_BYTES = Math.max(
  64 * 1024 * 1024,
  Number(process.env.TILE_L2_MAX_BYTES || 4 * 1024 * 1024 * 1024),
);
export const TILE_UPSTREAM_READTHROUGH =
  process.env.TILE_UPSTREAM_READTHROUGH !== "false";
export const PROTOMAPS_UPSTREAM_PLANET_URL =
  process.env.PROTOMAPS_UPSTREAM_PLANET_URL ||
  "https://build.protomaps.com/20261219.pmtiles";
export const MAPTERHORN_UPSTREAM_TILE_URL = (
  process.env.MAPTERHORN_UPSTREAM_TILE_URL || "https://tiles.mapterhorn.com"
).replace(/\/+$/, "");

export const PNT_BIN = process.env.SKYSOLVE_PNT_BIN || "target/release/skysolve_pnt";
export const TRAIN_BIN = process.env.SKYSOLVE_TRAIN_BIN || "target/release/train_pnt";
export const DEFAULT_MODEL_PATH = "data/perception.bin";

export const PUBLIC_ORIGIN = process.env.PUBLIC_ORIGIN
  ? normalizeOriginUrl(process.env.PUBLIC_ORIGIN)
  : undefined;
export const EXTERNAL_ISSUER_URL = process.env.OIDC_ISSUER_URL
  ? normalizeOriginUrl(process.env.OIDC_ISSUER_URL)
  : undefined;
export const OIDC_AUDIENCE = process.env.OIDC_AUDIENCE?.trim() || undefined;
export const DEFAULT_OIDC_CLIENT_ID = (process.env.OIDC_CLIENT_ID || "skysolve-ios").trim();
export const TRUST_PROXY = process.env.TRUST_PROXY === "true";

export const ALLOWED_CORS_ORIGINS = new Set<string>(
  (process.env.CORS_ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean),
);

export const BIND_PORT = process.env.PORT;
export const BIND_HOST = process.env.HOST;
export const TLS_CERT_PATH = process.env.CERT;
export const TLS_KEY_PATH = process.env.KEY;
export const UNIX_SOCKET_PATH = process.env.UNIX_SOCKET;

export function ensureDataDirectories(): void {
  for (const dir of [
    DATA_DIR,
    AUTH_DIR,
    CAPTURES_DIR,
    MODELS_DIR,
    JOBS_DIR,
    LAYERS_DIR,
    TILES_DIR,
  ]) {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
  }
}
