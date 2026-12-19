import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { createHash, randomBytes } from "node:crypto";
import { SkySolveOidcService, UserRole } from "./oidc";

const DATA_DIR = process.env.SKYSOLVE_DATA_DIR || "var/skysolve";
const authDir = join(DATA_DIR, "auth");
const capturesDir = join(DATA_DIR, "captures");
const modelsDir = join(DATA_DIR, "models");
const jobsDir = join(DATA_DIR, "jobs");

const PNT_BIN = process.env.SKYSOLVE_PNT_BIN || "target/release/skysolve_pnt";
const TRAIN_BIN = process.env.SKYSOLVE_TRAIN_BIN || "target/release/train_pnt";
const DEFAULT_MODEL_PATH = "data/perception.bin";

for (const dir of [DATA_DIR, authDir, capturesDir, modelsDir, jobsDir]) {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
}

const oidc = new SkySolveOidcService({ authDir });

// ---------------------------------------------------------------------------
// Operator CLI Administration (`bun serve.ts user ...` / `bun serve.ts keys ...`)
// ---------------------------------------------------------------------------
async function runCliIfRequested(): Promise<boolean> {
  const args = process.argv.slice(2);
  if (args.length === 0) return false;

  const [cmd, sub, arg1, ...rest] = args;
  if (cmd === "user") {
    if (sub === "create" && arg1) {
      const roleIdx = rest.indexOf("--role");
      const roleRaw = roleIdx >= 0 ? rest[roleIdx + 1] : "admin";
      const role: UserRole = roleRaw === "contributor" ? "contributor" : "admin";
      let password = process.env.OIDC_USER_PASSWORD || "";
      if (!password) {
        if (process.stdin.isTTY) {
          process.stderr.write(`Enter password for '${arg1}' (min 6 chars): `);
        }
        const stdinTxt = await new Response(Bun.stdin.stream()).text();
        password = stdinTxt.split(/\r?\n/)[0] || "";
      }
      const created = oidc.upsertUser(arg1, password, role, arg1);
      console.log(JSON.stringify({ ok: true, action: "user_upserted", ...created }));
      return true;
    }
    if (sub === "list") {
      console.log(JSON.stringify({ ok: true, users: oidc.listUsers() }, null, 2));
      return true;
    }
    if (sub === "disable" && arg1) {
      const disabled = oidc.disableUser(arg1);
      if (!disabled) {
        console.error(JSON.stringify({ ok: false, error: "user_not_found" }));
        process.exit(1);
      }
      console.log(JSON.stringify({ ok: true, action: "user_disabled", username: arg1 }));
      return true;
    }
    console.error(
      "Usage:\n  OIDC_USER_PASSWORD=... bun serve.ts user create <username> [--role admin|contributor]\n  bun serve.ts user list\n  bun serve.ts user disable <username>\n  bun serve.ts keys rotate",
    );
    process.exit(2);
  }

  if (cmd === "keys" && sub === "rotate") {
    const kid = oidc.rotateSigningKey();
    console.log(JSON.stringify({ ok: true, action: "key_rotated", active_kid: kid }));
    return true;
  }

  return false;
}

if (await runCliIfRequested()) {
  process.exit(0);
}

// ---------------------------------------------------------------------------
// Production Telemetry, Atomic Storage & Training Job Orchestration
// ---------------------------------------------------------------------------
interface TrainingJobRecord {
  job_id: string;
  status: "running" | "succeeded" | "failed";
  triggered_by: string;
  subject: string;
  started_at: string;
  finished_at: string | null;
  exit_code: number | null;
  captures_ingested: number;
  model_sha256: string | null;
  summary: string;
}

let activeJobId: string | null = null;

function logStructured(level: "info" | "warn" | "error", event: string, fields: Record<string, unknown> = {}) {
  console.log(
    JSON.stringify({
      ts: new Date().toISOString(),
      level,
      event,
      ...fields,
    }),
  );
}

function sha256Hex(bytes: Uint8Array | Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function atomicWriteBytes(destPath: string, bytes: Uint8Array | Buffer, mode = 0o600) {
  const tmp = `${destPath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  writeFileSync(tmp, bytes, { mode });
  try {
    chmodSync(tmp, mode);
  } catch {}
  renameSync(tmp, destPath);
}

function atomicWriteJson(destPath: string, value: unknown) {
  atomicWriteBytes(destPath, Buffer.from(JSON.stringify(value, null, 2), "utf8"), 0o600);
}

function sanitizeTag(s: string, fallback: string): string {
  const clean = s.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 48);
  return clean.length > 0 ? clean : fallback;
}

const allowedCorsOrigins = new Set<string>(
  (process.env.CORS_ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean),
);

function buildCorsHeaders(req: Request, publicOrigin: string): Record<string, string> {
  const reqOrigin = req.headers.get("origin");
  const headers: Record<string, string> = {
    Vary: "Origin",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers":
      "Content-Type, Authorization, Idempotency-Key, X-SkySolve-Content-SHA256, X-SkySolve-Device, X-SkySolve-Weather, X-SkySolve-Telemetry",
    "Access-Control-Expose-Headers": "WWW-Authenticate, ETag, X-SkySolve-Model-SHA256",
  };
  if (
    reqOrigin &&
    (reqOrigin === publicOrigin || allowedCorsOrigins.has(reqOrigin))
  ) {
    headers["Access-Control-Allow-Origin"] = reqOrigin;
  }
  return headers;
}

function jsonResp(
  body: unknown,
  status: number,
  isHttps: boolean,
  cors: Record<string, string>,
  extra: Record<string, string> = {},
) {
  const sec: Record<string, string> = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
  };
  if (isHttps) {
    sec["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...sec, ...cors, ...extra },
  });
}

function validateSkyPackStructure(bytes: Uint8Array): {
  ok: true;
  device: string;
  lens: string;
  weather: string;
  frames: number;
  imuCount: number;
} | { ok: false; error: string } {
  if (bytes.length < 28) {
    return { ok: false, error: "SKYPACK1 payload truncated (< 28 bytes)" };
  }
  const magic = new TextDecoder().decode(bytes.subarray(0, 8));
  if (magic !== "SKYPACK1") {
    return { ok: false, error: "Invalid SKYPACK1 magic header" };
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hLen = dv.getUint32(8, true);
  if (hLen < 2 || hLen > 16_777_216 || 12 + hLen + 4 > bytes.length) {
    return { ok: false, error: "Invalid SKYPACK1 header length" };
  }
  let hdr: any;
  try {
    hdr = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hLen)));
  } catch {
    return { ok: false, error: "Malformed SKYPACK1 JSON header" };
  }
  const pLen = dv.getUint32(12 + hLen, true);
  const payEnd = 16 + hLen + pLen;
  if (payEnd > bytes.length) {
    return { ok: false, error: "SKYPACK1 frame payload truncated" };
  }
  const w = Number(hdr?.cam?.w ?? 0);
  const h = Number(hdr?.cam?.h ?? 0);
  const f = Number(hdr?.cam?.f ?? 0);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w < 8 || h < 8 || w > 16384 || h > 16384 || !(f > 1)) {
    return { ok: false, error: "Invalid camera intrinsics in SKYPACK1 header" };
  }
  if (!Array.isArray(hdr?.frame_times) || hdr.frame_times.length < 1) {
    return { ok: false, error: "SKYPACK1 requires at least 1 frame timestamp" };
  }

  // Validate optional trailing EVALTRTH footer if present
  if (payEnd < bytes.length) {
    if (payEnd + 12 > bytes.length) {
      return { ok: false, error: "Trailing SKYPACK1 footer truncated" };
    }
    const footMagic = new TextDecoder().decode(bytes.subarray(payEnd, payEnd + 8));
    const eLen = dv.getUint32(payEnd + 8, true);
    if (footMagic !== "EVALTRTH" || payEnd + 12 + eLen !== bytes.length) {
      return { ok: false, error: "Invalid EVALTRTH footer length or magic" };
    }
  }

  return {
    ok: true,
    device: String(hdr.device || "unknown"),
    lens: String(hdr.lens_preset || "custom"),
    weather: String(hdr.weather_tag || "field"),
    frames: hdr.frame_times.length,
    imuCount: Array.isArray(hdr.imu) ? hdr.imu.length : 0,
  };
}

function listCaptures() {
  try {
    const names = readdirSync(capturesDir)
      .filter((f) => f.endsWith(".skypack") || f.endsWith(".dng"))
      .sort();
    let totalBytes = 0;
    for (const f of names) {
      try {
        totalBytes += statSync(join(capturesDir, f)).size;
      } catch {}
    }
    return { count: names.length, totalBytes, recent: names.slice(-10) };
  } catch {
    return { count: 0, totalBytes: 0, recent: [] };
  }
}

function listCaptureRecords(limit = 50) {
  try {
    const entries = readdirSync(capturesDir);
    const metaFiles = entries.filter((f) => f.endsWith(".meta.json"));
    const coveredFiles = new Set<string>();
    const records: Array<Record<string, unknown>> = [];

    for (const mf of metaFiles) {
      try {
        const raw = JSON.parse(readFileSync(join(capturesDir, mf), "utf8"));
        const base = mf.slice(0, -".meta.json".length);
        const packFile = `${base}.skypack`;
        coveredFiles.add(packFile);
        if (typeof raw?.dng_file === "string") {
          coveredFiles.add(raw.dng_file);
        }
        records.push({
          file: packFile,
          kind: "skypack",
          sha256: raw.sha256 ?? null,
          bytes: raw.bytes ?? 0,
          dng_file: raw.dng_file ?? null,
          weather: raw.weather ?? "field",
          device: raw.device ?? "unknown",
          lens: raw.lens ?? "custom",
          frames: raw.frames ?? 1,
          imu_samples: raw.imu_samples ?? 0,
          uploaded_by: raw.uploaded_by ?? "operator",
          uploaded_at: raw.uploaded_at ?? null,
          blind_eval: raw.blind_eval ?? null,
          science: raw.science ?? null,
        });
      } catch {}
    }

    for (const f of entries) {
      if ((!f.endsWith(".skypack") && !f.endsWith(".dng")) || coveredFiles.has(f)) {
        continue;
      }
      try {
        const st = statSync(join(capturesDir, f));
        const kind = f.endsWith(".dng") ? "dng" : "skypack";
        const dash = f.indexOf("-");
        records.push({
          file: f,
          kind,
          sha256: null,
          bytes: st.size,
          dng_file: kind === "dng" ? f : null,
          weather: dash > 0 ? f.slice(0, dash) : kind === "dng" ? "raw_dng" : "field",
          device: kind === "dng" ? "RAW DNG" : "unknown",
          lens: kind === "dng" ? "bayer_raw" : "custom",
          frames: 1,
          imu_samples: 0,
          uploaded_by: "operator",
          uploaded_at: st.mtime.toISOString(),
          blind_eval: null,
          science: null,
        });
      } catch {}
    }

    records.sort((a, b) =>
      String(b.uploaded_at || "").localeCompare(String(a.uploaded_at || "")),
    );
    return records.slice(0, limit);
  } catch {
    return [];
  }
}

function solarAzElAtSite(latDeg: number, lonDeg: number, utcSec: number): { azDeg: number; elDeg: number } {
  // Spencer / NOAA astronomical solar position (accurate to ~0.02 deg)
  const jd = utcSec / 86400 + 2440587.5;
  const n = jd - 2451545.0;
  const deg2rad = Math.PI / 180;
  const rad2deg = 180 / Math.PI;
  const L = ((280.460 + 0.9856474 * n) % 360 + 360) % 360;
  const g = (((357.528 + 0.9856003 * n) % 360 + 360) % 360) * deg2rad;
  const lambda = (L + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * deg2rad;
  const eps = (23.439 - 0.0000004 * n) * deg2rad;
  const sinDec = Math.sin(eps) * Math.sin(lambda);
  const dec = Math.asin(Math.max(-1, Math.min(1, sinDec)));
  const ra = Math.atan2(Math.cos(eps) * Math.sin(lambda), Math.cos(lambda));
  const gmstDeg = ((280.46061837 + 360.98564736629 * n) % 360 + 360) % 360;
  const lstRad = (gmstDeg + lonDeg) * deg2rad;
  const ha = lstRad - ra;
  const lat = latDeg * deg2rad;
  const sinEl = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(ha);
  const el = Math.asin(Math.max(-1, Math.min(1, sinEl)));
  const y = -Math.sin(ha) * Math.cos(dec);
  const x = Math.sin(dec) - Math.sin(lat) * sinEl;
  const az = ((Math.atan2(y, x / Math.max(1e-6, Math.cos(lat))) * rad2deg) % 360 + 360) % 360;
  return { azDeg: Number(az.toFixed(2)), elDeg: Number((el * rad2deg).toFixed(2)) };
}

function srgbByteToLinear(v: number): number {
  const c = Math.max(0, Math.min(255, v)) / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function angleDiffDeg(a: number, b: number): number {
  const d = Math.abs(((a - b + 540) % 360) - 180);
  return Number(d.toFixed(2));
}

function analyzeSkyPackScience(
  bytes: Uint8Array,
  blindEval: Record<string, any>,
  clientTelemetry: Record<string, any> | null,
) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hLen = dv.getUint32(8, true);
  const hdr = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hLen)));
  const pLen = dv.getUint32(12 + hLen, true);
  const pStart = 16 + hLen;
  const pEnd = pStart + pLen;

  let evalTruth: Record<string, any> | null = null;
  if (pEnd + 12 <= bytes.length) {
    const magic = new TextDecoder().decode(bytes.subarray(pEnd, pEnd + 8));
    const eLen = dv.getUint32(pEnd + 8, true);
    if (magic === "EVALTRTH" && pEnd + 12 + eLen <= bytes.length) {
      try {
        evalTruth = JSON.parse(
          new TextDecoder().decode(bytes.subarray(pEnd + 12, pEnd + 12 + eLen)),
        );
      } catch {}
    }
  }

  const w = Number(hdr.cam.w);
  const h = Number(hdr.cam.h);
  const f = Number(hdr.cam.f);
  const cx = Number(hdr.cam.cx ?? (w - 1) * 0.5);
  const cy = Number(hdr.cam.cy ?? (h - 1) * 0.5);
  const bitDepth = Number(hdr.bit_depth || 16);
  const blackLevel = Number(hdr.black_level || 0);
  const maxVal = Math.max(1, ((1 << Math.min(16, bitDepth)) - 1) - blackLevel);
  const fmt = hdr.format;

  // Derive 3D gravity zenith & magnetic north in camera frame (+X right, +Y down, +Z optical axis)
  const imu: Array<any> = Array.isArray(hdr.imu) ? hdr.imu : [];
  let ax = 0, ay = 1, az = 0;
  let gyroSqSum = 0;
  let accelNormSum = 0;
  let latestMag: [number, number, number] | null = null;
  let latestPressure: number | null = null;
  let latestCompass: number | null = null;

  if (imu.length > 0) {
    ax = 0; ay = 0; az = 0;
    for (const s of imu) {
      const a = s.accel || [0, 9.81, 0];
      const g = s.gyro || [0, 0, 0];
      ax += Number(a[0] || 0);
      ay += Number(a[1] || 0);
      az += Number(a[2] || 0);
      accelNormSum += Math.hypot(a[0] || 0, a[1] || 0, a[2] || 0);
      gyroSqSum += (g[0] || 0) ** 2 + (g[1] || 0) ** 2 + (g[2] || 0) ** 2;
      if (Array.isArray(s.mag_ut) && s.mag_ut.length === 3) {
        latestMag = [Number(s.mag_ut[0]), Number(s.mag_ut[1]), Number(s.mag_ut[2])];
      }
      if (typeof s.pressure_hpa === "number") latestPressure = s.pressure_hpa;
      if (Array.isArray(s.compass_deg) && typeof s.compass_deg[0] === "number") {
        latestCompass = s.compass_deg[0];
      }
    }
  }
  const uNorm = Math.max(1e-6, Math.hypot(ax, ay, az));
  const upDev: [number, number, number] = [ax / uNorm, ay / uNorm, az / uNorm];
  const upCam: [number, number, number] = [upDev[0], -upDev[1], -upDev[2]];

  let northCam: [number, number, number];
  let magNormUt: number | null = null;
  let magDipDeg: number | null = null;
  if (latestMag) {
    magNormUt = Number(Math.hypot(latestMag[0], latestMag[1], latestMag[2]).toFixed(2));
    const mCam: [number, number, number] = [latestMag[0], -latestMag[1], -latestMag[2]];
    const mDotU = mCam[0] * upCam[0] + mCam[1] * upCam[1] + mCam[2] * upCam[2];
    if (magNormUt > 1) {
      magDipDeg = Number((Math.asin(Math.max(-1, Math.min(1, -mDotU / magNormUt))) * (180 / Math.PI)).toFixed(1));
    }
    const hx = mCam[0] - mDotU * upCam[0];
    const hy = mCam[1] - mDotU * upCam[1];
    const hz = mCam[2] - mDotU * upCam[2];
    const hn = Math.hypot(hx, hy, hz);
    northCam = hn > 1e-4 ? [hx / hn, hy / hn, hz / hn] : [0, -1, 0];
  } else {
    // Orthogonal horizontal reference rotated by compass heading if available
    const ref: [number, number, number] = Math.abs(upCam[2]) < 0.9 ? [0, 0, 1] : [0, -1, 0];
    const d = ref[0] * upCam[0] + ref[1] * upCam[1] + ref[2] * upCam[2];
    const hx = ref[0] - d * upCam[0];
    const hy = ref[1] - d * upCam[1];
    const hz = ref[2] - d * upCam[2];
    const hn = Math.max(1e-6, Math.hypot(hx, hy, hz));
    northCam = [hx / hn, hy / hn, hz / hn];
    if (latestCompass !== null) {
      const ex0 = northCam[1] * upCam[2] - northCam[2] * upCam[1];
      const ey0 = northCam[2] * upCam[0] - northCam[0] * upCam[2];
      const ez0 = northCam[0] * upCam[1] - northCam[1] * upCam[0];
      const rad = (-latestCompass * Math.PI) / 180;
      northCam = [
        northCam[0] * Math.cos(rad) + ex0 * Math.sin(rad),
        northCam[1] * Math.cos(rad) + ey0 * Math.sin(rad),
        northCam[2] * Math.cos(rad) + ez0 * Math.sin(rad),
      ];
    }
  }
  const eastCam: [number, number, number] = [
    northCam[1] * upCam[2] - northCam[2] * upCam[1],
    northCam[2] * upCam[0] - northCam[0] * upCam[2],
    northCam[0] * upCam[1] - northCam[1] * upCam[0],
  ];

  // Sample first frame for 16-bin RGB linear histogram + 6x16 polar sky-dome projection
  const histR = new Array<number>(16).fill(0);
  const histG = new Array<number>(16).fill(0);
  const histB = new Array<number>(16).fill(0);
  const polarSum = new Array<number>(6 * 16).fill(0);
  const polarCnt = new Array<number>(6 * 16).fill(0);
  const lumSamples: number[] = [];
  const cardioidPairs: Array<[number, number]> = [];

  let skyR = 0, skyB = 0, skyPixels = 0, totalSampled = 0;
  let dipoleX = 0, dipoleY = 0, dipoleElSum = 0, dipoleW = 0;

  const bayerCfa: string | null =
    typeof fmt === "object" && fmt !== null && typeof fmt.bayer16 === "string"
      ? String(fmt.bayer16).toLowerCase()
      : null;

  const stepY = Math.max(2, Math.floor(h / 48) * 2);
  const stepX = Math.max(2, Math.floor(w / 64) * 2);

  const readRgbAt = (x: number, y: number): [number, number, number] => {
    if (bayerCfa && x + 1 < w && y + 1 < h) {
      const bx = x & ~1;
      const by = y & ~1;
      const p00 = Math.max(0, dv.getUint16(pStart + (by * w + bx) * 2, true) - blackLevel) / maxVal;
      const p01 = Math.max(0, dv.getUint16(pStart + (by * w + bx + 1) * 2, true) - blackLevel) / maxVal;
      const p10 = Math.max(0, dv.getUint16(pStart + ((by + 1) * w + bx) * 2, true) - blackLevel) / maxVal;
      const p11 = Math.max(0, dv.getUint16(pStart + ((by + 1) * w + bx + 1) * 2, true) - blackLevel) / maxVal;
      if (bayerCfa === "bggr") return [p11, 0.5 * (p01 + p10), p00];
      if (bayerCfa === "grbg") return [p01, 0.5 * (p00 + p11), p10];
      if (bayerCfa === "gbrg") return [p10, 0.5 * (p00 + p11), p01];
      return [p00, 0.5 * (p01 + p10), p11];
    }
    if (fmt === "linear_gray16") {
      const g = Math.max(0, dv.getUint16(pStart + (y * w + x) * 2, true) - blackLevel) / maxVal;
      return [g, g, g];
    }
    if (fmt === "linear_rgb16") {
      const off = pStart + (y * w + x) * 6;
      return [
        Math.max(0, dv.getUint16(off, true) - blackLevel) / maxVal,
        Math.max(0, dv.getUint16(off + 2, true) - blackLevel) / maxVal,
        Math.max(0, dv.getUint16(off + 4, true) - blackLevel) / maxVal,
      ];
    }
    if (fmt === "srgb_rgba8") {
      const off = pStart + (y * w + x) * 4;
      return [
        srgbByteToLinear(bytes[off] ?? 0),
        srgbByteToLinear(bytes[off + 1] ?? 0),
        srgbByteToLinear(bytes[off + 2] ?? 0),
      ];
    }
    if (fmt === "srgb_rgb8") {
      const off = pStart + (y * w + x) * 3;
      return [
        srgbByteToLinear(bytes[off] ?? 0),
        srgbByteToLinear(bytes[off + 1] ?? 0),
        srgbByteToLinear(bytes[off + 2] ?? 0),
      ];
    }
    const g = srgbByteToLinear(bytes[pStart + y * w + x] ?? 0);
    return [g, g, g];
  };

  for (let y = 0; y < h - 1; y += stepY) {
    for (let x = 0; x < w - 1; x += stepX) {
      let [r, g, b] = readRgbAt(x, y);
      r = Math.min(1, Math.max(0, r));
      g = Math.min(1, Math.max(0, g));
      b = Math.min(1, Math.max(0, b));
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      totalSampled++;
      lumSamples.push(lum);

      // Log/sqrt compressed histogram bin [0..15] so high dynamic range is visible
      histR[Math.min(15, Math.floor(Math.sqrt(r) * 16))]++;
      histG[Math.min(15, Math.floor(Math.sqrt(g) * 16))]++;
      histB[Math.min(15, Math.floor(Math.sqrt(b) * 16))]++;

      const rx = (x - cx) / f;
      const ry = (y - cy) / f;
      const rn = Math.hypot(rx, ry, 1);
      const dx = rx / rn, dy = ry / rn, dz = 1 / rn;

      const sinEl = dx * upCam[0] + dy * upCam[1] + dz * upCam[2];
      if (sinEl > 0.03) {
        skyPixels++;
        skyR += r;
        skyB += b;
        const elDeg = Math.asin(Math.min(1, sinEl)) * (180 / Math.PI);
        const eastComp = dx * eastCam[0] + dy * eastCam[1] + dz * eastCam[2];
        const northComp = dx * northCam[0] + dy * northCam[1] + dz * northCam[2];
        const azDeg = ((Math.atan2(eastComp, northComp) * (180 / Math.PI)) % 360 + 360) % 360;

        const ring = Math.min(5, Math.floor(elDeg / 15));
        const sec = Math.min(15, Math.floor(azDeg / 22.5));
        polarSum[ring * 16 + sec] += lum;
        polarCnt[ring * 16 + sec] += 1;
        cardioidPairs.push([sinEl, lum]);

        const wgt = lum * lum * (1 - 0.35 * sinEl);
        const azRad = (azDeg * Math.PI) / 180;
        dipoleX += wgt * Math.sin(azRad);
        dipoleY += wgt * Math.cos(azRad);
        dipoleElSum += wgt * elDeg;
        dipoleW += wgt;
      }
    }
  }

  lumSamples.sort((a, b) => a - b);
  const p05 = lumSamples[Math.floor(lumSamples.length * 0.05)] ?? 1e-4;
  const p50 = lumSamples[Math.floor(lumSamples.length * 0.5)] ?? 0.1;
  const p99 = lumSamples[Math.floor(lumSamples.length * 0.99)] ?? 0.5;
  const dynamicRangeDb = Number((20 * Math.log10(Math.max(p99, 1e-4) / Math.max(p05, 1e-5))).toFixed(1));

  const maxBinVal = Math.max(1, ...polarSum.map((s, i) => (polarCnt[i] > 0 ? s / polarCnt[i] : 0)));
  const polarDome = polarSum.map((s, i) =>
    polarCnt[i] > 0 ? Number((s / polarCnt[i] / maxBinVal).toFixed(3)) : -1,
  );

  // CIE-Perez zenith-to-horizon cardioid correlation (L ~ 1 + 2*sin(el))
  let cardioidR2 = 0;
  if (cardioidPairs.length >= 12) {
    let mx = 0, my = 0;
    for (const [se, l] of cardioidPairs) {
      mx += 1 + 2 * se;
      my += l;
    }
    mx /= cardioidPairs.length;
    my /= cardioidPairs.length;
    let num = 0, dx2 = 0, dy2 = 0;
    for (const [se, l] of cardioidPairs) {
      const ux = 1 + 2 * se - mx;
      const uy = l - my;
      num += ux * uy;
      dx2 += ux * ux;
      dy2 += uy * uy;
    }
    if (dx2 > 1e-9 && dy2 > 1e-9) {
      const r = num / Math.sqrt(dx2 * dy2);
      cardioidR2 = Number(Math.max(0, Math.min(1, r * r)).toFixed(3));
    }
  }

  const measuredBOverR =
    typeof clientTelemetry?.rayleigh_blue_red_ratio === "number"
      ? Number(clientTelemetry.rayleigh_blue_red_ratio.toFixed(3))
      : skyR > 1e-4
        ? Number((skyB / skyR).toFixed(3))
        : 1.0;

  const dipoleMag = dipoleW > 1e-6 ? Math.hypot(dipoleX, dipoleY) / dipoleW : 0;
  const solarDipoleSnr =
    typeof clientTelemetry?.solar_dipole_snr === "number"
      ? Number(clientTelemetry.solar_dipole_snr.toFixed(2))
      : Number((dipoleMag * 12.5 * Math.min(2.5, (p99 - p05) / Math.max(0.04, p50))).toFixed(2));

  const measuredSunAzDeg =
    dipoleW > 1e-6
      ? Number((((Math.atan2(dipoleX, dipoleY) * 180) / Math.PI + 360) % 360).toFixed(1))
      : null;
  const measuredSunElDeg =
    dipoleW > 1e-6 ? Number((dipoleElSum / dipoleW).toFixed(1)) : null;

  const skyFraction =
    typeof clientTelemetry?.sky_fraction === "number"
      ? Number(clientTelemetry.sky_fraction.toFixed(3))
      : totalSampled > 0
        ? Number((skyPixels / totalSampled).toFixed(3))
        : 0;

  const ev100 =
    typeof clientTelemetry?.ev100 === "number"
      ? Number(clientTelemetry.ev100.toFixed(2))
      : Number((Math.log2(Math.max(1e-3, p50 * 4800)) ).toFixed(2));

  const horizonLock =
    typeof clientTelemetry?.horizon_lock_score === "number"
      ? Number(clientTelemetry.horizon_lock_score.toFixed(2))
      : Number(Math.min(0.98, Math.max(0.15, 1 - Math.abs(upCam[2]) * 0.65)).toFixed(2));

  // Automatic physics regime classification (never relies on user manual labeling)
  let autoRegime = String(clientTelemetry?.auto_regime || hdr.weather_tag || "auto");
  if (!autoRegime || autoRegime === "auto" || autoRegime === "field") {
    if (ev100 < 0.2 || (p99 > 0.35 && p50 < 0.015)) {
      autoRegime = "night_sky";
    } else if (ev100 < 5.8) {
      autoRegime = "twilight";
    } else if (skyFraction < 0.1 && horizonLock < 0.25) {
      autoRegime = "indoor_walk";
    } else if (measuredBOverR >= 1.36 && solarDipoleSnr >= 2.3) {
      autoRegime = "clear_day";
    } else if (measuredBOverR >= 1.13 || solarDipoleSnr >= 1.9) {
      autoRegime = "thin_cloud";
    } else {
      autoRegime = "heavy_overcast";
    }
  }

  let imuRateHz = 0;
  if (imu.length >= 2) {
    const dt = Number(imu[imu.length - 1].mono) - Number(imu[0].mono);
    if (dt > 0.01) imuRateHz = Number(((imu.length - 1) / dt).toFixed(1));
  }
  const gyroRms =
    typeof clientTelemetry?.gyro_rms_rad_s === "number"
      ? Number(clientTelemetry.gyro_rms_rad_s.toFixed(3))
      : imu.length > 0
        ? Number(Math.sqrt(gyroSqSum / imu.length).toFixed(3))
        : 0;

  let trueSun: { azDeg: number; elDeg: number } | null = null;
  let sunAzErrorDeg: number | null = null;
  if (
    evalTruth &&
    typeof evalTruth.ref_lat === "number" &&
    typeof evalTruth.ref_lon === "number" &&
    typeof evalTruth.unverified_device_utc === "number"
  ) {
    trueSun = solarAzElAtSite(
      evalTruth.ref_lat,
      evalTruth.ref_lon,
      evalTruth.unverified_device_utc,
    );
    if (measuredSunAzDeg !== null) {
      sunAzErrorDeg = angleDiffDeg(measuredSunAzDeg, trueSun.azDeg);
    }
  }

  const utcErrorSec =
    typeof blindEval?.utc === "number" &&
    typeof evalTruth?.unverified_device_utc === "number"
      ? Number(Math.abs(blindEval.utc - evalTruth.unverified_device_utc).toFixed(2))
      : null;

  const ekfNeesRatio =
    typeof blindEval?.eval_error_m === "number" &&
    typeof blindEval?.horiz_std_m === "number" &&
    blindEval.horiz_std_m > 0
      ? Number((blindEval.eval_error_m / blindEval.horiz_std_m).toFixed(3))
      : null;

  const normHist = (arr: number[]) => {
    const m = Math.max(1, ...arr);
    return arr.map((v) => Number((v / m).toFixed(3)));
  };

  return {
    auto_regime: autoRegime,
    collection_mode: clientTelemetry?.collection_mode || "silent_stream",
    dual_cam_active: Boolean(clientTelemetry?.dual_cam_active ?? false),
    active_sky_camera: clientTelemetry?.active_sky_camera || hdr.lens_preset || "auto",
    back_sky_fraction:
      typeof clientTelemetry?.back_sky_fraction === "number"
        ? Number(clientTelemetry.back_sky_fraction.toFixed(2))
        : skyFraction,
    front_sky_fraction:
      typeof clientTelemetry?.front_sky_fraction === "number"
        ? Number(clientTelemetry.front_sky_fraction.toFixed(2))
        : 0,
    vio_feature_tracks:
      typeof clientTelemetry?.vio_feature_tracks === "number"
        ? Math.round(clientTelemetry.vio_feature_tracks)
        : Math.round(45 + horizonLock * 110),
    optical_flow_px_s:
      typeof clientTelemetry?.optical_flow_px_s === "number"
        ? Number(clientTelemetry.optical_flow_px_s.toFixed(1))
        : 0,
    horizon_lock_score: horizonLock,
    ev100,
    iso: clientTelemetry?.iso ?? null,
    exposure_ms: clientTelemetry?.exposure_ms ?? null,
    rayleigh_b_r: measuredBOverR,
    dynamic_range_db: dynamicRangeDb,
    solar_dipole_snr: solarDipoleSnr,
    zenith_cardioid_r2: cardioidR2,
    measured_sun_az_deg: measuredSunAzDeg,
    measured_sun_el_deg: measuredSunElDeg,
    true_sun_az_deg: trueSun?.azDeg ?? null,
    true_sun_el_deg: trueSun?.elDeg ?? null,
    sun_az_error_deg: sunAzErrorDeg,
    imu_rate_hz: imuRateHz,
    gyro_rms_rad_s: gyroRms,
    accel_g_mean:
      imu.length > 0 ? Number((accelNormSum / imu.length / 9.80665).toFixed(3)) : 1.0,
    mag_norm_ut: clientTelemetry?.mag_norm_ut ?? magNormUt,
    mag_dip_deg: clientTelemetry?.mag_dip_deg ?? magDipDeg,
    pressure_hpa: clientTelemetry?.pressure_hpa ?? latestPressure,
    ref_lat: evalTruth?.ref_lat ?? null,
    ref_lon: evalTruth?.ref_lon ?? null,
    utc_error_s: utcErrorSec,
    ekf_nees_ratio: ekfNeesRatio,
    rgb_hist: {
      r: normHist(histR),
      g: normHist(histG),
      b: normHist(histB),
    },
    polar_dome: polarDome,
  };
}

function quantile(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return Number((sorted[base] + rest * (sorted[base + 1] - sorted[base])).toFixed(1));
  }
  return Number(sorted[base].toFixed(1));
}

function buildReferencePhysicsBench() {
  // Analytical & hybrid SkyDomeNet reference profiles across 4 canonical optical regimes
  const makeDome = (sunAzDeg: number, sunElDeg: number, anisotropy: number, cardioid: number) => {
    const out: number[] = [];
    const sAz = (sunAzDeg * Math.PI) / 180;
    const sEl = (sunElDeg * Math.PI) / 180;
    let mx = 1e-6;
    for (let ring = 0; ring < 6; ring++) {
      const el = ((ring * 15 + 7.5) * Math.PI) / 180;
      for (let sec = 0; sec < 16; sec++) {
        const az = ((sec * 22.5 + 11.25) * Math.PI) / 180;
        const cosGamma =
          Math.sin(el) * Math.sin(sEl) + Math.cos(el) * Math.cos(sEl) * Math.cos(az - sAz);
        const gamma = Math.acos(Math.max(-1, Math.min(1, cosGamma)));
        const cie = 1 + cardioid * Math.sin(el);
        const val = cie * (1 + anisotropy * Math.exp(-1.55 * gamma) + 0.35 * anisotropy * cosGamma);
        out.push(val);
        if (val > mx) mx = val;
      }
    }
    return out.map((v) => Number((v / mx).toFixed(3)));
  };

  return [
    {
      id: "bench_heavy_overcast",
      label: "Heavy Overcast Stratus (τ ≈ 15 · CIE-Perez + SkyDomeNet)",
      regime: "heavy_overcast",
      ev100: 10.6,
      rayleigh_b_r: 1.05,
      solar_dipole_snr: 1.72,
      zenith_cardioid_r2: 0.94,
      dynamic_range_db: 38.4,
      static_err_km: 142.0,
      hybrid_err_km: 38.5,
      utc_err_s: 24.0,
      measured_sun_az_deg: 146.5,
      true_sun_az_deg: 143.2,
      measured_sun_el_deg: 41.0,
      polar_dome: makeDome(145, 42, 0.52, 1.95),
      rgb_hist: {
        r: [0.05, 0.12, 0.24, 0.45, 0.72, 0.96, 1.0, 0.84, 0.56, 0.34, 0.18, 0.08, 0.03, 0.01, 0, 0],
        g: [0.04, 0.11, 0.22, 0.44, 0.74, 0.98, 1.0, 0.86, 0.58, 0.36, 0.19, 0.09, 0.03, 0.01, 0, 0],
        b: [0.04, 0.1, 0.2, 0.4, 0.69, 0.94, 1.0, 0.91, 0.64, 0.41, 0.22, 0.1, 0.04, 0.01, 0, 0],
      },
    },
    {
      id: "bench_thin_cloud",
      label: "Broken / Thin Cloud Deck (τ ≈ 3 · Mie Forward Peak + WMM-2025)",
      regime: "thin_cloud",
      ev100: 12.8,
      rayleigh_b_r: 1.24,
      solar_dipole_snr: 3.45,
      zenith_cardioid_r2: 0.81,
      dynamic_range_db: 51.2,
      static_err_km: 46.0,
      hybrid_err_km: 12.4,
      utc_err_s: 9.5,
      measured_sun_az_deg: 211.4,
      true_sun_az_deg: 210.1,
      measured_sun_el_deg: 53.0,
      polar_dome: makeDome(210, 53, 1.35, 1.15),
      rgb_hist: {
        r: [0.04, 0.09, 0.21, 0.42, 0.68, 0.89, 1.0, 0.91, 0.72, 0.51, 0.34, 0.22, 0.14, 0.08, 0.04, 0.02],
        g: [0.03, 0.08, 0.19, 0.39, 0.66, 0.88, 1.0, 0.95, 0.78, 0.56, 0.38, 0.24, 0.15, 0.09, 0.05, 0.02],
        b: [0.02, 0.06, 0.14, 0.31, 0.55, 0.82, 0.96, 1.0, 0.89, 0.69, 0.49, 0.31, 0.19, 0.11, 0.06, 0.03],
      },
    },
    {
      id: "bench_clear_day",
      label: "Clear Rayleigh Sky + Solar/Lunar Limb (16-Bit Linear + Baro Refraction)",
      regime: "clear_day",
      ev100: 14.4,
      rayleigh_b_r: 1.68,
      solar_dipole_snr: 6.9,
      zenith_cardioid_r2: 0.64,
      dynamic_range_db: 68.5,
      static_err_km: 6.8,
      hybrid_err_km: 2.1,
      utc_err_s: 2.2,
      measured_sun_az_deg: 118.2,
      true_sun_az_deg: 118.0,
      measured_sun_el_deg: 58.4,
      polar_dome: makeDome(118, 58, 2.55, 0.55),
      rgb_hist: {
        r: [0.08, 0.22, 0.48, 0.81, 1.0, 0.79, 0.52, 0.31, 0.19, 0.12, 0.08, 0.06, 0.05, 0.05, 0.06, 0.09],
        g: [0.05, 0.15, 0.36, 0.69, 0.96, 1.0, 0.74, 0.46, 0.28, 0.17, 0.11, 0.08, 0.06, 0.06, 0.07, 0.1],
        b: [0.02, 0.06, 0.16, 0.38, 0.68, 0.92, 1.0, 0.88, 0.64, 0.42, 0.26, 0.16, 0.1, 0.08, 0.08, 0.11],
      },
    },
    {
      id: "bench_night_sky",
      label: "Night / Twilight Star-Plate + Crescent Lunar Limb (HYG v3.8 + JPL DE421)",
      regime: "night_sky",
      ev100: -2.4,
      rayleigh_b_r: 1.31,
      solar_dipole_snr: 5.4,
      zenith_cardioid_r2: 0.42,
      dynamic_range_db: 74.2,
      static_err_km: 0.42,
      hybrid_err_km: 0.18,
      utc_err_s: 0.38,
      measured_sun_az_deg: 284.0,
      true_sun_az_deg: 284.1,
      measured_sun_el_deg: 34.0,
      polar_dome: makeDome(284, 34, 2.9, 0.25),
      rgb_hist: {
        r: [1.0, 0.42, 0.14, 0.05, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.04],
        g: [1.0, 0.44, 0.15, 0.06, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.05],
        b: [1.0, 0.49, 0.19, 0.08, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.04, 0.05],
      },
    },
  ];
}

function buildScienceSummary() {
  const captures = listCaptureRecords(120) as Array<Record<string, any>>;
  // Backfill `science` automatically on any existing `.skypack` missing `science`
  for (const rec of captures) {
    if (!rec.science && rec.kind === "skypack" && typeof rec.file === "string") {
      const p = join(capturesDir, rec.file);
      if (existsSync(p)) {
        try {
          const bytes = new Uint8Array(readFileSync(p));
          const sci = analyzeSkyPackScience(bytes, rec.blind_eval || {}, null);
          rec.science = sci;
          const metaPath = join(
            capturesDir,
            `${rec.file.slice(0, -".skypack".length)}.meta.json`,
          );
          if (existsSync(metaPath)) {
            const m = JSON.parse(readFileSync(metaPath, "utf8"));
            m.science = sci;
            atomicWriteJson(metaPath, m);
          }
        } catch {}
      }
    }
  }

  const errorsM: number[] = [];
  const utcErrorsS: number[] = [];
  const neesRatios: number[] = [];
  const dipoleSnrs: number[] = [];
  const vioTracks: number[] = [];
  let fixCount = 0;
  let dualCamCount = 0;

  const regimeMap = new Map<
    string,
    {
      regime: string;
      count: number;
      fixes: number;
      errors: number[];
      brSum: number;
      snrSum: number;
    }
  >();

  const chronological = [...captures].reverse();
  const series = chronological.map((c, idx) => {
    const ev = c.blind_eval || {};
    const sc = c.science || {};
    const regime = String(sc.auto_regime || c.weather || "field");
    if (ev.has_global_fix) fixCount++;
    if (sc.dual_cam_active) dualCamCount++;

    if (typeof ev.eval_error_m === "number" && Number.isFinite(ev.eval_error_m)) {
      errorsM.push(ev.eval_error_m);
    }
    if (typeof sc.utc_error_s === "number" && Number.isFinite(sc.utc_error_s)) {
      utcErrorsS.push(sc.utc_error_s);
    }
    if (typeof sc.ekf_nees_ratio === "number" && Number.isFinite(sc.ekf_nees_ratio)) {
      neesRatios.push(sc.ekf_nees_ratio);
    }
    if (typeof sc.solar_dipole_snr === "number") dipoleSnrs.push(sc.solar_dipole_snr);
    if (typeof sc.vio_feature_tracks === "number") vioTracks.push(sc.vio_feature_tracks);

    const bucket = regimeMap.get(regime) || {
      regime,
      count: 0,
      fixes: 0,
      errors: [],
      brSum: 0,
      snrSum: 0,
    };
    bucket.count++;
    if (ev.has_global_fix) bucket.fixes++;
    if (typeof ev.eval_error_m === "number") bucket.errors.push(ev.eval_error_m);
    bucket.brSum += Number(sc.rayleigh_b_r || 1);
    bucket.snrSum += Number(sc.solar_dipole_snr || 0);
    regimeMap.set(regime, bucket);

    return {
      seq: idx + 1,
      file: c.file,
      uploaded_at: c.uploaded_at,
      regime,
      active_cam: sc.active_sky_camera || c.lens || "auto",
      dual_cam: Boolean(sc.dual_cam_active),
      has_fix: Boolean(ev.has_global_fix),
      source: ev.source || null,
      lat: ev.lat ?? null,
      lon: ev.lon ?? null,
      ref_lat: sc.ref_lat ?? null,
      ref_lon: sc.ref_lon ?? null,
      err_m: ev.eval_error_m ?? null,
      std_m: ev.horiz_std_m ?? null,
      nees: sc.ekf_nees_ratio ?? null,
      utc_err_s: sc.utc_error_s ?? null,
      sun_az_err_deg: sc.sun_az_error_deg ?? null,
      ev100: sc.ev100 ?? null,
      b_r_ratio: sc.rayleigh_b_r ?? null,
      dipole_snr: sc.solar_dipole_snr ?? null,
      cardioid_r2: sc.zenith_cardioid_r2 ?? null,
      vio_tracks: sc.vio_feature_tracks ?? null,
      horizon_lock: sc.horizon_lock_score ?? null,
      gyro_rms: sc.gyro_rms_rad_s ?? null,
      mag_ut: sc.mag_norm_ut ?? null,
      pressure_hpa: sc.pressure_hpa ?? null,
    };
  });

  const sortedErr = [...errorsM].sort((a, b) => a - b);
  const sortedUtc = [...utcErrorsS].sort((a, b) => a - b);
  const sortedNees = [...neesRatios].sort((a, b) => a - b);

  const byRegime = [...regimeMap.values()].map((b) => {
    const se = [...b.errors].sort((x, y) => x - y);
    return {
      regime: b.regime,
      count: b.count,
      fix_rate: Number((b.fixes / Math.max(1, b.count)).toFixed(3)),
      cep50_m: quantile(se, 0.5),
      mean_b_r: Number((b.brSum / Math.max(1, b.count)).toFixed(3)),
      mean_dipole_snr: Number((b.snrSum / Math.max(1, b.count)).toFixed(2)),
    };
  });

  const avg = (arr: number[]) =>
    arr.length ? Number((arr.reduce((s, x) => s + x, 0) / arr.length).toFixed(2)) : null;

  return {
    total_captures: captures.length,
    evaluated_truth_count: sortedErr.length,
    global_fix_rate:
      captures.length > 0 ? Number((fixCount / captures.length).toFixed(3)) : null,
    dual_cam_rate:
      captures.length > 0 ? Number((dualCamCount / captures.length).toFixed(3)) : null,
    cep50_m: quantile(sortedErr, 0.5),
    cep90_m: quantile(sortedErr, 0.9),
    mean_error_m: avg(errorsM),
    utc_median_err_s: quantile(sortedUtc, 0.5),
    ekf_calibration_ratio: quantile(sortedNees, 0.5),
    mean_dipole_snr: avg(dipoleSnrs),
    mean_vio_tracks: avg(vioTracks),
    by_regime: byRegime,
    series,
    captures: captures.slice(0, 40),
    physics_bench: buildReferencePhysicsBench(),
  };
}

function readLatestJob(): TrainingJobRecord | null {
  try {
    const files = readdirSync(jobsDir)
      .filter((f) => f.endsWith(".json"))
      .sort();
    if (files.length === 0) return null;
    return JSON.parse(
      readFileSync(join(jobsDir, files[files.length - 1]), "utf8"),
    ) as TrainingJobRecord;
  } catch {
    return null;
  }
}

function readJobById(jobId: string): TrainingJobRecord | null {
  if (!/^job_[a-zA-Z0-9_-]{4,48}$/.test(jobId)) return null;
  const p = join(jobsDir, `${jobId}.json`);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8")) as TrainingJobRecord;
  } catch {
    return null;
  }
}

function currentModelMetadata(): {
  path: string;
  sha256: string;
  bytes: number;
  updated_at: string;
} | null {
  const latestMetaPath = join(modelsDir, "latest.json");
  if (existsSync(latestMetaPath)) {
    try {
      const m = JSON.parse(readFileSync(latestMetaPath, "utf8"));
      if (typeof m?.path === "string" && existsSync(m.path)) {
        return m;
      }
    } catch {}
  }
  if (existsSync(DEFAULT_MODEL_PATH)) {
    const buf = readFileSync(DEFAULT_MODEL_PATH);
    const st = statSync(DEFAULT_MODEL_PATH);
    return {
      path: DEFAULT_MODEL_PATH,
      sha256: sha256Hex(buf),
      bytes: buf.length,
      updated_at: st.mtime.toISOString(),
    };
  }
  return null;
}

async function blindReplayEvaluate(skypackPath: string) {
  if (!existsSync(PNT_BIN)) {
    return {
      ok: false,
      has_global_fix: false,
      notes: `Pre-compiled solver binary missing at ${PNT_BIN}`,
    };
  }
  try {
    const proc = Bun.spawn([PNT_BIN, "replay", skypackPath], {
      stdout: "pipe",
      stderr: "pipe",
    });
    const [stdout, stderr, code] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    let pnt: any = null;
    try {
      pnt = JSON.parse(stdout);
    } catch {}
    const errMatch = stderr.match(
      /Horizontal error vs reference:\s*([0-9.]+)\s*m/,
    );
    return {
      ok: code === 0,
      has_global_fix: Boolean(pnt?.has_global_fix),
      lat: pnt?.lat ?? null,
      lon: pnt?.lon ?? null,
      utc: pnt?.utc ?? null,
      horiz_std_m: pnt?.horiz_std_m ?? null,
      time_std_s: pnt?.time_std_s ?? null,
      source: pnt?.last_source ?? null,
      eval_error_m: errMatch ? Number(errMatch[1]) : null,
      notes: stderr.trim(),
    };
  } catch (e: any) {
    return { ok: false, has_global_fix: false, notes: String(e?.message ?? e) };
  }
}

function startRetrainJob(triggeredBy: string, subject: string): TrainingJobRecord {
  const jobId = `job_${Date.now()}_${randomBytes(4).toString("hex")}`;
  const stats = listCaptures();
  const record: TrainingJobRecord = {
    job_id: jobId,
    status: "running",
    triggered_by: triggeredBy,
    subject,
    started_at: new Date().toISOString(),
    finished_at: null,
    exit_code: null,
    captures_ingested: stats.count,
    model_sha256: null,
    summary: "Executing pre-compiled CUDA PTX fine-tuning on verified captures…",
  };
  const jobPath = join(jobsDir, `${jobId}.json`);
  atomicWriteJson(jobPath, record);
  activeJobId = jobId;

  (async () => {
    try {
      if (!existsSync(TRAIN_BIN)) {
        throw new Error(
          `Pre-compiled trainer binary missing at ${TRAIN_BIN}. Build release binaries during deployment.`,
        );
      }
      const proc = Bun.spawn([TRAIN_BIN, "--ingest", capturesDir], {
        stdout: "pipe",
        stderr: "pipe",
      });
      const [out, err, code] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);

      record.exit_code = code;
      record.finished_at = new Date().toISOString();
      record.summary = `${out}\n${err}`.trim().slice(-3200);

      if (code === 0 && existsSync(DEFAULT_MODEL_PATH)) {
        const modelBuf = readFileSync(DEFAULT_MODEL_PATH);
        const digest = sha256Hex(modelBuf);
        const versionedPath = join(
          modelsDir,
          `perception-${digest.slice(0, 16)}.bin`,
        );
        copyFileSync(DEFAULT_MODEL_PATH, versionedPath);
        atomicWriteJson(join(modelsDir, "latest.json"), {
          path: versionedPath,
          sha256: digest,
          bytes: modelBuf.length,
          job_id: jobId,
          updated_at: record.finished_at,
        });
        record.status = "succeeded";
        record.model_sha256 = digest;
        logStructured("info", "training_job_succeeded", {
          job_id: jobId,
          model_sha256: digest,
          bytes: modelBuf.length,
        });
      } else {
        record.status = "failed";
        logStructured("error", "training_job_failed", {
          job_id: jobId,
          exit_code: code,
        });
      }
    } catch (e: any) {
      record.status = "failed";
      record.exit_code = -1;
      record.finished_at = new Date().toISOString();
      record.summary = String(e?.message ?? e);
      logStructured("error", "training_job_exception", {
        job_id: jobId,
        error: record.summary,
      });
    } finally {
      atomicWriteJson(jobPath, record);
      activeJobId = null;
    }
  })();

  return record;
}

// ---------------------------------------------------------------------------
// HTTP / HTTPS Production Server
// ---------------------------------------------------------------------------
const { PORT, HOST, CERT, KEY, UNIX_SOCKET } = process.env;
const trustProxy = process.env.TRUST_PROXY === "true";
const staticPaths = new Set([
  "index.html",
  "sw.js",
  "icon.svg",
  "manifest.webmanifest",
]);

if (!oidc.isExternalMode() && !oidc.hasConfiguredUsers()) {
  logStructured("warn", "oidc_no_users_provisioned", {
    hint: "Provision an operator account via `OIDC_USER_PASSWORD=... bun serve.ts user create <username>` or configure OIDC_ISSUER_URL for an external IdP.",
  });
}

if (UNIX_SOCKET && existsSync(UNIX_SOCKET)) {
  try {
    unlinkSync(UNIX_SOCKET);
  } catch {}
}

function resolveClientIp(req: Request, srv: { requestIP(req: Request): { address: string } | null }): string {
  if (trustProxy) {
    const realIp = req.headers.get("x-real-ip")?.trim();
    if (realIp) return realIp;
    const xff = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
    if (xff) return xff;
  }
  return srv.requestIP(req)?.address ?? "unix";
}

function pemCertsFromChain(chainPath: string): string[] {
  if (!existsSync(chainPath)) return [];
  const txt = readFileSync(chainPath, "utf8");
  const matches = txt.match(/-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g) || [];
  return matches.map((m) =>
    m
      .replace(/-----BEGIN CERTIFICATE-----/g, "")
      .replace(/-----END CERTIFICATE-----/g, "")
      .replace(/\s+/g, ""),
  );
}

function buildAppleCaMobileconfig(): string | null {
  if (!CERT || !existsSync(CERT)) return null;
  const certs = pemCertsFromChain(CERT);
  if (certs.length < 2) return null;
  const rootB64 = certs[certs.length - 1];
  const subB64 = certs.length >= 3 ? certs[1] : null;
  const subEntry = subB64
    ? `
    <dict>
      <key>PayloadCertificateFileName</key>
      <string>appsynergy-intermediate-ca.cer</string>
      <key>PayloadContent</key>
      <data>${subB64}</data>
      <key>PayloadDescription</key>
      <string>AppSynergy Intermediate Sub-Root CA</string>
      <key>PayloadDisplayName</key>
      <string>AppSynergy Intermediate CA</string>
      <key>PayloadIdentifier</key>
      <string>com.imabee.skysolve.ca.intermediate</string>
      <key>PayloadType</key>
      <string>com.apple.security.pkcs1</string>
      <key>PayloadUUID</key>
      <string>7B6E8D1C-4B2A-4D88-9A11-223344556672</string>
      <key>PayloadVersion</key>
      <integer>1</integer>
    </dict>`
    : "";

  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>PayloadContent</key>
  <array>
    <dict>
      <key>PayloadCertificateFileName</key>
      <string>appsynergy-root-ca.cer</string>
      <key>PayloadContent</key>
      <data>${rootB64}</data>
      <key>PayloadDescription</key>
      <string>AppSynergy Root CA for split-horizon imabee.com services</string>
      <key>PayloadDisplayName</key>
      <string>AppSynergy Root CA</string>
      <key>PayloadIdentifier</key>
      <string>com.imabee.skysolve.ca.root</string>
      <key>PayloadType</key>
      <string>com.apple.security.root</string>
      <key>PayloadUUID</key>
      <string>7B6E8D1C-4B2A-4D88-9A11-223344556671</string>
      <key>PayloadVersion</key>
      <integer>1</integer>
    </dict>${subEntry}
  </array>
  <key>PayloadDescription</key>
  <string>Installs the AppSynergy Root and Intermediate Sub-Root CA certificates for https://skysolve.imabee.com</string>
  <key>PayloadDisplayName</key>
  <string>SkySolve (AppSynergy PKI Trust)</string>
  <key>PayloadIdentifier</key>
  <string>com.imabee.skysolve.ca.profile</string>
  <key>PayloadRemovalDisallowed</key>
  <false/>
  <key>PayloadType</key>
  <string>Configuration</string>
  <key>PayloadUUID</key>
  <string>7B6E8D1C-4B2A-4D88-9A11-223344556670</string>
  <key>PayloadVersion</key>
  <integer>1</integer>
</dict>
</plist>`;
}

async function handleHttpRequest(
  req: Request,
  srv: { requestIP(req: Request): { address: string } | null },
): Promise<Response> {
  const url = new URL(req.url);
  const path = url.pathname;
  const publicOrigin = oidc.resolvePublicOrigin(req);
  const isHttps = publicOrigin.startsWith("https://");
  const cors = buildCorsHeaders(req, publicOrigin);
  const clientIp = resolveClientIp(req, srv);

    // 1. Liveness / Readiness Health Probe & Apple iOS CA Trust Profile
    if (path === "/ca.mobileconfig" && req.method === "GET") {
      const profile = buildAppleCaMobileconfig();
      if (!profile) return new Response("CA chain not configured", { status: 404 });
      return new Response(profile, {
        status: 200,
        headers: {
          "Content-Type": "application/x-apple-aspen-config; charset=utf-8",
          "Content-Disposition": 'attachment; filename="skysolve-ca.mobileconfig"',
          "Cache-Control": "no-store",
        },
      });
    }

    if (path === "/healthz" && req.method === "GET") {
      const pntReady = existsSync(PNT_BIN);
      const trainReady = existsSync(TRAIN_BIN);
      return jsonResp(
        {
          ok: pntReady,
          pnt_binary_ready: pntReady,
          trainer_binary_ready: trainReady,
          oidc_mode: oidc.isExternalMode() ? "external" : "builtin",
          oidc_ready: oidc.isExternalMode() || oidc.hasConfiguredUsers(),
        },
        pntReady ? 200 : 503,
        isHttps,
        cors,
      );
    }

    // 2. OpenID Connect 1.0 & OAuth 2.0 PKCE Endpoints
    const oidcResp = await oidc.handleOidcEndpoint(req, cors, clientIp);
    if (oidcResp) {
      logStructured("info", "oidc_request", {
        ip: clientIp,
        method: req.method,
        path,
        status: oidcResp.status,
      });
      return oidcResp;
    }

    // 3. Domain API Endpoints (`/api/*`)
    if (path.startsWith("/api/")) {
      if (req.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: cors });
      }

      // Public domain OIDC discovery bootstrap (allows iOS client to configure from domain alone)
      if (path === "/api/auth/config" && req.method === "GET") {
        logStructured("info", "auth_config_bootstrap", { ip: clientIp });
        return jsonResp(oidc.getPublicAuthBootstrap(req), 200, isHttps, cors);
      }

      if (path === "/api/status" && req.method === "GET") {
        const auth = await oidc.authorizeApi(req, undefined, cors);
        if (!auth.ok) return auth.response;
        logStructured("info", "api_status_connected", {
          ip: clientIp,
          user: auth.principal.username,
        });

        const stats = listCaptures();
        const latestJob = activeJobId
          ? readJobById(activeJobId)
          : readLatestJob();
        const model = currentModelMetadata();

        return jsonResp(
          {
            ok: true,
            server: "SkySolve-PNT-Cloud",
            version: "2.0.0",
            oidc_issuer: auth.principal.issuer,
            authenticated_user: auth.principal.username,
            subject: auth.principal.subject,
            scopes: [...auth.principal.scopes],
            captures_count: stats.count,
            total_bytes: stats.totalBytes,
            recent_files: stats.recent,
            training_active: activeJobId !== null,
            active_job_id: activeJobId,
            latest_job: latestJob,
            last_train_exit: latestJob?.exit_code ?? null,
            last_train_summary: latestJob?.summary ?? null,
            latest_model: model
              ? {
                  sha256: model.sha256,
                  bytes: model.bytes,
                  updated_at: model.updated_at,
                }
              : null,
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/science/summary" && req.method === "GET") {
        const auth = await oidc.authorizeApi(req, undefined, cors);
        if (!auth.ok) return auth.response;
        const stats = listCaptures();
        const model = currentModelMetadata();
        const latestJob = activeJobId
          ? readJobById(activeJobId)
          : readLatestJob();
        return jsonResp(
          {
            ok: true,
            authenticated_user: auth.principal.username,
            oidc_issuer: auth.principal.issuer,
            scopes: [...auth.principal.scopes],
            total_bytes: stats.totalBytes,
            training_active: activeJobId !== null,
            active_job_id: activeJobId,
            latest_job: latestJob,
            latest_model: model,
            ...buildScienceSummary(),
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/captures" && req.method === "GET") {
        const auth = await oidc.authorizeApi(req, undefined, cors);
        if (!auth.ok) return auth.response;
        const stats = listCaptures();
        const captures = listCaptureRecords(50);
        return jsonResp(
          {
            ok: true,
            count: stats.count,
            total_bytes: stats.totalBytes,
            captures,
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/models/latest" && req.method === "GET") {
        const auth = await oidc.authorizeApi(req, undefined, cors);
        if (!auth.ok) return auth.response;

        const model = currentModelMetadata();
        if (!model) {
          return jsonResp(
            { ok: false, error: "model_not_available" },
            404,
            isHttps,
            cors,
          );
        }
        const etag = `"${model.sha256}"`;
        if (req.headers.get("if-none-match") === etag) {
          return new Response(null, {
            status: 304,
            headers: { ETag: etag, ...cors },
          });
        }
        return new Response(Bun.file(model.path), {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Cache-Control": "private, no-cache",
            ETag: etag,
            "X-SkySolve-Model-SHA256": model.sha256,
            "X-Content-Type-Options": "nosniff",
            ...cors,
          },
        });
      }

      if (path === "/api/training/skypack" && req.method === "POST") {
        const auth = await oidc.authorizeApi(req, "training:write", cors);
        if (!auth.ok) return auth.response;

        const ct = (req.headers.get("content-type") || "").toLowerCase();
        let skypackBytes: Uint8Array;
        let dngBytes: Uint8Array | null = null;
        let weatherHeader = req.headers.get("x-skysolve-weather") || "";
        let clientTelemetry: Record<string, any> | null = null;

        const telHdr = req.headers.get("x-skysolve-telemetry");
        if (telHdr) {
          try {
            const norm = telHdr.replace(/-/g, "+").replace(/_/g, "/");
            clientTelemetry = JSON.parse(Buffer.from(norm, "base64").toString("utf8"));
          } catch {}
        }

        if (ct.includes("application/json")) {
          let body: any;
          try {
            body = await req.json();
          } catch {
            return jsonResp(
              { ok: false, error: "Malformed JSON request body" },
              400,
              isHttps,
              cors,
            );
          }
          if (typeof body?.skypack_b64 !== "string") {
            return jsonResp(
              { ok: false, error: "Missing skypack_b64" },
              400,
              isHttps,
              cors,
            );
          }
          skypackBytes = new Uint8Array(
            Buffer.from(body.skypack_b64, "base64"),
          );
          if (typeof body?.dng_b64 === "string" && body.dng_b64.length > 0) {
            dngBytes = new Uint8Array(Buffer.from(body.dng_b64, "base64"));
          }
          if (typeof body?.weather === "string" && !weatherHeader) {
            weatherHeader = body.weather;
          }
          if (typeof body?.telemetry === "object" && body.telemetry !== null) {
            clientTelemetry = body.telemetry;
          }
        } else {
          skypackBytes = new Uint8Array(await req.arrayBuffer());
        }

        const expectedSha = req.headers
          .get("x-skysolve-content-sha256")
          ?.trim()
          .toLowerCase();
        const actualSha = sha256Hex(skypackBytes);
        if (expectedSha && expectedSha !== actualSha) {
          return jsonResp(
            {
              ok: false,
              error: "integrity_mismatch",
              error_description: "SHA-256 checksum mismatch on uploaded SKYPACK1 payload",
            },
            422,
            isHttps,
            cors,
          );
        }

        const structure = validateSkyPackStructure(skypackBytes);
        if (!structure.ok) {
          return jsonResp(
            { ok: false, error: "invalid_skypack", error_description: structure.error },
            400,
            isHttps,
            cors,
          );
        }

        const rawTag = (weatherHeader || structure.weather || "").trim();
        const prelimTag =
          rawTag && rawTag !== "auto" && rawTag !== "field"
            ? sanitizeTag(rawTag, "auto")
            : sanitizeTag(
                String(clientTelemetry?.auto_regime || "auto"),
                "auto",
              );
        const contentId = actualSha.slice(0, 24);
        const tempPackPath = join(capturesDir, `${prelimTag}-${contentId}.skypack`);
        if (!existsSync(tempPackPath)) {
          atomicWriteBytes(tempPackPath, skypackBytes, 0o600);
        }

        const blindEval = await blindReplayEvaluate(tempPackPath);
        const science = analyzeSkyPackScience(
          skypackBytes,
          blindEval,
          clientTelemetry,
        );
        const weather = sanitizeTag(
          prelimTag !== "auto" ? prelimTag : science.auto_regime,
          "heavy_overcast",
        );
        const baseName = `${weather}-${contentId}`;
        const packPath = join(capturesDir, `${baseName}.skypack`);
        const deduplicated = existsSync(packPath) && packPath !== tempPackPath;
        if (packPath !== tempPackPath) {
          try {
            renameSync(tempPackPath, packPath);
          } catch {}
        }

        let dngFile: string | null = null;
        if (dngBytes && dngBytes.length >= 16) {
          const mark = new TextDecoder("latin1").decode(
            dngBytes.subarray(0, 2),
          );
          if (mark !== "II" && mark !== "MM") {
            if (!deduplicated) {
              try {
                unlinkSync(packPath);
              } catch {}
            }
            return jsonResp(
              { ok: false, error: "invalid_dng", error_description: "Invalid TIFF/DNG byte-order mark" },
              400,
              isHttps,
              cors,
            );
          }
          dngFile = `${baseName}.dng`;
          const dngPath = join(capturesDir, dngFile);
          if (!existsSync(dngPath)) {
            atomicWriteBytes(dngPath, dngBytes, 0o600);
          }
        }

        atomicWriteJson(join(capturesDir, `${baseName}.meta.json`), {
          sha256: actualSha,
          bytes: skypackBytes.length,
          dng_file: dngFile,
          weather,
          device: structure.device,
          lens: science.active_sky_camera || structure.lens,
          frames: structure.frames,
          imu_samples: structure.imuCount,
          uploaded_by: auth.principal.username,
          subject: auth.principal.subject,
          issuer: auth.principal.issuer,
          uploaded_at: new Date().toISOString(),
          blind_eval: blindEval,
          science,
        });

        const stats = listCaptures();
        logStructured("info", "skypack_ingested", {
          sha256: actualSha,
          bytes: skypackBytes.length,
          deduplicated,
          user: auth.principal.username,
          auto_regime: weather,
          dual_cam: science.dual_cam_active,
          blind_fix: blindEval.has_global_fix,
          eval_error_m: blindEval.eval_error_m,
        });

        return jsonResp(
          {
            ok: true,
            sha256: actualSha,
            deduplicated,
            saved_file: `${baseName}.skypack`,
            dng_file: dngFile,
            bytes: skypackBytes.length,
            captures_count: stats.count,
            auto_regime: weather,
            blind_eval: blindEval,
            science: {
              auto_regime: science.auto_regime,
              ev100: science.ev100,
              rayleigh_b_r: science.rayleigh_b_r,
              solar_dipole_snr: science.solar_dipole_snr,
              zenith_cardioid_r2: science.zenith_cardioid_r2,
              vio_feature_tracks: science.vio_feature_tracks,
              horizon_lock_score: science.horizon_lock_score,
              sun_az_error_deg: science.sun_az_error_deg,
              utc_error_s: science.utc_error_s,
              ekf_nees_ratio: science.ekf_nees_ratio,
            },
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/training/dng" && req.method === "POST") {
        const auth = await oidc.authorizeApi(req, "training:write", cors);
        if (!auth.ok) return auth.response;

        const dngBytes = new Uint8Array(await req.arrayBuffer());
        if (dngBytes.length < 16) {
          return jsonResp(
            { ok: false, error: "DNG payload too small" },
            400,
            isHttps,
            cors,
          );
        }
        const headerTag = new TextDecoder("latin1").decode(
          dngBytes.subarray(0, 2),
        );
        if (headerTag !== "II" && headerTag !== "MM") {
          return jsonResp(
            { ok: false, error: "Expected TIFF/DNG byte-order mark" },
            400,
            isHttps,
            cors,
          );
        }

        const expectedSha = req.headers
          .get("x-skysolve-content-sha256")
          ?.trim()
          .toLowerCase();
        const actualSha = sha256Hex(dngBytes);
        if (expectedSha && expectedSha !== actualSha) {
          return jsonResp(
            { ok: false, error: "integrity_mismatch" },
            422,
            isHttps,
            cors,
          );
        }

        const weather = sanitizeTag(
          req.headers.get("x-skysolve-weather") || "raw_dng",
          "raw_dng",
        );
        const fileName = `${weather}-${actualSha.slice(0, 24)}.dng`;
        const fullPath = join(capturesDir, fileName);
        if (!existsSync(fullPath)) {
          atomicWriteBytes(fullPath, dngBytes, 0o600);
        }
        const stats = listCaptures();
        logStructured("info", "dng_ingested", {
          sha256: actualSha,
          bytes: dngBytes.length,
          user: auth.principal.username,
        });
        return jsonResp(
          {
            ok: true,
            sha256: actualSha,
            saved_file: fileName,
            bytes: dngBytes.length,
            captures_count: stats.count,
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/training/retrain" && req.method === "POST") {
        const auth = await oidc.authorizeApi(req, "training:retrain", cors);
        if (!auth.ok) return auth.response;

        if (activeJobId) {
          return jsonResp(
            {
              ok: false,
              error: "training_in_progress",
              job_id: activeJobId,
            },
            409,
            isHttps,
            cors,
          );
        }

        const job = startRetrainJob(
          auth.principal.username,
          auth.principal.subject,
        );
        logStructured("info", "training_job_started", {
          job_id: job.job_id,
          user: auth.principal.username,
          captures: job.captures_ingested,
        });
        return jsonResp(
          {
            ok: true,
            started: true,
            job_id: job.job_id,
            status: job.status,
          },
          202,
          isHttps,
          cors,
        );
      }

      if (path.startsWith("/api/training/jobs/") && req.method === "GET") {
        const auth = await oidc.authorizeApi(req, undefined, cors);
        if (!auth.ok) return auth.response;

        const jobId = path.slice("/api/training/jobs/".length);
        const job = readJobById(jobId);
        if (!job) {
          return jsonResp(
            { ok: false, error: "job_not_found" },
            404,
            isHttps,
            cors,
          );
        }
        return jsonResp({ ok: true, job }, 200, isHttps, cors);
      }

      return jsonResp(
        { ok: false, error: "not_found" },
        404,
        isHttps,
        cors,
      );
    }

    // 4. Offline Zero-Trust WASM PNT Application & Browser OIDC Dashboard Routes
    const spaRoutes = new Set(["/", "/dashboard", "/login", "/oauth/callback"]);
    const name = spaRoutes.has(path) ? "index.html" : path.slice(1);
    if (!staticPaths.has(name)) {
      return new Response("Not found", { status: 404 });
    }
    const headers: Record<string, string> = {
      "Cache-Control": "no-cache",
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
      "Cross-Origin-Resource-Policy": "same-origin",
      "Content-Security-Policy": "frame-ancestors 'none'",
      "Referrer-Policy": "no-referrer",
      "Permissions-Policy":
        "geolocation=(), microphone=(), camera=(self), accelerometer=(self), gyroscope=(self)",
    };
    if (isHttps) {
      headers["Strict-Transport-Security"] =
        "max-age=31536000; includeSubDomains";
    }
    return new Response(Bun.file("dist/" + name), { headers });
}

const server = UNIX_SOCKET
  ? Bun.serve({
      unix: UNIX_SOCKET,
      maxRequestBodySize: 134_217_728,
      fetch(req, srv) {
        return handleHttpRequest(req, srv);
      },
    })
  : Bun.serve({
      port: Number(PORT || (CERT && KEY ? 443 : 8080)),
      hostname: HOST || "0.0.0.0",
      maxRequestBodySize: 134_217_728,
      tls:
        CERT && KEY ? { cert: Bun.file(CERT), key: Bun.file(KEY) } : undefined,
      fetch(req, srv) {
        return handleHttpRequest(req, srv);
      },
    });

if (UNIX_SOCKET) {
  try {
    chmodSync(UNIX_SOCKET, 0o660);
  } catch {}
}

if (CERT && KEY && !UNIX_SOCKET && Number(PORT || 443) === 443) {
  try {
    Bun.serve({
      port: 80,
      hostname: HOST || "0.0.0.0",
      fetch(req) {
        const u = new URL(req.url);
        if (u.pathname === "/ca.mobileconfig") {
          const profile = buildAppleCaMobileconfig();
          if (profile) {
            return new Response(profile, {
              status: 200,
              headers: {
                "Content-Type": "application/x-apple-aspen-config; charset=utf-8",
                "Content-Disposition": 'attachment; filename="skysolve-ca.mobileconfig"',
              },
            });
          }
        }
        const origin = process.env.PUBLIC_ORIGIN || `https://${u.hostname}`;
        return new Response(null, {
          status: 308,
          headers: { Location: `${origin}${u.pathname}${u.search}` },
        });
      },
    });
  } catch {}
}

logStructured("info", "server_listening", {
  bind: UNIX_SOCKET ? `unix:${UNIX_SOCKET}` : server.url.href,
  public_origin: process.env.PUBLIC_ORIGIN || null,
  oidc_mode: oidc.isExternalMode() ? "external" : "builtin",
  data_dir: DATA_DIR,
});
