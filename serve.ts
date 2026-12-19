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
          process.stderr.write(`Enter password for '${arg1}' (min 10 chars): `);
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
      "Content-Type, Authorization, Idempotency-Key, X-SkySolve-Content-SHA256, X-SkySolve-Device, X-SkySolve-Weather",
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

        const weather = sanitizeTag(
          weatherHeader || structure.weather,
          "field",
        );
        const contentId = actualSha.slice(0, 24);
        const baseName = `${weather}-${contentId}`;
        const packPath = join(capturesDir, `${baseName}.skypack`);
        const deduplicated = existsSync(packPath);

        if (!deduplicated) {
          atomicWriteBytes(packPath, skypackBytes, 0o600);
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

        const blindEval = await blindReplayEvaluate(packPath);
        atomicWriteJson(join(capturesDir, `${baseName}.meta.json`), {
          sha256: actualSha,
          bytes: skypackBytes.length,
          dng_file: dngFile,
          weather,
          device: structure.device,
          lens: structure.lens,
          frames: structure.frames,
          imu_samples: structure.imuCount,
          uploaded_by: auth.principal.username,
          subject: auth.principal.subject,
          issuer: auth.principal.issuer,
          uploaded_at: new Date().toISOString(),
          blind_eval: blindEval,
        });

        const stats = listCaptures();
        logStructured("info", "skypack_ingested", {
          sha256: actualSha,
          bytes: skypackBytes.length,
          deduplicated,
          user: auth.principal.username,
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
            blind_eval: blindEval,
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

    // 4. Offline Zero-Trust WASM PNT Application (Always available without login)
    const name = path.slice(1) || "index.html";
    if (!staticPaths.has(name)) {
      return new Response("Not found", { status: 404 });
    }
    const headers: Record<string, string> = {
      "Cache-Control": "no-cache",
      "X-Content-Type-Options": "nosniff",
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
