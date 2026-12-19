import { chmodSync, renameSync, writeFileSync } from "node:fs";
import { createHash, randomBytes } from "node:crypto";
import { ALLOWED_CORS_ORIGINS, TRUST_PROXY } from "../config";

export function logEvent(
  level: "info" | "warn" | "error",
  event: string,
  fields: Record<string, unknown> = {},
): void {
  console.log(
    JSON.stringify({
      ts: new Date().toISOString(),
      level,
      event,
      ...fields,
    }),
  );
}

export function sha256Hex(bytes: Uint8Array | Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

export function atomicWriteBytes(
  destPath: string,
  bytes: Uint8Array | Buffer,
  mode = 0o600,
): void {
  const tmp = `${destPath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  writeFileSync(tmp, bytes, { mode });
  try {
    chmodSync(tmp, mode);
  } catch {}
  renameSync(tmp, destPath);
}

export function atomicWriteJson(destPath: string, value: unknown): void {
  atomicWriteBytes(
    destPath,
    Buffer.from(JSON.stringify(value, null, 2), "utf8"),
    0o600,
  );
}

export function sanitizeTag(input: string, fallback: string): string {
  const clean = input.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 48);
  return clean.length > 0 ? clean : fallback;
}

export function resolveClientIp(
  req: Request,
  srv: { requestIP(req: Request): { address: string } | null },
): string {
  if (TRUST_PROXY) {
    const realIp = req.headers.get("x-real-ip")?.trim();
    if (realIp) return realIp;
    const xff = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
    if (xff) return xff;
  }
  return srv.requestIP(req)?.address ?? "unix";
}

export function securityHeaders(isHttps: boolean): Record<string, string> {
  const h: Record<string, string> = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
  };
  if (isHttps) {
    h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return h;
}

export function buildCorsHeaders(
  req: Request,
  publicOrigin: string,
): Record<string, string> {
  const reqOrigin = req.headers.get("origin");
  const headers: Record<string, string> = {
    Vary: "Origin",
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers":
      "Content-Type, Authorization, Idempotency-Key, X-SkySolve-Content-SHA256, X-SkySolve-Device, X-SkySolve-Weather, X-SkySolve-Telemetry",
    "Access-Control-Expose-Headers":
      "WWW-Authenticate, ETag, X-SkySolve-Model-SHA256",
  };
  if (
    reqOrigin &&
    (reqOrigin === publicOrigin || ALLOWED_CORS_ORIGINS.has(reqOrigin))
  ) {
    headers["Access-Control-Allow-Origin"] = reqOrigin;
  }
  return headers;
}

export function jsonResponse(
  body: unknown,
  status: number,
  isHttps: boolean,
  cors: Record<string, string> = {},
  extra: Record<string, string> = {},
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...securityHeaders(isHttps),
      ...cors,
      ...extra,
    },
  });
}
