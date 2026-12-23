import { createHash, createHmac } from "node:crypto";
import type { RangeResponse, Source } from "pmtiles";
import {
  S3_ACCESS_KEY_ID,
  S3_BUCKET,
  S3_ENDPOINT,
  S3_REGION,
  S3_SECRET_ACCESS_KEY,
} from "../config";

export interface S3Config {
  endpoint: string;
  bucket: string;
  region: string;
  accessKeyId: string;
  secretAccessKey: string;
}

export function resolveS3Config(): S3Config | null {
  if (!S3_ENDPOINT || !S3_ACCESS_KEY_ID || !S3_SECRET_ACCESS_KEY || !S3_BUCKET) {
    return null;
  }
  return {
    endpoint: S3_ENDPOINT.replace(/\/+$/, ""),
    bucket: S3_BUCKET,
    region: S3_REGION || "us-east-1",
    accessKeyId: S3_ACCESS_KEY_ID,
    secretAccessKey: S3_SECRET_ACCESS_KEY,
  };
}

function sha256HexBytes(data: Uint8Array | string): string {
  return createHash("sha256").update(data).digest("hex");
}

function hmacSha256(key: Buffer | string, msg: string): Buffer {
  return createHmac("sha256", key).update(msg, "utf8").digest();
}

function encodeRfc3986(str: string): string {
  return encodeURIComponent(str).replace(
    /[!'()*]/g,
    (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`,
  );
}

function canonicalUriPath(pathname: string): string {
  return pathname
    .split("/")
    .map((seg) => encodeRfc3986(decodeURIComponent(seg)))
    .join("/");
}

function canonicalQueryString(searchParams: URLSearchParams): string {
  const pairs: Array<[string, string]> = [];
  searchParams.forEach((val, key) => {
    pairs.push([encodeRfc3986(key), encodeRfc3986(val)]);
  });
  pairs.sort((a, b) => (a[0] === b[0] ? a[1].localeCompare(b[1]) : a[0].localeCompare(b[0])));
  return pairs.map(([k, v]) => `${k}=${v}`).join("&");
}

function formatAmzDate(now = new Date()): { amzDate: string; dateStamp: string } {
  const iso = now.toISOString().replace(/[:-]|\.\d{3}/g, "");
  return {
    amzDate: iso,
    dateStamp: iso.slice(0, 8),
  };
}

/**
 * Signs an AWS Signature Version 4 path-style request against RustFS (`https://b2.imabee.com`).
 * Uses UNSIGNED-PAYLOAD for streaming/large bodies over TLS so multi-megabyte parts never double-hash in JS.
 */
export function buildSignedS3Request(
  cfg: S3Config,
  method: string,
  objectKey: string | null,
  opts: {
    query?: Record<string, string>;
    headers?: Record<string, string>;
    body?: Uint8Array | string | null;
    unsignedPayload?: boolean;
  } = {},
): { url: string; init: RequestInit } {
  const cleanKey = objectKey ? objectKey.replace(/^\/+/, "") : "";
  const rawUrl = cleanKey
    ? `${cfg.endpoint}/${cfg.bucket}/${cleanKey}`
    : `${cfg.endpoint}/${cfg.bucket}`;
  const urlObj = new URL(rawUrl);
  if (opts.query) {
    for (const [k, v] of Object.entries(opts.query)) {
      urlObj.searchParams.set(k, v);
    }
  }

  const { amzDate, dateStamp } = formatAmzDate();
  const payloadHash =
    opts.unsignedPayload || !opts.body
      ? opts.body
        ? "UNSIGNED-PAYLOAD"
        : sha256HexBytes("")
      : sha256HexBytes(opts.body);

  const headers: Record<string, string> = {
    Host: urlObj.host,
    "x-amz-date": amzDate,
    "x-amz-content-sha256": payloadHash,
    ...(opts.headers || {}),
  };

  const sortedHeaderKeys = Object.keys(headers)
    .map((k) => [k.toLowerCase(), headers[k].trim()] as const)
    .sort((a, b) => a[0].localeCompare(b[0]));

  const canonicalHeaders = sortedHeaderKeys.map(([k, v]) => `${k}:${v}\n`).join("");
  const signedHeaders = sortedHeaderKeys.map(([k]) => k).join(";");

  const canonicalReq = [
    method.toUpperCase(),
    canonicalUriPath(urlObj.pathname),
    canonicalQueryString(urlObj.searchParams),
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join("\n");

  const credentialScope = `${dateStamp}/${cfg.region}/s3/aws4_request`;
  const stringToSign = [
    "AWS4-HMAC-SHA256",
    amzDate,
    credentialScope,
    sha256HexBytes(canonicalReq),
  ].join("\n");

  const kDate = hmacSha256(`AWS4${cfg.secretAccessKey}`, dateStamp);
  const kRegion = hmacSha256(kDate, cfg.region);
  const kService = hmacSha256(kRegion, "s3");
  const kSigning = hmacSha256(kService, "aws4_request");
  const signature = createHmac("sha256", kSigning).update(stringToSign, "utf8").digest("hex");

  const outHeaders: Record<string, string> = { ...headers };
  delete outHeaders.Host;
  outHeaders.Authorization = `AWS4-HMAC-SHA256 Credential=${cfg.accessKeyId}/${credentialScope}, SignedHeaders=${signedHeaders}, Signature=${signature}`;

  const bodyInit: RequestInit["body"] =
    opts.body == null
      ? undefined
      : typeof opts.body === "string"
        ? opts.body
        : opts.body.buffer instanceof ArrayBuffer
          ? (opts.body as Uint8Array<ArrayBuffer>)
          : new Uint8Array(opts.body);

  return {
    url: urlObj.toString(),
    init: {
      method: method.toUpperCase(),
      headers: outHeaders,
      body: bodyInit,
    },
  };
}

export async function s3EnsureBucket(cfg = resolveS3Config()): Promise<boolean> {
  if (!cfg) return false;
  const head = buildSignedS3Request(cfg, "HEAD", null);
  const headRes = await fetch(head.url, head.init);
  if (headRes.status === 200) return true;
  if (headRes.status === 404) {
    const put = buildSignedS3Request(cfg, "PUT", null);
    const putRes = await fetch(put.url, put.init);
    return putRes.ok || putRes.status === 409;
  }
  return false;
}

export async function s3CheckHealth(cfg = resolveS3Config()): Promise<{
  configured: boolean;
  healthy: boolean;
  endpoint: string | null;
  bucket: string | null;
  latency_ms: number | null;
  error?: string;
}> {
  if (!cfg) {
    return {
      configured: false,
      healthy: false,
      endpoint: null,
      bucket: null,
      latency_ms: null,
    };
  }
  const t0 = performance.now();
  try {
    const req = buildSignedS3Request(cfg, "HEAD", null, {});
    const res = await fetch(req.url, { ...req.init, signal: AbortSignal.timeout(3500) });
    const ms = Math.round((performance.now() - t0) * 10) / 10;
    return {
      configured: true,
      healthy: res.status === 200,
      endpoint: cfg.endpoint,
      bucket: cfg.bucket,
      latency_ms: ms,
      ...(res.status !== 200 ? { error: `HTTP ${res.status}` } : {}),
    };
  } catch (e: any) {
    return {
      configured: true,
      healthy: false,
      endpoint: cfg.endpoint,
      bucket: cfg.bucket,
      latency_ms: Math.round((performance.now() - t0) * 10) / 10,
      error: String(e?.message ?? e),
    };
  }
}

export async function s3HeadObject(
  key: string,
  cfg = resolveS3Config(),
): Promise<{ exists: boolean; size: number; etag: string } | null> {
  if (!cfg) return null;
  const req = buildSignedS3Request(cfg, "HEAD", key);
  const res = await fetch(req.url, req.init);
  if (res.status === 404) return { exists: false, size: 0, etag: "" };
  if (!res.ok) return null;
  return {
    exists: true,
    size: Number(res.headers.get("content-length") || 0),
    etag: res.headers.get("etag") || "",
  };
}

export async function s3GetObjectBytes(
  key: string,
  cfg = resolveS3Config(),
  range?: { offset: number; length: number },
  signal?: AbortSignal,
): Promise<{ bytes: Uint8Array<ArrayBuffer>; etag: string; contentType: string } | null> {
  if (!cfg) return null;
  const headers: Record<string, string> = {};
  if (range) {
    headers.Range = `bytes=${range.offset}-${range.offset + range.length - 1}`;
  }
  const req = buildSignedS3Request(cfg, "GET", key, { headers });
  const res = await fetch(req.url, { ...req.init, signal });
  if (res.status === 404) return null;
  if (!res.ok && res.status !== 206) {
    throw new Error(`S3 GET ${key} failed with HTTP ${res.status}`);
  }
  return {
    bytes: new Uint8Array(await res.arrayBuffer()),
    etag: res.headers.get("etag") || "",
    contentType: res.headers.get("content-type") || "application/octet-stream",
  };
}

export async function s3PutObjectBytes(
  key: string,
  bytes: Uint8Array,
  contentType = "application/octet-stream",
  cfg = resolveS3Config(),
): Promise<{ etag: string }> {
  if (!cfg) throw new Error("S3 is not configured");
  const req = buildSignedS3Request(cfg, "PUT", key, {
    headers: {
      "Content-Type": contentType,
      "Content-Length": String(bytes.byteLength),
    },
    body: bytes,
    unsignedPayload: bytes.byteLength > 1024 * 1024,
  });
  const res = await fetch(req.url, req.init);
  if (!res.ok) {
    const errTxt = await res.text().catch(() => "");
    throw new Error(`S3 PUT ${key} failed (${res.status}): ${errTxt.slice(0, 240)}`);
  }
  return { etag: res.headers.get("etag") || "" };
}

export async function s3DeleteObject(key: string, cfg = resolveS3Config()): Promise<boolean> {
  if (!cfg) return false;
  const req = buildSignedS3Request(cfg, "DELETE", key);
  const res = await fetch(req.url, req.init);
  return res.ok || res.status === 204 || res.status === 404;
}

export async function s3CreateMultipartUpload(
  key: string,
  contentType: string,
  cfg: S3Config,
): Promise<string> {
  const req = buildSignedS3Request(cfg, "POST", key, {
    query: { uploads: "" },
    headers: { "Content-Type": contentType },
  });
  const res = await fetch(req.url, req.init);
  const xml = await res.text();
  if (!res.ok) {
    throw new Error(`Multipart create failed (${res.status}): ${xml.slice(0, 240)}`);
  }
  const m = xml.match(/<UploadId>([^<]+)<\/UploadId>/);
  if (!m) throw new Error("Missing UploadId in S3 CreateMultipartUpload XML");
  return m[1];
}

export async function s3UploadPart(
  key: string,
  uploadId: string,
  partNumber: number,
  bytes: Uint8Array,
  cfg: S3Config,
): Promise<string> {
  const req = buildSignedS3Request(cfg, "PUT", key, {
    query: {
      partNumber: String(partNumber),
      uploadId,
    },
    headers: { "Content-Length": String(bytes.byteLength) },
    body: bytes,
    unsignedPayload: true,
  });
  const res = await fetch(req.url, req.init);
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`UploadPart #${partNumber} failed (${res.status}): ${txt.slice(0, 200)}`);
  }
  const etag = res.headers.get("etag");
  if (!etag) throw new Error(`UploadPart #${partNumber} missing ETag`);
  return etag;
}

export async function s3CompleteMultipartUpload(
  key: string,
  uploadId: string,
  parts: Array<{ partNumber: number; etag: string }>,
  cfg: S3Config,
): Promise<void> {
  const sorted = [...parts].sort((a, b) => a.partNumber - b.partNumber);
  const xml =
    `<CompleteMultipartUpload>` +
    sorted
      .map(
        (p) =>
          `<Part><PartNumber>${p.partNumber}</PartNumber><ETag>${p.etag}</ETag></Part>`,
      )
      .join("") +
    `</CompleteMultipartUpload>`;
  const body = new TextEncoder().encode(xml);
  const req = buildSignedS3Request(cfg, "POST", key, {
    query: { uploadId },
    headers: {
      "Content-Type": "application/xml",
      "Content-Length": String(body.byteLength),
    },
    body,
  });
  const res = await fetch(req.url, req.init);
  const respXml = await res.text();
  if (!res.ok || respXml.includes("<Error>")) {
    throw new Error(`CompleteMultipartUpload failed (${res.status}): ${respXml.slice(0, 260)}`);
  }
}

/**
 * PMTiles v3 `Source` implementation backed by signed HTTP `Range` reads against NUC RustFS S3.
 */
export class S3RangeSource implements Source {
  constructor(
    private readonly cfg: S3Config,
    private readonly objectKey: string,
  ) {}

  getKey(): string {
    return `s3://${this.cfg.bucket}/${this.objectKey}`;
  }

  async getBytes(
    offset: number,
    length: number,
    signal?: AbortSignal,
    _etag?: string,
  ): Promise<RangeResponse> {
    const out = await s3GetObjectBytes(
      this.objectKey,
      this.cfg,
      { offset, length },
      signal,
    );
    if (!out) {
      throw new Error(`PMTiles S3 object not found: ${this.objectKey}`);
    }
    const copy = new ArrayBuffer(out.bytes.byteLength);
    new Uint8Array(copy).set(out.bytes);
    return {
      data: copy,
      etag: out.etag || undefined,
    };
  }
}
