import { existsSync } from "node:fs";
import { OidcProtocolAdapter } from "./auth/oidc-protocol";
import { AuthService } from "./auth/service";
import { Principal, UserRole } from "./auth/types";
import { PNT_BIN, TRAIN_BIN } from "./config";
import {
  buildCorsHeaders,
  jsonResponse,
  logEvent,
  resolveClientIp,
} from "./http/response";
import {
  computeDatasetMetrics,
  deleteCaptureRecordByFile,
  getCaptureRecordByFile,
  getCaptureStats,
  ingestRawDngPayload,
  ingestSkyPackPayload,
  listCaptureRecords,
} from "./services/captures";
import { inspectModelWithRust, queryGpuHardware } from "./services/engine";
import { openSseStream } from "./services/events";
import {
  getGazetteerStats,
  reverseGeocode,
  searchGazetteer,
} from "./services/geocode";
import {
  deleteCoverageLayer,
  getPublicCoveragePayload,
  ingestAtlasLayer,
  ingestOsmLayer,
  listCoverageLayers,
} from "./services/layers";
import { buildAppleCaMobileconfig } from "./services/pki";
import {
  deleteRegionalPmtilesPack,
  getTileEngineStatus,
  ingestRegionalPmtilesPack,
  serveGlyphRangeHttp,
  serveSpriteAssetHttp,
  serveTerrainTileHttp,
  serveVectorTileHttp,
} from "./services/tiles";
import {
  activateModelBySha,
  currentModelMetadata,
  getActiveJobId,
  listJobs,
  listModelArtifacts,
  readJobById,
  readLatestJob,
  startRetrainJob,
} from "./services/training";

const CONSUMER_STATIC_ASSETS = new Set([
  "index.html",
  "sw.js",
  "maplibre-worker.js",
  "rtl-text.js",
  "icon.svg",
  "manifest.webmanifest",
]);

const CONSUMER_SPA_PATHS = new Set(["/", "/index.html", "/oauth/callback"]);

async function parseSkyPackUploadRequest(req: Request): Promise<
  | {
      ok: true;
      skypackBytes: Uint8Array;
      dngBytes: Uint8Array | null;
      weatherHint: string;
      clientTelemetry: Record<string, any> | null;
      expectedSha?: string;
    }
  | { ok: false; error: string }
> {
  const ct = (req.headers.get("content-type") || "").toLowerCase();
  let skypackBytes: Uint8Array;
  let dngBytes: Uint8Array | null = null;
  let weatherHint = req.headers.get("x-skysolve-weather") || "";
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
      return { ok: false, error: "Malformed JSON body" };
    }
    if (typeof body?.skypack_b64 !== "string") {
      return { ok: false, error: "Missing skypack_b64" };
    }
    skypackBytes = new Uint8Array(Buffer.from(body.skypack_b64, "base64"));
    if (typeof body?.dng_b64 === "string" && body.dng_b64.length > 0) {
      dngBytes = new Uint8Array(Buffer.from(body.dng_b64, "base64"));
    }
    if (typeof body?.weather === "string" && !weatherHint) {
      weatherHint = body.weather;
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

  return {
    ok: true,
    skypackBytes,
    dngBytes,
    weatherHint,
    clientTelemetry,
    expectedSha,
  };
}

function serveModelBinaryResponse(
  req: Request,
  isHttps: boolean,
  cors: Record<string, string>,
  isPublicCache: boolean,
): Response {
  const model = currentModelMetadata();
  if (!model) {
    return jsonResponse({ ok: false, error: "model_not_available" }, 404, isHttps, cors);
  }
  const etag = `"${model.sha256}"`;
  if (req.headers.get("if-none-match") === etag) {
    return new Response(null, { status: 304, headers: { ETag: etag, ...cors } });
  }
  const headers: Record<string, string> = {
    "Content-Type": "application/octet-stream",
    "Cache-Control": isPublicCache ? "public, no-cache" : "private, no-cache",
    ETag: etag,
    "X-SkySolve-Model-SHA256": model.sha256,
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(Bun.file(model.path), { status: 200, headers });
}

async function handleTelemetrySkyPack(
  req: Request,
  principal: Principal,
  isHttps: boolean,
  cors: Record<string, string>,
): Promise<Response> {
  const parsed = await parseSkyPackUploadRequest(req);
  if (!parsed.ok) {
    return jsonResponse({ ok: false, error: parsed.error }, 400, isHttps, cors);
  }

  const res = await ingestSkyPackPayload({
    skypackBytes: parsed.skypackBytes,
    dngBytes: parsed.dngBytes,
    expectedSha: parsed.expectedSha,
    weatherHint: parsed.weatherHint,
    clientTelemetry: parsed.clientTelemetry,
    username: principal.username,
    subject: principal.subject,
    issuer: principal.issuer,
  });

  if (!res.ok) {
    return jsonResponse(
      { ok: false, error: res.error, error_description: res.error_description },
      res.status,
      isHttps,
      cors,
    );
  }

  logEvent("info", "skypack_ingested", {
    file: res.body.saved_file,
    user: principal.username,
    auto_regime: res.body.auto_regime,
    eval_error_m: res.body.blind_eval?.eval_error_m,
  });

  // Contributors receive a clean minimal sync acknowledgment without global dataset internals
  if (principal.role !== "admin") {
    return jsonResponse(
      {
        ok: true,
        synced: true,
        sha256: res.body.sha256,
        deduplicated: res.body.deduplicated,
        auto_regime: res.body.auto_regime,
      },
      200,
      isHttps,
      cors,
    );
  }

  return jsonResponse(res.body, 200, isHttps, cors);
}

function htmlSecurityHeaders(isHttps: boolean, noStore: boolean): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": noStore ? "private, no-store" : "no-cache",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy":
      "geolocation=(), microphone=(), camera=(self), accelerometer=(self), gyroscope=(self)",
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return headers;
}

export function createHttpHandler(auth: AuthService) {
  const oidcProtocol = new OidcProtocolAdapter(auth);

  return async function handleHttpRequest(
    req: Request,
    srv: { requestIP(req: Request): { address: string } | null },
  ): Promise<Response> {
    const url = new URL(req.url);
    const path = url.pathname;
    const publicOrigin = auth.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");
    const cors = buildCorsHeaders(req, publicOrigin);
    const clientIp = resolveClientIp(req, srv);

    // -------------------------------------------------------------------------
    // 1. Apple PKI Trust Profile & Readiness Probe
    // -------------------------------------------------------------------------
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
      return jsonResponse(
        {
          ok: pntReady,
          pnt_binary_ready: pntReady,
          trainer_binary_ready: trainReady,
          oidc_mode: auth.isExternalMode() ? "external" : "builtin",
          oidc_ready: auth.isExternalMode() || auth.store.hasConfiguredUsers(),
        },
        pntReady ? 200 : 503,
        isHttps,
        cors,
      );
    }

    // -------------------------------------------------------------------------
    // 2. OIDC 1.0 / OAuth 2.0 Protocol Endpoints (for native iOS & CLI clients)
    // -------------------------------------------------------------------------
    const oidcResp = await oidcProtocol.handle(req, cors, clientIp);
    if (oidcResp) {
      logEvent("info", "oidc_request", {
        ip: clientIp,
        method: req.method,
        path,
        status: oidcResp.status,
      });
      return oidcResp;
    }

    // -------------------------------------------------------------------------
    // 3. Application API (`/api/*`)
    // -------------------------------------------------------------------------
    if (path.startsWith("/api/")) {
      if (req.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: cors });
      }

      // 3a. Web Session Auth Endpoints (`/api/auth/*`)
      const webAuthResp = await auth.handleWebAuthApi(req, cors, clientIp);
      if (webAuthResp) return webAuthResp;

      const isGetOrHead = req.method === "GET" || req.method === "HEAD";

      // 3b. Public Read-Only Silent Background Sync Endpoints (Consumer Web & iOS)
      if (path === "/api/public/model" && isGetOrHead) {
        return serveModelBinaryResponse(req, isHttps, cors, true);
      }

      if (path === "/api/public/coverage" && isGetOrHead) {
        const latParam = url.searchParams.get("lat");
        const lonParam = url.searchParams.get("lon");
        const lat = latParam !== null ? Number(latParam) : null;
        const lon = lonParam !== null ? Number(lonParam) : null;
        const { etag, body } = getPublicCoveragePayload(lat, lon);
        if (req.headers.get("if-none-match") === etag) {
          return new Response(null, { status: 304, headers: { ETag: etag, ...cors } });
        }
        return jsonResponse(body, 200, isHttps, cors, {
          ETag: etag,
          "Cache-Control": "public, no-cache",
        });
      }

      if (path.startsWith("/api/public/tiles/") && isGetOrHead) {
        const sub = path.slice("/api/public/tiles/".length);
        const vecMatch = sub.match(/^vector\/(\d+)\/(\d+)\/(\d+)\.mvt$/);
        if (vecMatch) {
          return serveVectorTileHttp(
            req,
            Number(vecMatch[1]),
            Number(vecMatch[2]),
            Number(vecMatch[3]),
            isHttps,
            cors,
          );
        }
        const demMatch = sub.match(/^terrain\/(\d+)\/(\d+)\/(\d+)\.(?:webp|png)$/);
        if (demMatch) {
          return serveTerrainTileHttp(
            req,
            Number(demMatch[1]),
            Number(demMatch[2]),
            Number(demMatch[3]),
            isHttps,
            cors,
          );
        }
        const fontMatch = sub.match(/^fonts\/([^/]+)\/([^/]+)\.pbf$/);
        if (fontMatch) {
          return serveGlyphRangeHttp(
            req,
            fontMatch[1],
            fontMatch[2],
            isHttps,
            cors,
          );
        }
        if (sub.startsWith("sprites/")) {
          return serveSpriteAssetHttp(
            req,
            sub.slice("sprites/".length),
            isHttps,
            cors,
          );
        }
        return jsonResponse({ ok: false, error: "invalid_tile_route" }, 404, isHttps, cors);
      }

      if (path === "/api/public/geocode" && isGetOrHead) {
        const q = url.searchParams.get("q") || "";
        const latParam = url.searchParams.get("lat");
        const lonParam = url.searchParams.get("lon");
        const limitParam = Number(url.searchParams.get("limit") || 8);
        const lat = latParam !== null ? Number(latParam) : null;
        const lon = lonParam !== null ? Number(lonParam) : null;
        const results = searchGazetteer(q, lat, lon, limitParam);
        return jsonResponse(
          { ok: true, results },
          200,
          isHttps,
          cors,
          { "Cache-Control": "public, max-age=300" },
        );
      }

      if (path === "/api/public/geocode/reverse" && isGetOrHead) {
        const lat = Number(url.searchParams.get("lat"));
        const lon = Number(url.searchParams.get("lon"));
        if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
          return jsonResponse({ ok: false, error: "invalid_coordinates" }, 400, isHttps, cors);
        }
        return jsonResponse(
          reverseGeocode(lat, lon),
          200,
          isHttps,
          cors,
          { "Cache-Control": "public, max-age=300" },
        );
      }

      // 3c. Authenticated Telemetry & Sync Status Endpoints (`contributor` | `admin`)
      if (path === "/api/status" && req.method === "GET") {
        const guard = await auth.authorize(req, undefined, cors);
        if (!guard.ok) return guard.response;
        const model = currentModelMetadata();

        if (guard.principal.role !== "admin") {
          return jsonResponse(
            {
              ok: true,
              server: "SkySolve",
              version: "2.2.0",
              oidc_issuer: guard.principal.issuer,
              authenticated_user: guard.principal.username,
              role: guard.principal.role,
              latest_model: model
                ? { sha256: model.sha256, bytes: model.bytes, updated_at: model.updated_at }
                : null,
            },
            200,
            isHttps,
            cors,
          );
        }

        const stats = getCaptureStats();
        const activeId = getActiveJobId();
        const latestJob = activeId ? readJobById(activeId) : readLatestJob();
        return jsonResponse(
          {
            ok: true,
            server: "SkySolve",
            version: "2.2.0",
            oidc_issuer: guard.principal.issuer,
            authenticated_user: guard.principal.username,
            subject: guard.principal.subject,
            role: guard.principal.role,
            scopes: [...guard.principal.scopes],
            captures_count: stats.count,
            total_bytes: stats.totalBytes,
            training_active: activeId !== null,
            active_job_id: activeId,
            latest_job: latestJob,
            latest_model: model
              ? { sha256: model.sha256, bytes: model.bytes, updated_at: model.updated_at }
              : null,
          },
          200,
          isHttps,
          cors,
        );
      }

      if (path === "/api/models/latest" && req.method === "GET") {
        const guard = await auth.authorize(req, undefined, cors);
        if (!guard.ok) return guard.response;
        return serveModelBinaryResponse(req, isHttps, cors, false);
      }

      if (
        (path === "/api/telemetry/skypack" || path === "/api/training/skypack") &&
        req.method === "POST"
      ) {
        const guard = await auth.authorize(req, "training:write", cors);
        if (!guard.ok) return guard.response;
        return handleTelemetrySkyPack(req, guard.principal, isHttps, cors);
      }

      // 3d. Strict Admin Zone (`/api/admin/*`) — Every endpoint requires `role === "admin"`
      if (path.startsWith("/api/admin/")) {
        const guard = await auth.authorize(req, "admin", cors);
        if (!guard.ok) return guard.response;

        if (path === "/api/admin/events" && req.method === "GET") {
          return openSseStream(req, isHttps, cors);
        }

        if (path === "/api/admin/overview" && req.method === "GET") {
          const captures = listCaptureRecords(150);
          const stats = getCaptureStats();
          const metrics = computeDatasetMetrics(captures);
          const activeModel = currentModelMetadata();
          const [gpu, modelInspection, tileStatus] = await Promise.all([
            queryGpuHardware(),
            inspectModelWithRust(activeModel?.path),
            getTileEngineStatus(),
          ]);
          const activeId = getActiveJobId();
          const layers = listCoverageLayers();

          return jsonResponse(
            {
              ok: true,
              user: {
                username: guard.principal.username,
                role: guard.principal.role,
                scopes: [...guard.principal.scopes],
                auth_method: guard.principal.authMethod,
              },
              storage_bytes: stats.totalBytes,
              dataset: metrics,
              gpu,
              active_model: activeModel
                ? {
                    ...activeModel,
                    inspection: modelInspection,
                  }
                : null,
              models: listModelArtifacts(),
              training_active: activeId !== null,
              active_job_id: activeId,
              jobs: listJobs(20),
              layers,
              tiles: {
                ...tileStatus,
                gazetteer: getGazetteerStats(),
              },
              captures: captures.slice(0, 100),
            },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/tiles/status" && req.method === "GET") {
          const tileStatus = await getTileEngineStatus();
          return jsonResponse(
            {
              ok: true,
              tiles: {
                ...tileStatus,
                gazetteer: getGazetteerStats(),
              },
            },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/captures" && req.method === "GET") {
          const stats = getCaptureStats();
          const captures = listCaptureRecords(200);
          return jsonResponse(
            {
              ok: true,
              count: stats.count,
              total_bytes: stats.totalBytes,
              dataset: computeDatasetMetrics(captures),
              captures,
            },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/captures/skypack" && req.method === "POST") {
          return handleTelemetrySkyPack(req, guard.principal, isHttps, cors);
        }

        if (path === "/api/admin/captures/dng" && req.method === "POST") {
          const dngBytes = new Uint8Array(await req.arrayBuffer());
          const expectedSha = req.headers
            .get("x-skysolve-content-sha256")
            ?.trim()
            .toLowerCase();
          const res = ingestRawDngPayload({
            dngBytes,
            expectedSha,
            weatherHint: req.headers.get("x-skysolve-weather") || "raw_dng",
          });
          if (!res.ok) {
            return jsonResponse({ ok: false, error: res.error }, res.status, isHttps, cors);
          }
          logEvent("info", "dng_ingested", {
            file: res.body.saved_file,
            user: guard.principal.username,
          });
          return jsonResponse(res.body, 200, isHttps, cors);
        }

        if (path.startsWith("/api/admin/captures/")) {
          const fileId = decodeURIComponent(path.slice("/api/admin/captures/".length));
          if (req.method === "GET") {
            const rec = getCaptureRecordByFile(fileId);
            if (!rec) {
              return jsonResponse({ ok: false, error: "capture_not_found" }, 404, isHttps, cors);
            }
            return jsonResponse({ ok: true, capture: rec }, 200, isHttps, cors);
          }
          if (req.method === "DELETE") {
            const deleted = deleteCaptureRecordByFile(fileId);
            if (!deleted) {
              return jsonResponse({ ok: false, error: "capture_not_found" }, 404, isHttps, cors);
            }
            logEvent("info", "admin_capture_deleted", {
              actor: guard.principal.username,
              file: fileId,
            });
            return jsonResponse({ ok: true, deleted: fileId }, 200, isHttps, cors);
          }
        }

        if (path === "/api/admin/training/retrain" && req.method === "POST") {
          const activeId = getActiveJobId();
          if (activeId) {
            return jsonResponse(
              { ok: false, error: "training_in_progress", job_id: activeId },
              409,
              isHttps,
              cors,
            );
          }
          const job = startRetrainJob(guard.principal.username, guard.principal.subject);
          logEvent("info", "training_job_started", {
            job_id: job.job_id,
            user: guard.principal.username,
          });
          return jsonResponse(
            { ok: true, started: true, job_id: job.job_id, status: job.status },
            202,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/training/jobs" && req.method === "GET") {
          return jsonResponse(
            { ok: true, active_job_id: getActiveJobId(), jobs: listJobs(25) },
            200,
            isHttps,
            cors,
          );
        }

        if (path.startsWith("/api/admin/training/jobs/") && req.method === "GET") {
          const job = readJobById(path.slice("/api/admin/training/jobs/".length));
          if (!job) {
            return jsonResponse({ ok: false, error: "job_not_found" }, 404, isHttps, cors);
          }
          return jsonResponse({ ok: true, job }, 200, isHttps, cors);
        }

        if (path === "/api/admin/models" && req.method === "GET") {
          const active = currentModelMetadata();
          const inspection = await inspectModelWithRust(active?.path);
          return jsonResponse(
            {
              ok: true,
              active: active ? { ...active, inspection } : null,
              models: listModelArtifacts(),
            },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/models/download" && req.method === "GET") {
          return serveModelBinaryResponse(req, isHttps, cors, false);
        }

        if (path === "/api/admin/models/activate" && req.method === "POST") {
          const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
          const sha = String(body.sha256 || "");
          const activated = activateModelBySha(sha);
          if (!activated) {
            return jsonResponse(
              { ok: false, error: "model_not_found", error_description: "Model SHA-256 not found." },
              404,
              isHttps,
              cors,
            );
          }
          logEvent("info", "admin_model_activated", {
            actor: guard.principal.username,
            sha256: activated.sha256,
          });
          return jsonResponse({ ok: true, active_model: activated }, 200, isHttps, cors);
        }

        if (path === "/api/admin/layers" && req.method === "GET") {
          return jsonResponse(
            { ok: true, layers: listCoverageLayers() },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/layers/osm" && req.method === "POST") {
          try {
            const name =
              req.headers.get("x-skysolve-layer-name") ||
              url.searchParams.get("name") ||
              "Street coverage";
            const xmlBytes = new Uint8Array(await req.arrayBuffer());
            const layer = ingestOsmLayer({
              name,
              xmlBytes,
              uploadedBy: guard.principal.username,
            });
            logEvent("info", "admin_osm_layer_ingested", {
              actor: guard.principal.username,
              id: layer.id,
              ways: layer.feature_count,
            });
            return jsonResponse({ ok: true, layer }, 200, isHttps, cors);
          } catch (e: any) {
            return jsonResponse(
              { ok: false, error: "invalid_osm", error_description: String(e?.message ?? e) },
              400,
              isHttps,
              cors,
            );
          }
        }

        if (path === "/api/admin/layers/atlas" && req.method === "POST") {
          try {
            const name =
              req.headers.get("x-skysolve-layer-name") ||
              url.searchParams.get("name") ||
              "Scene atlas";
            const atlasBytes = new Uint8Array(await req.arrayBuffer());
            const layer = ingestAtlasLayer({
              name,
              atlasBytes,
              uploadedBy: guard.principal.username,
            });
            logEvent("info", "admin_atlas_layer_ingested", {
              actor: guard.principal.username,
              id: layer.id,
              views: layer.feature_count,
            });
            return jsonResponse({ ok: true, layer }, 200, isHttps, cors);
          } catch (e: any) {
            return jsonResponse(
              { ok: false, error: "invalid_atlas", error_description: String(e?.message ?? e) },
              400,
              isHttps,
              cors,
            );
          }
        }

        if (path === "/api/admin/layers/pmtiles" && req.method === "POST") {
          try {
            const name =
              req.headers.get("x-skysolve-layer-name") ||
              url.searchParams.get("name") ||
              "Regional PMTiles pack";
            const pmtilesBytes = new Uint8Array(await req.arrayBuffer());
            const pack = await ingestRegionalPmtilesPack({
              name,
              pmtilesBytes,
              uploadedBy: guard.principal.username,
            });
            logEvent("info", "admin_pmtiles_pack_ingested", {
              actor: guard.principal.username,
              id: pack.id,
              bytes: pack.bytes,
              max_zoom: pack.max_zoom,
            });
            return jsonResponse({ ok: true, pack }, 200, isHttps, cors);
          } catch (e: any) {
            return jsonResponse(
              {
                ok: false,
                error: "invalid_pmtiles",
                error_description: String(e?.message ?? e),
              },
              400,
              isHttps,
              cors,
            );
          }
        }

        if (path.startsWith("/api/admin/layers/") && req.method === "DELETE") {
          const id = decodeURIComponent(path.slice("/api/admin/layers/".length));
          const deleted = id.startsWith("pmtiles_")
            ? await deleteRegionalPmtilesPack(id)
            : deleteCoverageLayer(id);
          if (!deleted) {
            return jsonResponse({ ok: false, error: "layer_not_found" }, 404, isHttps, cors);
          }
          logEvent("info", "admin_layer_deleted", {
            actor: guard.principal.username,
            id,
          });
          return jsonResponse({ ok: true, deleted: id }, 200, isHttps, cors);
        }

        if (path === "/api/admin/users" && req.method === "GET") {
          return jsonResponse(
            {
              ok: true,
              active_kid: auth.store.activeKey.kid,
              jwks_count: auth.store.publicJwks.length,
              users: auth.store.listUsers(),
            },
            200,
            isHttps,
            cors,
          );
        }

        if (path === "/api/admin/users" && req.method === "POST") {
          let body: any;
          try {
            body = await req.json();
          } catch {
            return jsonResponse({ ok: false, error: "invalid_json" }, 400, isHttps, cors);
          }
          try {
            const role: UserRole = body?.role === "contributor" ? "contributor" : "admin";
            const created = auth.store.upsertUser(
              String(body?.username || ""),
              String(body?.password || ""),
              role,
            );
            logEvent("info", "admin_user_upserted", {
              actor: guard.principal.username,
              target: created.username,
              role: created.role,
            });
            return jsonResponse({ ok: true, user: created }, 200, isHttps, cors);
          } catch (e: any) {
            return jsonResponse(
              { ok: false, error: "validation_failed", error_description: String(e?.message ?? e) },
              400,
              isHttps,
              cors,
            );
          }
        }

        if (
          (path === "/api/admin/users/status" || path === "/api/admin/users/disable") &&
          req.method === "POST"
        ) {
          const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
          const target = String(body.username || "").trim();
          const disabled =
            path === "/api/admin/users/disable" ? true : Boolean(body.disabled);
          if (disabled && target.toLowerCase() === guard.principal.username.toLowerCase()) {
            return jsonResponse(
              {
                ok: false,
                error: "cannot_disable_self",
                error_description: "Cannot disable your own active account.",
              },
              400,
              isHttps,
              cors,
            );
          }
          const ok = auth.store.setUserDisabled(target, disabled);
          if (ok) {
            logEvent("info", "admin_user_status_changed", {
              actor: guard.principal.username,
              target,
              disabled,
            });
          }
          return jsonResponse({ ok, disabled }, ok ? 200 : 404, isHttps, cors);
        }

        if (path === "/api/admin/keys/rotate" && req.method === "POST") {
          const kid = auth.store.rotateSigningKey();
          logEvent("info", "admin_key_rotated", { actor: guard.principal.username, kid });
          return jsonResponse({ ok: true, active_kid: kid }, 200, isHttps, cors);
        }
      }

      return jsonResponse({ ok: false, error: "not_found" }, 404, isHttps, cors);
    }

    // -------------------------------------------------------------------------
    // 4. Dedicated Admin & Analytics Console (`/admin`)
    // -------------------------------------------------------------------------
    if (path === "/admin" || path === "/admin/" || path.startsWith("/admin/")) {
      if (!existsSync("dist/admin.html")) {
        return new Response("Admin bundle missing", { status: 503 });
      }
      return new Response(Bun.file("dist/admin.html"), {
        status: 200,
        headers: htmlSecurityHeaders(isHttps, true),
      });
    }

    // -------------------------------------------------------------------------
    // 5. Consumer Map Application (`/` & offline PWA static assets)
    // -------------------------------------------------------------------------
    const name = CONSUMER_SPA_PATHS.has(path) ? "index.html" : path.slice(1);
    if (!CONSUMER_STATIC_ASSETS.has(name)) {
      return new Response("Not found", { status: 404 });
    }
    const mimeType = name.endsWith(".html")
      ? "text/html; charset=utf-8"
      : name.endsWith(".js")
        ? "application/javascript; charset=utf-8"
        : name.endsWith(".svg")
          ? "image/svg+xml"
          : name.endsWith(".webmanifest")
            ? "application/manifest+json; charset=utf-8"
            : "application/octet-stream";
    const headers: Record<string, string> = {
      "Content-Type": mimeType,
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
      headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
    }
    return new Response(Bun.file("dist/" + name), { headers });
  };
}
