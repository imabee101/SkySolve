import { createPublicKey, KeyObject, randomBytes } from "node:crypto";
import {
  DEFAULT_OIDC_CLIENT_ID,
  EXTERNAL_ISSUER_URL,
  normalizeOriginUrl,
  OIDC_AUDIENCE,
  PUBLIC_ORIGIN,
  TRUST_PROXY,
} from "../config";
import { jsonResponse } from "../http/response";
import {
  b64urlDecode,
  b64urlEncode,
  hmacBase64Url,
  safeEqualStr,
  sha256Buf,
  signJwtRs256,
  verifyJwsWithKey,
} from "./crypto";
import { AuthStateStore } from "./store";
import {
  OidcScope,
  Principal,
  StoredUser,
  SUPPORTED_SCOPES,
  UserRole,
} from "./types";

export const ACCESS_TTL_SEC = 3600;
export const ID_TOKEN_TTL_SEC = 3600;
export const REFRESH_TTL_SEC = 30 * 86400;
export const SESSION_TTL_SEC = 12 * 3600;
const CLOCK_SKEW_SEC = 30;

interface ExternalDiscoveryCache {
  issuer: string;
  jwksUri: string;
  fetchedAtMs: number;
  keysByKid: Map<string, { key: KeyObject; alg?: string }>;
  lastJwksRefreshMs: number;
}

/**
 * Single Canonical Authentication & Authorization Service:
 * - First-party Web Application: `HttpOnly; Secure; SameSite=Lax` `__Host-` session cookie + `Origin`/`Sec-Fetch-Site` CSRF guard.
 * - Native Mobile & CLI (`skysolve-ios`, `skysolve-cli`): OIDC 1.0 + OAuth 2.0 PKCE (`S256`) `Bearer` JWTs.
 * - Zero duplicated credential checks, scope evaluation, or request guards.
 */
export class AuthService {
  public readonly store: AuthStateStore;
  public readonly allowedClientIds: Set<string>;
  public readonly allowedRedirectUris: Set<string>;
  private readonly rateBuckets = new Map<string, { count: number; resetAtMs: number }>();
  private externalCache: ExternalDiscoveryCache | null = null;

  constructor(store: AuthStateStore) {
    this.store = store;
    this.allowedClientIds = new Set<string>([
      DEFAULT_OIDC_CLIENT_ID,
      "skysolve-ios",
      "skysolve-web",
      "skysolve-cli",
      ...(process.env.OIDC_ALLOWED_CLIENTS?.split(",")
        .map((s) => s.trim())
        .filter(Boolean) ?? []),
    ]);
    this.allowedRedirectUris = new Set<string>([
      "skysolve://oauth/callback",
      ...(process.env.OIDC_REDIRECT_URIS?.split(",")
        .map((s) => s.trim())
        .filter(Boolean) ?? []),
    ]);
  }

  public isExternalMode(): boolean {
    return Boolean(EXTERNAL_ISSUER_URL && EXTERNAL_ISSUER_URL !== PUBLIC_ORIGIN);
  }

  public resolvePublicOrigin(req: Request): string {
    if (PUBLIC_ORIGIN) return PUBLIC_ORIGIN;
    const url = new URL(req.url);
    let proto = url.protocol;
    let host = url.host;

    if (TRUST_PROXY) {
      const fp = req.headers.get("x-forwarded-proto")?.split(",")[0]?.trim();
      const fh = req.headers.get("x-forwarded-host")?.split(",")[0]?.trim();
      if (fp === "https" || fp === "http") proto = `${fp}:`;
      if (fh && /^[a-zA-Z0-9.-]+(?::\d{1,5})?$/.test(fh)) host = fh;
    } else {
      const h = req.headers.get("host")?.trim();
      if (h && /^[a-zA-Z0-9.\-[\]]+(?::\d{1,5})?$/.test(h)) host = h;
    }
    return `${proto}//${host}`;
  }

  public resolveIssuer(req: Request): string {
    return EXTERNAL_ISSUER_URL || this.resolvePublicOrigin(req);
  }

  public resolveExpectedAudience(req: Request): string {
    return OIDC_AUDIENCE || `${this.resolvePublicOrigin(req)}/api`;
  }

  public checkRateLimit(bucketKey: string, limitPerMin = 20): boolean {
    const now = Date.now();
    if (this.rateBuckets.size > 512) {
      for (const [k, b] of this.rateBuckets) {
        if (b.resetAtMs <= now) this.rateBuckets.delete(k);
      }
      if (this.rateBuckets.size > 2048) {
        const firstKey = this.rateBuckets.keys().next().value;
        if (firstKey) this.rateBuckets.delete(firstKey);
      }
    }
    const cur = this.rateBuckets.get(bucketKey);
    if (!cur || cur.resetAtMs <= now) {
      this.rateBuckets.set(bucketKey, { count: 1, resetAtMs: now + 60_000 });
      return true;
    }
    cur.count += 1;
    return cur.count <= limitPerMin;
  }

  public scopesForRole(role: UserRole, requestedRaw?: string | null): string[] {
    const requested = (
      requestedRaw ||
      "openid profile offline_access telemetry:write training:write training:retrain admin:manage"
    )
      .split(/\s+/)
      .filter(Boolean);
    const allowed = new Set<string>(SUPPORTED_SCOPES);
    if (role !== "admin") {
      allowed.delete("training:retrain");
      allowed.delete("admin:manage");
    }
    const valid = requested.filter((s) => allowed.has(s));
    if (!valid.includes("openid")) valid.unshift("openid");
    if (valid.includes("training:write") && !valid.includes("telemetry:write")) {
      valid.push("telemetry:write");
    }
    if (valid.includes("telemetry:write") && !valid.includes("training:write")) {
      valid.push("training:write");
    }
    return Array.from(new Set(valid));
  }

  // -------------------------------------------------------------------------
  // Canonical First-Party `__Host-` HttpOnly Cookie Session & CSRF Protection
  // -------------------------------------------------------------------------
  public cookieName(isHttps: boolean): string {
    return isHttps ? "__Host-skysolve_oidc" : "skysolve_oidc";
  }

  public makeSessionCookie(user: StoredUser, isHttps: boolean): string {
    const exp = Math.floor(Date.now() / 1000) + SESSION_TTL_SEC;
    const ep = user.sessionEpoch ?? 1;
    const data = b64urlEncode(JSON.stringify({ sub: user.sub, u: user.username, ep, exp }));
    const sig = hmacBase64Url(this.store.state.csrfSecretHex, `sess.${data}`);
    const attrs = isHttps
      ? `Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${SESSION_TTL_SEC}`
      : `Path=/; HttpOnly; SameSite=Lax; Max-Age=${SESSION_TTL_SEC}`;
    return `${this.cookieName(isHttps)}=${data}.${sig}; ${attrs}`;
  }

  public clearSessionCookie(isHttps: boolean): string {
    return `${this.cookieName(isHttps)}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax${isHttps ? "; Secure" : ""}`;
  }

  public readSessionUser(req: Request, isHttps: boolean): StoredUser | null {
    const raw = req.headers.get("cookie");
    if (!raw) return null;
    const target = this.cookieName(isHttps);
    for (const part of raw.split(";")) {
      const idx = part.indexOf("=");
      if (idx <= 0) continue;
      if (part.slice(0, idx).trim() !== target) continue;
      const v = part.slice(idx + 1).trim();
      const dot = v.indexOf(".");
      if (dot <= 0) return null;
      const data = v.slice(0, dot);
      const sig = v.slice(dot + 1);
      const expected = hmacBase64Url(this.store.state.csrfSecretHex, `sess.${data}`);
      if (!safeEqualStr(sig, expected)) return null;
      try {
        const parsed = JSON.parse(b64urlDecode(data).toString("utf8"));
        const now = Math.floor(Date.now() / 1000);
        if (typeof parsed?.exp !== "number" || parsed.exp <= now) return null;
        const user = this.store.state.users[String(parsed.u || "").toLowerCase()];
        if (
          user &&
          !user.disabled &&
          user.sub === parsed.sub &&
          (user.sessionEpoch ?? 1) === (parsed.ep ?? 1)
        ) {
          return user;
        }
      } catch {}
    }
    return null;
  }

  public verifySameOriginMutation(req: Request, publicOrigin: string): boolean {
    const method = req.method.toUpperCase();
    if (method === "GET" || method === "HEAD" || method === "OPTIONS") return true;
    const fetchSite = req.headers.get("sec-fetch-site");
    if (fetchSite && fetchSite !== "same-origin" && fetchSite !== "none") {
      return false;
    }
    const origin = req.headers.get("origin");
    if (origin && origin !== publicOrigin) {
      return false;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // Canonical OAuth2 / OIDC JWT Minting & Verification
  // -------------------------------------------------------------------------
  public mintTokens(params: {
    issuer: string;
    audience: string;
    clientId: string;
    familyId: string;
    user: StoredUser;
    scope: string;
    authTime: number;
    nonce?: string;
    issueRefresh: boolean;
  }) {
    const now = Math.floor(Date.now() / 1000);
    const jti = b64urlEncode(randomBytes(18));
    const accessExp = now + ACCESS_TTL_SEC;

    const accessToken = signJwtRs256(
      this.store.activeKey.priv,
      { alg: "RS256", typ: "at+jwt", kid: this.store.activeKey.kid },
      {
        iss: params.issuer,
        sub: params.user.sub,
        aud: params.audience,
        client_id: params.clientId,
        preferred_username: params.user.username,
        role: params.user.role,
        scope: params.scope,
        fam: params.familyId,
        iat: now,
        nbf: now,
        exp: accessExp,
        jti,
      },
    );

    const atHash = b64urlEncode(sha256Buf(accessToken).subarray(0, 16));
    const scopes = params.scope.split(" ");
    const idPayload: Record<string, unknown> = {
      iss: params.issuer,
      sub: params.user.sub,
      aud: params.clientId,
      iat: now,
      exp: now + ID_TOKEN_TTL_SEC,
      auth_time: params.authTime,
      at_hash: atHash,
    };
    if (scopes.includes("profile")) {
      idPayload.preferred_username = params.user.username;
      idPayload.name = params.user.name;
      idPayload.role = params.user.role;
    }
    if (params.nonce) idPayload.nonce = params.nonce;

    const idToken = scopes.includes("openid")
      ? signJwtRs256(
          this.store.activeKey.priv,
          { alg: "RS256", typ: "JWT", kid: this.store.activeKey.kid },
          idPayload,
        )
      : undefined;

    let refreshToken: string | undefined;
    if (params.issueRefresh) {
      refreshToken = `skrt_${b64urlEncode(randomBytes(32))}`;
      const refreshHash = sha256Buf(refreshToken).toString("hex");
      this.store.state.refreshTokens[refreshHash] = {
        familyId: params.familyId,
        sub: params.user.sub,
        username: params.user.username,
        name: params.user.name,
        role: params.user.role,
        clientId: params.clientId,
        scope: params.scope,
        issuer: params.issuer,
        authTime: params.authTime,
        lastAccessJti: jti,
        lastAccessExp: accessExp,
        consumed: false,
        exp: now + REFRESH_TTL_SEC,
      };
      this.store.persist();
    }

    return { accessToken, accessJti: jti, accessExp, idToken, refreshToken };
  }

  private async fetchExternalJwks(
    issuerUrl: string,
    forceRefresh = false,
  ): Promise<ExternalDiscoveryCache> {
    const nowMs = Date.now();
    if (
      this.externalCache &&
      this.externalCache.issuer === issuerUrl &&
      nowMs - this.externalCache.fetchedAtMs < 600_000 &&
      (!forceRefresh || nowMs - this.externalCache.lastJwksRefreshMs < 15_000)
    ) {
      return this.externalCache;
    }

    let jwksUri = this.externalCache?.jwksUri;
    if (!jwksUri || nowMs - (this.externalCache?.fetchedAtMs ?? 0) >= 600_000) {
      const discRes = await fetch(`${issuerUrl}/.well-known/openid-configuration`, {
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(6000),
      });
      if (!discRes.ok) throw new Error(`OIDC discovery HTTP ${discRes.status}`);
      const disc = (await discRes.json()) as Record<string, unknown>;
      if (typeof disc.issuer !== "string" || normalizeOriginUrl(disc.issuer) !== issuerUrl) {
        throw new Error("OIDC discovery issuer mismatch");
      }
      if (typeof disc.jwks_uri !== "string") throw new Error("Missing jwks_uri");
      jwksUri = disc.jwks_uri;
    }

    const jwksRes = await fetch(jwksUri, {
      headers: { Accept: "application/json" },
      signal: AbortSignal.timeout(6000),
    });
    if (!jwksRes.ok) throw new Error(`JWKS HTTP ${jwksRes.status}`);
    const jwksDoc = (await jwksRes.json()) as { keys?: Array<Record<string, unknown>> };
    const map = new Map<string, { key: KeyObject; alg?: string }>();
    for (const jwk of jwksDoc.keys ?? []) {
      if (jwk.use && jwk.use !== "sig") continue;
      try {
        const keyObj = createPublicKey({ key: jwk as any, format: "jwk" });
        const kid = typeof jwk.kid === "string" ? jwk.kid : "default";
        const alg = typeof jwk.alg === "string" ? jwk.alg : undefined;
        map.set(kid, { key: keyObj, alg });
      } catch {}
    }
    if (map.size === 0) throw new Error("No signing keys in JWKS");

    this.externalCache = {
      issuer: issuerUrl,
      jwksUri,
      fetchedAtMs: nowMs,
      keysByKid: map,
      lastJwksRefreshMs: nowMs,
    };
    return this.externalCache;
  }

  public async verifyAccessToken(
    token: string,
    req: Request,
    checkAudience = true,
  ): Promise<Principal | null> {
    const parts = token.split(".");
    if (parts.length !== 3) return null;
    const [hB64, pB64, sB64] = parts;

    let hdr: Record<string, unknown>;
    let claims: Record<string, unknown>;
    let sigBuf: Buffer;
    try {
      hdr = JSON.parse(b64urlDecode(hB64).toString("utf8"));
      claims = JSON.parse(b64urlDecode(pB64).toString("utf8"));
      sigBuf = b64urlDecode(sB64);
    } catch {
      return null;
    }

    const alg = typeof hdr.alg === "string" ? hdr.alg : "";
    const kid = typeof hdr.kid === "string" ? hdr.kid : "default";
    const signingInput = Buffer.from(`${hB64}.${pB64}`, "utf8");
    const expectedIssuer = this.resolveIssuer(req);

    if (this.isExternalMode()) {
      try {
        let cache = await this.fetchExternalJwks(expectedIssuer, false);
        let entry =
          cache.keysByKid.get(kid) ??
          (cache.keysByKid.size === 1 ? [...cache.keysByKid.values()][0] : undefined);
        if (!entry) {
          cache = await this.fetchExternalJwks(expectedIssuer, true);
          entry = cache.keysByKid.get(kid);
        }
        if (!entry || (entry.alg && entry.alg !== alg)) return null;
        if (!verifyJwsWithKey(alg, signingInput, sigBuf, entry.key)) return null;
      } catch {
        return null;
      }
    } else {
      if (alg !== "RS256") return null;
      const pubKey = this.store.verifyKeys.get(kid);
      if (!pubKey || !verifyJwsWithKey("RS256", signingInput, sigBuf, pubKey)) return null;
    }

    const nowSec = Math.floor(Date.now() / 1000);
    if (typeof claims.iss !== "string" || normalizeOriginUrl(claims.iss) !== expectedIssuer) {
      return null;
    }
    if (typeof claims.sub !== "string" || !claims.sub) return null;
    if (typeof claims.exp !== "number" || claims.exp + CLOCK_SKEW_SEC <= nowSec) return null;
    if (typeof claims.nbf === "number" && claims.nbf - CLOCK_SKEW_SEC > nowSec) return null;

    if (!this.isExternalMode()) {
      const jti = typeof claims.jti === "string" ? claims.jti : "";
      const fam = typeof claims.fam === "string" ? claims.fam : "";
      if (!jti || this.store.state.revokedJtis[jti]) return null;
      if (fam && this.store.state.revokedFamilies[fam]) return null;
    }

    if (checkAudience) {
      const expectedAud = this.resolveExpectedAudience(req);
      const audList = Array.isArray(claims.aud)
        ? claims.aud.map(String)
        : typeof claims.aud === "string"
          ? [claims.aud]
          : [];
      const audMatches =
        audList.includes(expectedAud) ||
        audList.includes(DEFAULT_OIDC_CLIENT_ID) ||
        (OIDC_AUDIENCE ? audList.includes(OIDC_AUDIENCE) : false);
      if (!audMatches) return null;
    }

    const scopes = new Set<string>();
    if (typeof claims.scope === "string") {
      for (const s of claims.scope.split(/\s+/)) if (s) scopes.add(s);
    }
    const username =
      (typeof claims.preferred_username === "string" && claims.preferred_username) ||
      (typeof claims.username === "string" && claims.username) ||
      claims.sub;
    const role: UserRole =
      claims.role === "admin" ||
      scopes.has("admin:manage") ||
      scopes.has("training:retrain")
        ? "admin"
        : "contributor";

    return {
      issuer: claims.iss,
      subject: claims.sub,
      username,
      role,
      scopes,
      authMethod: "bearer",
      clientId: typeof claims.client_id === "string" ? claims.client_id : undefined,
      jti: typeof claims.jti === "string" ? claims.jti : undefined,
    };
  }

  // -------------------------------------------------------------------------
  // Unified Request Guard (`HttpOnly` Web Session OR OAuth2 `Bearer` Token)
  // -------------------------------------------------------------------------
  public async authorize(
    req: Request,
    requiredScope?: OidcScope | "admin",
    cors: Record<string, string> = {},
  ): Promise<{ ok: true; principal: Principal } | { ok: false; response: Response }> {
    const publicOrigin = this.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");
    const issuer = this.resolveIssuer(req);

    const authHdr = req.headers.get("authorization") || "";
    let principal: Principal | null = null;

    if (authHdr.toLowerCase().startsWith("bearer ")) {
      const token = authHdr.slice(7).trim();
      principal = token ? await this.verifyAccessToken(token, req, true) : null;
    } else {
      const sessUser = this.readSessionUser(req, isHttps);
      if (sessUser) {
        if (!this.verifySameOriginMutation(req, publicOrigin)) {
          return {
            ok: false,
            response: jsonResponse(
              { ok: false, error: "csrf_rejected", error_description: "Cross-origin mutation denied" },
              403,
              isHttps,
              cors,
            ),
          };
        }
        principal = {
          issuer,
          subject: sessUser.sub,
          username: sessUser.username,
          role: sessUser.role,
          scopes: new Set(this.scopesForRole(sessUser.role)),
          authMethod: "session",
        };
      }
    }

    if (!principal) {
      return {
        ok: false,
        response: jsonResponse(
          {
            ok: false,
            error: "authentication_required",
            error_description: "Sign in required",
            discovery_url: `${issuer}/.well-known/openid-configuration`,
          },
          401,
          isHttps,
          cors,
          { "WWW-Authenticate": `Bearer realm="SkySolve", issuer="${issuer}"` },
        ),
      };
    }

    if (requiredScope === "admin" && principal.role !== "admin") {
      return {
        ok: false,
        response: jsonResponse(
          { ok: false, error: "forbidden", error_description: "Administrator role required" },
          403,
          isHttps,
          cors,
        ),
      };
    }

    if (requiredScope && requiredScope !== "admin" && !principal.scopes.has(requiredScope)) {
      return {
        ok: false,
        response: jsonResponse(
          {
            ok: false,
            error: "insufficient_scope",
            error_description: `Missing required permission '${requiredScope}'`,
          },
          403,
          isHttps,
          cors,
        ),
      };
    }

    return { ok: true, principal };
  }

  // -------------------------------------------------------------------------
  // First-Party Web Session API (`/api/auth/session|login|logout|config`)
  // -------------------------------------------------------------------------
  public async handleWebAuthApi(
    req: Request,
    cors: Record<string, string>,
    clientIp: string,
  ): Promise<Response | null> {
    const url = new URL(req.url);
    const path = url.pathname;
    const publicOrigin = this.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");
    const issuer = this.resolveIssuer(req);

    if (path === "/api/auth/config" && req.method === "GET") {
      return jsonResponse(
        {
          ok: true,
          mode: this.isExternalMode() ? "external" : "builtin",
          issuer,
          discovery_url: `${issuer}/.well-known/openid-configuration`,
          client_id: DEFAULT_OIDC_CLIENT_ID,
          audience: this.resolveExpectedAudience(req),
          redirect_uri: "skysolve://oauth/callback",
          scopes: [...SUPPORTED_SCOPES],
          api_origin: publicOrigin,
        },
        200,
        isHttps,
        cors,
      );
    }

    if (path === "/api/auth/session" && req.method === "GET") {
      const user = this.readSessionUser(req, isHttps);
      return jsonResponse(
        {
          ok: true,
          authenticated: Boolean(user),
          user: user
            ? {
                sub: user.sub,
                username: user.username,
                role: user.role,
                scopes: this.scopesForRole(user.role),
              }
            : null,
        },
        200,
        isHttps,
        cors,
      );
    }

    if (path === "/api/auth/login" && req.method === "POST") {
      if (!this.verifySameOriginMutation(req, publicOrigin)) {
        return jsonResponse({ ok: false, error: "csrf_rejected" }, 403, isHttps, cors);
      }
      if (!this.checkRateLimit(`weblogin:${clientIp}`, 15)) {
        return jsonResponse(
          { ok: false, error: "rate_limited", error_description: "Too many sign-in attempts. Try again in 60 seconds." },
          429,
          isHttps,
          cors,
        );
      }
      let body: any;
      try {
        body = await req.json();
      } catch {
        return jsonResponse({ ok: false, error: "invalid_request" }, 400, isHttps, cors);
      }
      const username = typeof body?.username === "string" ? body.username : "";
      const password = typeof body?.password === "string" ? body.password : "";
      const user = this.store.verifyCredentials(username, password);
      if (!user) {
        return jsonResponse(
          { ok: false, error: "invalid_credentials", error_description: "Invalid username or password." },
          401,
          isHttps,
          cors,
        );
      }
      return jsonResponse(
        {
          ok: true,
          authenticated: true,
          user: {
            sub: user.sub,
            username: user.username,
            role: user.role,
            scopes: this.scopesForRole(user.role),
          },
        },
        200,
        isHttps,
        cors,
        { "Set-Cookie": this.makeSessionCookie(user, isHttps) },
      );
    }

    if (path === "/api/auth/token" && req.method === "POST") {
      if (!this.checkRateLimit(`mobiletoken:${clientIp}`, 15)) {
        return jsonResponse(
          {
            ok: false,
            error: "rate_limited",
            error_description: "Too many sign-in attempts. Try again in 60 seconds.",
          },
          429,
          isHttps,
          cors,
        );
      }
      let body: any;
      try {
        body = await req.json();
      } catch {
        return jsonResponse({ ok: false, error: "invalid_request" }, 400, isHttps, cors);
      }
      const username = typeof body?.username === "string" ? body.username : "";
      const password = typeof body?.password === "string" ? body.password : "";
      const clientId =
        typeof body?.client_id === "string" && this.allowedClientIds.has(body.client_id)
          ? body.client_id
          : DEFAULT_OIDC_CLIENT_ID;
      const user = this.store.verifyCredentials(username, password);
      if (!user) {
        return jsonResponse(
          {
            ok: false,
            error: "invalid_credentials",
            error_description: "Invalid username or password.",
          },
          401,
          isHttps,
          cors,
        );
      }

      const nowSec = Math.floor(Date.now() / 1000);
      const grantedScopes = this.scopesForRole(user.role);
      const scopeStr = grantedScopes.join(" ");
      const familyId = `fam_${b64urlEncode(randomBytes(15))}`;
      const minted = this.mintTokens({
        issuer,
        audience: this.resolveExpectedAudience(req),
        clientId,
        familyId,
        user,
        scope: scopeStr,
        authTime: nowSec,
        issueRefresh: true,
      });

      return jsonResponse(
        {
          ok: true,
          access_token: minted.accessToken,
          token_type: "Bearer",
          expires_in: ACCESS_TTL_SEC,
          refresh_token: minted.refreshToken,
          id_token: minted.idToken,
          scope: scopeStr,
          issuer,
          token_endpoint: `${issuer}/oauth/token`,
          revocation_endpoint: `${issuer}/oauth/revoke`,
          user: {
            sub: user.sub,
            username: user.username,
            role: user.role,
          },
        },
        200,
        isHttps,
        cors,
      );
    }

    if (path === "/api/auth/logout" && req.method === "POST") {
      if (!this.verifySameOriginMutation(req, publicOrigin)) {
        return jsonResponse({ ok: false, error: "csrf_rejected" }, 403, isHttps, cors);
      }
      return jsonResponse(
        { ok: true, authenticated: false },
        200,
        isHttps,
        cors,
        { "Set-Cookie": this.clearSessionCookie(isHttps) },
      );
    }

    return null;
  }
}
