import { randomBytes } from "node:crypto";
import { jsonResponse, securityHeaders } from "../http/response";
import {
  b64urlEncode,
  escapeHtml,
  hmacBase64Url,
  safeEqualStr,
  sha256Buf,
} from "./crypto";
import { ACCESS_TTL_SEC, AuthService, REFRESH_TTL_SEC } from "./service";
import { StoredUser, SUPPORTED_SCOPES } from "./types";

const AUTH_CODE_TTL_SEC = 90;

interface PendingAuthCode {
  code: string;
  clientId: string;
  redirectUri: string;
  codeChallenge: string;
  scope: string;
  nonce?: string;
  user: StoredUser;
  issuer: string;
  authTime: number;
  expiresAt: number;
}

interface ConsumedCodeGrant {
  familyId: string;
  accessJti: string;
  accessExp: number;
  expiresAt: number;
}

/**
 * RFC-compliant OpenID Connect 1.0 & OAuth 2.0 PKCE (`S256`) wire protocol adapter
 * for native mobile (`skysolve-ios` via `ASWebAuthenticationSession`) and CLI loopback clients.
 * Delegates all credential verification, session cookies, and JWT signing to `AuthService`.
 */
export class OidcProtocolAdapter {
  private readonly auth: AuthService;
  private readonly pendingCodes = new Map<string, PendingAuthCode>();
  private readonly consumedCodes = new Map<string, ConsumedCodeGrant>();

  constructor(auth: AuthService) {
    this.auth = auth;
  }

  private isAllowedRedirectUri(redirectUri: string, publicOrigin: string): boolean {
    if (this.auth.allowedRedirectUris.has(redirectUri)) return true;
    if (
      redirectUri === `${publicOrigin}/oauth/callback` ||
      redirectUri === `${publicOrigin}/` ||
      redirectUri === publicOrigin
    ) {
      return true;
    }
    try {
      const u = new URL(redirectUri);
      if (
        u.protocol === "http:" &&
        (u.hostname === "127.0.0.1" || u.hostname === "localhost" || u.hostname === "[::1]") &&
        u.pathname === "/oauth/callback" &&
        !u.hash
      ) {
        return true;
      }
    } catch {}
    return false;
  }

  private signCsrf(binding: string, tsSec: number): string {
    return `${tsSec}.${hmacBase64Url(this.auth.store.state.csrfSecretHex, `${tsSec}.${binding}`)}`;
  }

  private verifyCsrf(token: string, binding: string): boolean {
    const dot = token.indexOf(".");
    if (dot <= 0) return false;
    const ts = Number(token.slice(0, dot));
    const now = Math.floor(Date.now() / 1000);
    if (!Number.isFinite(ts) || Math.abs(now - ts) > 900) return false;
    return safeEqualStr(token, this.signCsrf(binding, ts));
  }

  private async parseFormOrJson(req: Request): Promise<URLSearchParams> {
    const ct = (req.headers.get("content-type") || "").toLowerCase();
    if (ct.includes("application/json")) {
      const obj = (await req.json()) as Record<string, unknown>;
      const sp = new URLSearchParams();
      for (const [k, v] of Object.entries(obj || {})) {
        if (v !== undefined && v !== null) sp.set(k, String(v));
      }
      return sp;
    }
    return new URLSearchParams(await req.text());
  }

  private parseClientId(req: Request, params: URLSearchParams): string {
    const authHdr = req.headers.get("authorization") || "";
    if (authHdr.toLowerCase().startsWith("basic ")) {
      try {
        const decoded = Buffer.from(authHdr.slice(6).trim(), "base64").toString("utf8");
        const colon = decoded.indexOf(":");
        if (colon >= 0) return decodeURIComponent(decoded.slice(0, colon));
      } catch {}
    }
    return params.get("client_id") || "";
  }

  private pruneCodes(nowSec: number): void {
    for (const [c, p] of this.pendingCodes.entries()) {
      if (p.expiresAt <= nowSec) this.pendingCodes.delete(c);
    }
    for (const [c, g] of this.consumedCodes.entries()) {
      if (g.expiresAt <= nowSec) this.consumedCodes.delete(c);
    }
    this.auth.store.pruneExpired(nowSec);
  }

  public async handle(
    req: Request,
    cors: Record<string, string>,
    clientIp: string,
  ): Promise<Response | null> {
    const url = new URL(req.url);
    const path = url.pathname;
    const isOidcRoute =
      path === "/.well-known/openid-configuration" ||
      path === "/.well-known/jwks.json" ||
      (path.startsWith("/oauth/") && path !== "/oauth/callback");
    if (!isOidcRoute) return null;

    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: cors });
    }

    const publicOrigin = this.auth.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");

    if (this.auth.isExternalMode()) {
      const ext = this.auth.resolveIssuer(req);
      return jsonResponse(
        {
          error: "external_oidc_configured",
          issuer: ext,
          discovery_url: `${ext}/.well-known/openid-configuration`,
        },
        404,
        isHttps,
        cors,
      );
    }

    const nowSec = Math.floor(Date.now() / 1000);
    this.pruneCodes(nowSec);
    const issuer = publicOrigin;
    const issuerHost = new URL(issuer).host;
    const audience = this.auth.resolveExpectedAudience(req);

    if (path === "/.well-known/openid-configuration" && req.method === "GET") {
      return jsonResponse(
        {
          issuer,
          authorization_endpoint: `${issuer}/oauth/authorize`,
          token_endpoint: `${issuer}/oauth/token`,
          userinfo_endpoint: `${issuer}/oauth/userinfo`,
          jwks_uri: `${issuer}/.well-known/jwks.json`,
          revocation_endpoint: `${issuer}/oauth/revoke`,
          end_session_endpoint: `${issuer}/oauth/logout`,
          response_types_supported: ["code"],
          response_modes_supported: ["query"],
          grant_types_supported: ["authorization_code", "refresh_token"],
          subject_types_supported: ["public"],
          id_token_signing_alg_values_supported: ["RS256"],
          token_endpoint_auth_methods_supported: ["none", "client_secret_post", "client_secret_basic"],
          code_challenge_methods_supported: ["S256"],
          scopes_supported: [...SUPPORTED_SCOPES],
          claims_supported: [
            "iss",
            "sub",
            "aud",
            "exp",
            "nbf",
            "iat",
            "auth_time",
            "nonce",
            "at_hash",
            "preferred_username",
            "name",
            "role",
            "scope",
          ],
          authorization_response_iss_parameter_supported: true,
        },
        200,
        isHttps,
        cors,
      );
    }

    if (path === "/.well-known/jwks.json" && req.method === "GET") {
      return jsonResponse({ keys: this.auth.store.publicJwks }, 200, isHttps, cors);
    }

    if (path === "/oauth/authorize" && (req.method === "GET" || req.method === "POST")) {
      const params = req.method === "GET" ? url.searchParams : await this.parseFormOrJson(req);
      const responseType = params.get("response_type") || "";
      const clientId = params.get("client_id") || "";
      const redirectUri = params.get("redirect_uri") || "";
      const state = params.get("state") || "";
      const nonce = params.get("nonce") || "";
      const prompt = params.get("prompt") || "";
      const codeChallenge = params.get("code_challenge") || "";
      const codeChallengeMethod = params.get("code_challenge_method") || "";
      const requestedScope = params.get("scope") || [...SUPPORTED_SCOPES].join(" ");

      if (!this.auth.allowedClientIds.has(clientId)) {
        return this.renderFatalError(`Unregistered OAuth client_id '${clientId}'.`, isHttps);
      }
      if (!this.isAllowedRedirectUri(redirectUri, publicOrigin)) {
        return this.renderFatalError(`Unregistered redirect_uri '${redirectUri}'.`, isHttps);
      }
      if (responseType !== "code") {
        return this.redirectError(redirectUri, "unsupported_response_type", "response_type=code required", state, issuer, isHttps);
      }
      if (codeChallengeMethod !== "S256" || !/^[A-Za-z0-9\-_]{43,128}$/.test(codeChallenge)) {
        return this.redirectError(redirectUri, "invalid_request", "PKCE S256 required", state, issuer, isHttps);
      }
      if (!this.auth.store.hasConfiguredUsers()) {
        return this.renderFatalError("No operator accounts provisioned.", isHttps, 503);
      }

      const csrfBinding = `${clientId}|${redirectUri}|${codeChallenge}|${state}|${nonce}`;
      const sessionUser = prompt === "login" ? null : this.auth.readSessionUser(req, isHttps);

      if (req.method === "GET") {
        if (prompt === "none") {
          if (!sessionUser) {
            return this.redirectError(redirectUri, "login_required", "Sign in required", state, issuer, isHttps);
          }
          return this.issueCodeRedirect(sessionUser, clientId, redirectUri, codeChallenge, requestedScope, state, nonce, issuer, isHttps, null);
        }
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: requestedScope,
          state,
          nonce,
          codeChallenge,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser,
        });
      }

      if (!this.auth.checkRateLimit(`authz:${clientIp}`, 15)) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: requestedScope,
          state,
          nonce,
          codeChallenge,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser: null,
          errorMessage: "Too many attempts. Wait 60 seconds.",
          status: 429,
        });
      }

      if (!this.verifyCsrf(params.get("csrf_token") || "", csrfBinding)) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: requestedScope,
          state,
          nonce,
          codeChallenge,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser,
          errorMessage: "Session form expired. Please try again.",
          status: 400,
        });
      }

      let authedUser: StoredUser | null = null;
      let setCookie: string | null = null;
      if (params.get("auth_mode") === "session") {
        authedUser = this.auth.readSessionUser(req, isHttps);
      } else {
        authedUser = this.auth.store.verifyCredentials(
          params.get("username") || "",
          params.get("password") || "",
        );
        if (authedUser) {
          setCookie = this.auth.makeSessionCookie(authedUser, isHttps);
        }
      }

      if (!authedUser) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: requestedScope,
          state,
          nonce,
          codeChallenge,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser: null,
          errorMessage: "Invalid username or password.",
          status: 401,
        });
      }

      return this.issueCodeRedirect(
        authedUser,
        clientId,
        redirectUri,
        codeChallenge,
        requestedScope,
        state,
        nonce,
        issuer,
        isHttps,
        setCookie,
      );
    }

    if (path === "/oauth/token" && req.method === "POST") {
      if (!this.auth.checkRateLimit(`token:${clientIp}`, 30)) {
        return jsonResponse({ error: "temporarily_unavailable" }, 429, isHttps, cors);
      }
      const params = await this.parseFormOrJson(req);
      const grantType = params.get("grant_type") || "";
      const clientId = this.parseClientId(req, params);
      if (!this.auth.allowedClientIds.has(clientId)) {
        return jsonResponse({ error: "invalid_client" }, 401, isHttps, cors);
      }

      if (grantType === "authorization_code") {
        const code = params.get("code") || "";
        const redirectUri = params.get("redirect_uri") || "";
        const codeVerifier = params.get("code_verifier") || "";

        const replayed = this.consumedCodes.get(code);
        if (replayed) {
          this.auth.store.state.revokedFamilies[replayed.familyId] = nowSec + REFRESH_TTL_SEC;
          this.auth.store.state.revokedJtis[replayed.accessJti] = replayed.accessExp;
          this.auth.store.persist();
          this.consumedCodes.delete(code);
          return jsonResponse({ error: "invalid_grant", error_description: "Code already consumed" }, 400, isHttps, cors);
        }

        const pending = this.pendingCodes.get(code);
        this.pendingCodes.delete(code);
        if (!pending || pending.expiresAt <= nowSec) {
          return jsonResponse({ error: "invalid_grant", error_description: "Code invalid or expired" }, 400, isHttps, cors);
        }
        if (pending.clientId !== clientId || pending.redirectUri !== redirectUri) {
          return jsonResponse({ error: "invalid_grant", error_description: "Client or redirect mismatch" }, 400, isHttps, cors);
        }
        if (!/^[A-Za-z0-9\-._~]{43,128}$/.test(codeVerifier)) {
          return jsonResponse({ error: "invalid_grant", error_description: "Invalid PKCE verifier" }, 400, isHttps, cors);
        }
        if (!safeEqualStr(b64urlEncode(sha256Buf(codeVerifier)), pending.codeChallenge)) {
          return jsonResponse({ error: "invalid_grant", error_description: "PKCE verification failed" }, 400, isHttps, cors);
        }

        const familyId = `fam_${b64urlEncode(randomBytes(15))}`;
        const wantRefresh = pending.scope.split(" ").includes("offline_access");
        const minted = this.auth.mintTokens({
          issuer: pending.issuer,
          audience,
          clientId: pending.clientId,
          familyId,
          user: pending.user,
          scope: pending.scope,
          authTime: pending.authTime,
          nonce: pending.nonce,
          issueRefresh: wantRefresh,
        });

        this.consumedCodes.set(code, {
          familyId,
          accessJti: minted.accessJti,
          accessExp: minted.accessExp,
          expiresAt: nowSec + 300,
        });

        return jsonResponse(
          {
            access_token: minted.accessToken,
            token_type: "Bearer",
            expires_in: ACCESS_TTL_SEC,
            scope: pending.scope,
            ...(minted.idToken ? { id_token: minted.idToken } : {}),
            ...(minted.refreshToken ? { refresh_token: minted.refreshToken } : {}),
          },
          200,
          isHttps,
          cors,
        );
      }

      if (grantType === "refresh_token") {
        const rawRt = params.get("refresh_token") || "";
        const rtHash = sha256Buf(rawRt).toString("hex");
        const stored = this.auth.store.state.refreshTokens[rtHash];
        if (!rawRt || !stored || stored.exp <= nowSec || stored.clientId !== clientId) {
          return jsonResponse({ error: "invalid_grant" }, 400, isHttps, cors);
        }

        if (stored.consumed || this.auth.store.state.revokedFamilies[stored.familyId]) {
          this.auth.store.state.revokedFamilies[stored.familyId] = stored.exp;
          this.auth.store.state.revokedJtis[stored.lastAccessJti] = stored.lastAccessExp;
          for (const [h, rec] of Object.entries(this.auth.store.state.refreshTokens)) {
            if (rec.familyId === stored.familyId) {
              this.auth.store.state.revokedJtis[rec.lastAccessJti] = rec.lastAccessExp;
              delete this.auth.store.state.refreshTokens[h];
            }
          }
          this.auth.store.persist();
          return jsonResponse({ error: "invalid_grant", error_description: "Token reuse detected" }, 400, isHttps, cors);
        }

        const liveUser = this.auth.store.findActiveUserBySub(stored.sub);
        if (!liveUser) {
          delete this.auth.store.state.refreshTokens[rtHash];
          this.auth.store.persist();
          return jsonResponse({ error: "invalid_grant" }, 400, isHttps, cors);
        }

        stored.consumed = true;
        const normScope = this.auth.scopesForRole(liveUser.role, stored.scope).join(" ");
        const minted = this.auth.mintTokens({
          issuer,
          audience,
          clientId: stored.clientId,
          familyId: stored.familyId,
          user: liveUser,
          scope: normScope,
          authTime: stored.authTime,
          issueRefresh: true,
        });

        return jsonResponse(
          {
            access_token: minted.accessToken,
            token_type: "Bearer",
            expires_in: ACCESS_TTL_SEC,
            scope: normScope,
            ...(minted.idToken ? { id_token: minted.idToken } : {}),
            ...(minted.refreshToken ? { refresh_token: minted.refreshToken } : {}),
          },
          200,
          isHttps,
          cors,
        );
      }

      return jsonResponse({ error: "unsupported_grant_type" }, 400, isHttps, cors);
    }

    if (path === "/oauth/userinfo" && (req.method === "GET" || req.method === "POST")) {
      const authHdr = req.headers.get("authorization") || "";
      const tok = authHdr.toLowerCase().startsWith("bearer ") ? authHdr.slice(7).trim() : "";
      const principal = tok ? await this.auth.verifyAccessToken(tok, req, false) : null;
      if (!principal || !principal.scopes.has("openid")) {
        return jsonResponse({ error: "invalid_token" }, 401, isHttps, cors, {
          "WWW-Authenticate": 'Bearer realm="SkySolve", error="invalid_token"',
        });
      }
      return jsonResponse(
        {
          sub: principal.subject,
          preferred_username: principal.username,
          name: principal.username,
          role: principal.role,
          scope: [...principal.scopes].join(" "),
        },
        200,
        isHttps,
        cors,
      );
    }

    if (path === "/oauth/revoke" && req.method === "POST") {
      const params = await this.parseFormOrJson(req);
      const token = params.get("token") || "";
      if (token.startsWith("skrt_")) {
        const h = sha256Buf(token).toString("hex");
        const rec = this.auth.store.state.refreshTokens[h];
        if (rec) {
          this.auth.store.state.revokedFamilies[rec.familyId] = rec.exp;
          this.auth.store.state.revokedJtis[rec.lastAccessJti] = rec.lastAccessExp;
          delete this.auth.store.state.refreshTokens[h];
          this.auth.store.persist();
        }
      } else if (token.includes(".")) {
        const principal = await this.auth.verifyAccessToken(token, req, false);
        if (principal?.jti) {
          this.auth.store.state.revokedJtis[principal.jti] = nowSec + ACCESS_TTL_SEC + 60;
          this.auth.store.persist();
        }
      }
      return jsonResponse({ ok: true }, 200, isHttps, cors);
    }

    if (path === "/oauth/logout" && (req.method === "GET" || req.method === "POST")) {
      const postRedirect = url.searchParams.get("post_logout_redirect_uri");
      const headers: Record<string, string> = {
        "Cache-Control": "no-store",
        "Set-Cookie": this.auth.clearSessionCookie(isHttps),
        ...securityHeaders(isHttps),
      };
      if (postRedirect && this.isAllowedRedirectUri(postRedirect, publicOrigin)) {
        return new Response(null, { status: 303, headers: { ...headers, Location: postRedirect } });
      }
      return jsonResponse({ ok: true, logged_out: true }, 200, isHttps, cors, headers);
    }

    return jsonResponse({ error: "not_found" }, 404, isHttps, cors);
  }

  private redirectError(
    redirectUri: string,
    error: string,
    desc: string,
    state: string,
    issuer: string,
    isHttps: boolean,
  ): Response {
    const u = new URL(redirectUri);
    u.searchParams.set("error", error);
    u.searchParams.set("error_description", desc);
    u.searchParams.set("iss", issuer);
    if (state) u.searchParams.set("state", state);
    return new Response(null, {
      status: 303,
      headers: { Location: u.toString(), "Cache-Control": "no-store", ...securityHeaders(isHttps) },
    });
  }

  private issueCodeRedirect(
    user: StoredUser,
    clientId: string,
    redirectUri: string,
    codeChallenge: string,
    requestedScope: string,
    state: string,
    nonce: string,
    issuer: string,
    isHttps: boolean,
    setCookie: string | null,
  ): Response {
    const nowSec = Math.floor(Date.now() / 1000);
    const code = b64urlEncode(randomBytes(32));
    const grantedScope = this.auth.scopesForRole(user.role, requestedScope).join(" ");
    this.pendingCodes.set(code, {
      code,
      clientId,
      redirectUri,
      codeChallenge,
      scope: grantedScope,
      nonce: nonce || undefined,
      user,
      issuer,
      authTime: nowSec,
      expiresAt: nowSec + AUTH_CODE_TTL_SEC,
    });

    const dest = new URL(redirectUri);
    dest.searchParams.set("code", code);
    dest.searchParams.set("iss", issuer);
    if (state) dest.searchParams.set("state", state);

    const headers: Record<string, string> = {
      Location: dest.toString(),
      "Cache-Control": "no-store",
      ...securityHeaders(isHttps),
    };
    if (setCookie) headers["Set-Cookie"] = setCookie;
    return new Response(null, { status: 303, headers });
  }

  private renderAuthorizePage(opts: {
    issuerHost: string;
    isHttps: boolean;
    clientId: string;
    redirectUri: string;
    scope: string;
    state: string;
    nonce: string;
    codeChallenge: string;
    csrfToken: string;
    sessionUser: StoredUser | null;
    errorMessage?: string;
    status?: number;
  }): Response {
    const cspNonce = randomBytes(16).toString("base64");
    const csp = [
      "default-src 'none'",
      "connect-src 'self'",
      `style-src 'nonce-${cspNonce}'`,
      `script-src 'nonce-${cspNonce}' 'strict-dynamic'`,
      "frame-ancestors 'none'",
      "base-uri 'none'",
      "object-src 'none'",
    ].join("; ");

    const hiddenInputs = `
      <input type="hidden" name="response_type" value="code">
      <input type="hidden" name="client_id" value="${escapeHtml(opts.clientId)}">
      <input type="hidden" name="redirect_uri" value="${escapeHtml(opts.redirectUri)}">
      <input type="hidden" name="scope" value="${escapeHtml(opts.scope)}">
      <input type="hidden" name="state" value="${escapeHtml(opts.state)}">
      <input type="hidden" name="nonce" value="${escapeHtml(opts.nonce)}">
      <input type="hidden" name="code_challenge" value="${escapeHtml(opts.codeChallenge)}">
      <input type="hidden" name="code_challenge_method" value="S256">
      <input type="hidden" name="csrf_token" value="${escapeHtml(opts.csrfToken)}">
    `;

    const errorBanner = opts.errorMessage
      ? `<div class="alert" role="alert">${escapeHtml(opts.errorMessage)}</div>`
      : "";

    const sessionBlock = opts.sessionUser
      ? `<form method="POST" action="/oauth/authorize">${hiddenInputs}<input type="hidden" name="auth_mode" value="session"><button type="submit" class="primary">Continue as ${escapeHtml(opts.sessionUser.username)}</button></form><div class="div">or use another account</div>`
      : "";

    const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>Sign in · SkySolve</title>
<style nonce="${cspNonce}">
:root{color-scheme:light dark;--bg:#f5f7f9;--card:#fff;--ink:#111827;--muted:#6b7280;--bdr:#e5e7eb;--acc:#1a73e8;--err-bg:#fef2f2;--err:#b91c1c}
@media(prefers-color-scheme:dark){:root{--bg:#0f1419;--card:#182028;--ink:#f3f4f6;--muted:#9ca3af;--bdr:#2d3748;--acc:#3b82f6;--err-bg:#3b1619;--err:#fca5a5}}
*{box-sizing:border-box}body{margin:0;min-height:100dvh;font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink);display:flex;justify-content:center;align-items:flex-start;padding:max(24px,env(safe-area-inset-top)) 16px}
main{width:100%;max-width:380px;background:var(--card);border:1px solid var(--bdr);border-radius:16px;padding:24px;box-shadow:0 8px 24px #00000012}
h1{margin:0 0 4px;font-size:1.2rem}.sub{margin:0 0 18px;font-size:.86rem;color:var(--muted)}
.alert{background:var(--err-bg);color:var(--err);padding:10px 12px;border-radius:10px;font-size:.86rem;margin-bottom:14px}
.field{margin-bottom:14px}label{display:block;font-size:.82rem;font-weight:600;margin-bottom:5px}
.pw{display:flex;gap:8px}input{width:100%;padding:10px 12px;font-size:1rem;border-radius:10px;border:1px solid var(--bdr);background:transparent;color:var(--ink)}
button.toggle{padding:10px 12px;border-radius:10px;border:1px solid var(--bdr);background:transparent;color:var(--ink);font-weight:600;cursor:pointer}
button.primary{width:100%;padding:11px 16px;border:0;border-radius:10px;background:var(--acc);color:#fff;font-size:.96rem;font-weight:600;cursor:pointer}
.div{text-align:center;margin:14px 0;font-size:.8rem;color:var(--muted)}
</style></head><body><main>
<h1>Sign in to SkySolve</h1><p class="sub">${escapeHtml(opts.issuerHost)}</p>
${errorBanner}${sessionBlock}
<form method="POST" action="/oauth/authorize">${hiddenInputs}<input type="hidden" name="auth_mode" value="password">
<div class="field"><label for="username">Username</label><input type="text" id="username" name="username" autocomplete="username" spellcheck="false" autocorrect="off" autocapitalize="none" enterkeyhint="next" required></div>
<div class="field"><label for="current-password">Password</label><div class="pw"><input type="password" id="current-password" name="password" autocomplete="current-password" enterkeyhint="done" required><button type="button" id="tpw" class="toggle" aria-controls="current-password" aria-pressed="false">Show</button></div></div>
<button type="submit" class="primary">Sign In</button></form></main>
<script nonce="${cspNonce}">const b=document.getElementById("tpw"),p=document.getElementById("current-password");if(b&&p)b.addEventListener("click",()=>{const s=p.type==="password";p.type=s?"text":"password";b.setAttribute("aria-pressed",String(s));b.textContent=s?"Hide":"Show"});</script>
</body></html>`;

    return new Response(html, {
      status: opts.status ?? 200,
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        "Content-Security-Policy": csp,
        "X-Frame-Options": "DENY",
        "Cross-Origin-Resource-Policy": "same-origin",
        ...securityHeaders(opts.isHttps),
      },
    });
  }

  private renderFatalError(msg: string, isHttps: boolean, status = 400): Response {
    return new Response(
      `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Sign-in Error</title></head><body><main><h1>Authentication Error</h1><p>${escapeHtml(msg)}</p></main></body></html>`,
      {
        status,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
          "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
          "X-Frame-Options": "DENY",
          ...securityHeaders(isHttps),
        },
      },
    );
  }
}
