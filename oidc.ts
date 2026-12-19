import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import {
  createHash,
  createHmac,
  createPrivateKey,
  createPublicKey,
  createSign,
  generateKeyPairSync,
  KeyObject,
  randomBytes,
  scryptSync,
  timingSafeEqual,
  verify as cryptoVerify,
} from "node:crypto";

export type OidcScope =
  | "openid"
  | "profile"
  | "offline_access"
  | "training:write"
  | "training:retrain";

export type UserRole = "admin" | "contributor";

export interface VerifiedAccessPrincipal {
  issuer: string;
  subject: string;
  username: string;
  scopes: Set<string>;
  clientId?: string;
  jti?: string;
}

interface StoredUser {
  sub: string;
  username: string;
  name: string;
  role: UserRole;
  saltHex: string;
  hashHex: string;
  disabled?: boolean;
  createdAt: number;
}

interface SigningKeyRecord {
  kid: string;
  alg: "RS256";
  privatePem: string;
  publicPem: string;
  active: boolean;
  createdAt: number;
}

interface StoredRefreshRecord {
  familyId: string;
  sub: string;
  username: string;
  name: string;
  role: UserRole;
  clientId: string;
  scope: string;
  issuer: string;
  authTime: number;
  lastAccessJti: string;
  lastAccessExp: number;
  consumed: boolean;
  exp: number;
}

interface PersistedOidcState {
  version: 2;
  keys: SigningKeyRecord[];
  csrfSecretHex: string;
  users: Record<string, StoredUser>;
  refreshTokens: Record<string, StoredRefreshRecord>;
  revokedJtis: Record<string, number>;
  revokedFamilies: Record<string, number>;
}

interface PendingAuthCode {
  code: string;
  clientId: string;
  redirectUri: string;
  codeChallenge: string;
  codeChallengeMethod: "S256";
  scope: string;
  nonce?: string;
  sub: string;
  username: string;
  name: string;
  role: UserRole;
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

interface ExternalDiscoveryCache {
  issuer: string;
  jwksUri: string;
  authorizationEndpoint: string;
  tokenEndpoint: string;
  userinfoEndpoint?: string;
  revocationEndpoint?: string;
  fetchedAtMs: number;
  keysByKid: Map<string, { key: KeyObject; alg?: string }>;
  lastJwksRefreshMs: number;
}

const ACCESS_TTL_SEC = 3600;
const ID_TOKEN_TTL_SEC = 3600;
const REFRESH_TTL_SEC = 30 * 86400;
const AUTH_CODE_TTL_SEC = 90;
const SSO_SESSION_TTL_SEC = 12 * 3600;
const CLOCK_SKEW_SEC = 30;
const SCRYPT_OPTS = { N: 16384, r: 8, p: 1 };

export const SUPPORTED_SCOPES: readonly OidcScope[] = [
  "openid",
  "profile",
  "offline_access",
  "training:write",
  "training:retrain",
];

function b64urlEncode(buf: Buffer | Uint8Array | string): string {
  const b = typeof buf === "string" ? Buffer.from(buf, "utf8") : Buffer.from(buf);
  return b
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

function b64urlDecode(input: string): Buffer {
  const norm = input.replace(/-/g, "+").replace(/_/g, "/");
  const pad = norm.length % 4 === 0 ? "" : "=".repeat(4 - (norm.length % 4));
  return Buffer.from(norm + pad, "base64");
}

function sha256Buf(data: string | Buffer | Uint8Array): Buffer {
  return createHash("sha256").update(data).digest();
}

function safeEqualStr(a: string, b: string): boolean {
  const ba = Buffer.from(a, "utf8");
  const bb = Buffer.from(b, "utf8");
  if (ba.length !== bb.length) return false;
  return timingSafeEqual(ba, bb);
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function atomicWrite600(targetPath: string, content: string) {
  const tmpPath = `${targetPath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  writeFileSync(tmpPath, content, { encoding: "utf8", mode: 0o600 });
  try {
    chmodSync(tmpPath, 0o600);
  } catch {}
  renameSync(tmpPath, targetPath);
}

function normalizeOriginUrl(raw: string): string {
  const u = new URL(raw.trim());
  if (u.protocol !== "https:" && u.protocol !== "http:") {
    throw new Error(`Invalid origin protocol in '${raw}'`);
  }
  return `${u.protocol}//${u.host}${u.pathname.replace(/\/+$/, "")}`;
}

export interface OidcServerConfig {
  authDir: string;
  publicOrigin?: string;
  trustProxy: boolean;
  externalIssuerUrl?: string;
  audience?: string;
  defaultClientId: string;
  allowedClientIds: Set<string>;
  allowedRedirectUris: Set<string>;
}

export class SkySolveOidcService {
  private readonly cfg: OidcServerConfig;
  private readonly statePath: string;
  private state: PersistedOidcState;
  private activeKey!: {
    kid: string;
    priv: KeyObject;
    pub: KeyObject;
    jwk: Record<string, unknown>;
  };
  private verifyKeys = new Map<string, KeyObject>();
  private publicJwks: Record<string, unknown>[] = [];
  private pendingCodes = new Map<string, PendingAuthCode>();
  private consumedCodes = new Map<string, ConsumedCodeGrant>();
  private rateBuckets = new Map<string, { count: number; resetAtMs: number }>();
  private externalCache: ExternalDiscoveryCache | null = null;

  constructor(opts: { authDir: string }) {
    mkdirSync(opts.authDir, { recursive: true, mode: 0o700 });
    try {
      chmodSync(opts.authDir, 0o700);
    } catch {}

    const publicOrigin = process.env.PUBLIC_ORIGIN
      ? normalizeOriginUrl(process.env.PUBLIC_ORIGIN)
      : undefined;
    const externalIssuerUrl = process.env.OIDC_ISSUER_URL
      ? normalizeOriginUrl(process.env.OIDC_ISSUER_URL)
      : undefined;
    const defaultClientId = (process.env.OIDC_CLIENT_ID || "skysolve-ios").trim();

    const allowedClientIds = new Set<string>([
      defaultClientId,
      "skysolve-ios",
      "skysolve-web",
      "skysolve-cli",
      ...(process.env.OIDC_ALLOWED_CLIENTS?.split(",")
        .map((s) => s.trim())
        .filter(Boolean) ?? []),
    ]);
    const allowedRedirectUris = new Set<string>([
      "skysolve://oauth/callback",
      ...(process.env.OIDC_REDIRECT_URIS?.split(",")
        .map((s) => s.trim())
        .filter(Boolean) ?? []),
    ]);

    this.cfg = {
      authDir: opts.authDir,
      publicOrigin,
      trustProxy: process.env.TRUST_PROXY === "true",
      externalIssuerUrl,
      audience: process.env.OIDC_AUDIENCE?.trim() || undefined,
      defaultClientId,
      allowedClientIds,
      allowedRedirectUris,
    };

    this.statePath = join(opts.authDir, "oidc-state.json");
    this.state = this.loadOrInitializeState();
    this.hydrateKeyRing();
    this.bootstrapFromEnvIfConfigured();
    this.pruneExpired(Math.floor(Date.now() / 1000));
  }

  public isExternalMode(): boolean {
    return Boolean(
      this.cfg.externalIssuerUrl &&
        this.cfg.externalIssuerUrl !== this.cfg.publicOrigin,
    );
  }

  private generateSigningKeyRecord(): SigningKeyRecord {
    const { privateKey, publicKey } = generateKeyPairSync("rsa", {
      modulusLength: 2048,
      publicKeyEncoding: { type: "spki", format: "pem" },
      privateKeyEncoding: { type: "pkcs8", format: "pem" },
    });
    const jwk = createPublicKey(publicKey).export({ format: "jwk" }) as Record<
      string,
      string
    >;
    const kid = b64urlEncode(
      sha256Buf(JSON.stringify({ e: jwk.e, kty: "RSA", n: jwk.n })),
    ).slice(0, 22);
    return {
      kid,
      alg: "RS256",
      privatePem: privateKey,
      publicPem: publicKey,
      active: true,
      createdAt: Math.floor(Date.now() / 1000),
    };
  }

  private loadOrInitializeState(): PersistedOidcState {
    if (existsSync(this.statePath)) {
      try {
        const raw = JSON.parse(readFileSync(this.statePath, "utf8"));
        if (
          raw?.version === 2 &&
          Array.isArray(raw.keys) &&
          raw.keys.length > 0 &&
          typeof raw.csrfSecretHex === "string"
        ) {
          return {
            version: 2,
            keys: raw.keys,
            csrfSecretHex: raw.csrfSecretHex,
            users: raw.users ?? {},
            refreshTokens: raw.refreshTokens ?? {},
            revokedJtis: raw.revokedJtis ?? {},
            revokedFamilies: raw.revokedFamilies ?? {},
          };
        }
      } catch (e) {
        throw new Error(
          `Refusing to overwrite unreadable OIDC state file at ${this.statePath}: ${String(e)}`,
        );
      }
    }

    const fresh: PersistedOidcState = {
      version: 2,
      keys: [this.generateSigningKeyRecord()],
      csrfSecretHex: randomBytes(32).toString("hex"),
      users: {},
      refreshTokens: {},
      revokedJtis: {},
      revokedFamilies: {},
    };
    atomicWrite600(this.statePath, JSON.stringify(fresh, null, 2));
    return fresh;
  }

  private persistState() {
    atomicWrite600(this.statePath, JSON.stringify(this.state, null, 2));
  }

  private hydrateKeyRing() {
    this.verifyKeys.clear();
    this.publicJwks = [];
    let chosenActive: SigningKeyRecord | undefined;

    for (const k of this.state.keys) {
      const pub = createPublicKey(k.publicPem);
      const exported = pub.export({ format: "jwk" }) as Record<string, unknown>;
      const jwk = {
        kty: "RSA",
        use: "sig",
        alg: "RS256",
        kid: k.kid,
        n: exported.n,
        e: exported.e,
      };
      this.verifyKeys.set(k.kid, pub);
      this.publicJwks.push(jwk);
      if (k.active && !chosenActive) {
        chosenActive = k;
      }
    }

    const activeRec = chosenActive ?? this.state.keys[0];
    const pub = createPublicKey(activeRec.publicPem);
    const exp = pub.export({ format: "jwk" }) as Record<string, unknown>;
    this.activeKey = {
      kid: activeRec.kid,
      priv: createPrivateKey(activeRec.privatePem),
      pub,
      jwk: {
        kty: "RSA",
        use: "sig",
        alg: "RS256",
        kid: activeRec.kid,
        n: exp.n,
        e: exp.e,
      },
    };
  }

  public rotateSigningKey(): string {
    for (const k of this.state.keys) k.active = false;
    const next = this.generateSigningKeyRecord();
    this.state.keys.unshift(next);
    // Retain up to 3 previous keys in JWKS so active tokens validate smoothly across key rotation
    if (this.state.keys.length > 4) {
      this.state.keys.length = 4;
    }
    this.persistState();
    this.hydrateKeyRing();
    return next.kid;
  }

  private bootstrapFromEnvIfConfigured() {
    const bootUser = process.env.OIDC_BOOTSTRAP_USER?.trim();
    const bootPass = process.env.OIDC_BOOTSTRAP_PASSWORD;
    if (bootUser && bootPass && bootPass.length >= 6) {
      this.upsertUser(bootUser, bootPass, "admin", bootUser);
    }
  }

  public hasConfiguredUsers(): boolean {
    return Object.values(this.state.users).some((u) => !u.disabled);
  }

  public upsertUser(
    username: string,
    password: string,
    role: UserRole = "admin",
    displayName = username,
  ): { sub: string; username: string; role: UserRole } {
    const clean = username.trim();
    if (!/^[a-zA-Z0-9._@-]{2,64}$/.test(clean)) {
      throw new Error(
        "Username must be 2-64 characters matching [a-zA-Z0-9._@-]",
      );
    }
    if (password.length < 6) {
      throw new Error("Password must be at least 6 characters");
    }
    const key = clean.toLowerCase();
    const prev = this.state.users[key];
    const salt = randomBytes(16);
    const hash = scryptSync(password, salt, 32, SCRYPT_OPTS);
    const rec: StoredUser = {
      sub: prev?.sub ?? `sub_${randomBytes(12).toString("hex")}`,
      username: clean,
      name: displayName,
      role,
      saltHex: salt.toString("hex"),
      hashHex: hash.toString("hex"),
      disabled: false,
      createdAt: prev?.createdAt ?? Math.floor(Date.now() / 1000),
    };
    this.state.users[key] = rec;
    this.persistState();
    return { sub: rec.sub, username: rec.username, role: rec.role };
  }

  public disableUser(username: string): boolean {
    const key = username.trim().toLowerCase();
    const u = this.state.users[key];
    if (!u) return false;
    u.disabled = true;
    for (const [h, rt] of Object.entries(this.state.refreshTokens)) {
      if (rt.sub === u.sub) {
        this.state.revokedFamilies[rt.familyId] = rt.exp;
        this.state.revokedJtis[rt.lastAccessJti] = rt.lastAccessExp;
        delete this.state.refreshTokens[h];
      }
    }
    this.persistState();
    return true;
  }

  public listUsers(): Array<{
    sub: string;
    username: string;
    role: UserRole;
    disabled: boolean;
    createdAt: number;
  }> {
    return Object.values(this.state.users).map((u) => ({
      sub: u.sub,
      username: u.username,
      role: u.role,
      disabled: Boolean(u.disabled),
      createdAt: u.createdAt,
    }));
  }

  private verifyPassword(username: string, password: string): StoredUser | null {
    const u = this.state.users[username.trim().toLowerCase()];
    if (!u || u.disabled) {
      scryptSync(password, Buffer.alloc(16, 0x5a), 32, SCRYPT_OPTS);
      return null;
    }
    const salt = Buffer.from(u.saltHex, "hex");
    const expected = Buffer.from(u.hashHex, "hex");
    const actual = scryptSync(password, salt, expected.length, SCRYPT_OPTS);
    if (actual.length !== expected.length || !timingSafeEqual(actual, expected)) {
      return null;
    }
    return u;
  }

  /**
   * Resolves the canonical public origin for this server without Host-header poisoning.
   * Always prefers `PUBLIC_ORIGIN`; only reads `X-Forwarded-*` when `TRUST_PROXY=true`.
   */
  public resolvePublicOrigin(req: Request): string {
    if (this.cfg.publicOrigin) {
      return this.cfg.publicOrigin;
    }
    const url = new URL(req.url);
    let proto = url.protocol;
    let host = url.host;

    if (this.cfg.trustProxy) {
      const fp = req.headers.get("x-forwarded-proto")?.split(",")[0]?.trim();
      const fh = req.headers.get("x-forwarded-host")?.split(",")[0]?.trim();
      if (fp === "https" || fp === "http") proto = `${fp}:`;
      if (fh && /^[a-zA-Z0-9.-]+(?::\d{1,5})?$/.test(fh)) host = fh;
    } else {
      const h = req.headers.get("host")?.trim();
      if (h && /^[a-zA-Z0-9.\-[\]]+(?::\d{1,5})?$/.test(h)) {
        host = h;
      }
    }
    return `${proto}//${host}`;
  }

  public resolveIssuer(req: Request): string {
    if (this.cfg.externalIssuerUrl) return this.cfg.externalIssuerUrl;
    return this.resolvePublicOrigin(req);
  }

  public resolveExpectedAudience(req: Request): string {
    if (this.cfg.audience) return this.cfg.audience;
    return `${this.resolvePublicOrigin(req)}/api`;
  }

  public getPublicAuthBootstrap(req: Request) {
    const origin = this.resolvePublicOrigin(req);
    const issuer = this.resolveIssuer(req);
    return {
      ok: true,
      mode: this.isExternalMode() ? "external" : "builtin",
      issuer,
      discovery_url: `${issuer}/.well-known/openid-configuration`,
      client_id: this.cfg.defaultClientId,
      audience: this.resolveExpectedAudience(req),
      redirect_uri: "skysolve://oauth/callback",
      scopes: [...SUPPORTED_SCOPES],
      api_origin: origin,
    };
  }

  private pruneExpired(nowSec: number) {
    let dirty = false;
    for (const [h, rt] of Object.entries(this.state.refreshTokens)) {
      if (rt.exp <= nowSec) {
        delete this.state.refreshTokens[h];
        dirty = true;
      }
    }
    for (const [jti, exp] of Object.entries(this.state.revokedJtis)) {
      if (exp <= nowSec) {
        delete this.state.revokedJtis[jti];
        dirty = true;
      }
    }
    for (const [fam, exp] of Object.entries(this.state.revokedFamilies)) {
      if (exp <= nowSec) {
        delete this.state.revokedFamilies[fam];
        dirty = true;
      }
    }
    for (const [c, p] of this.pendingCodes.entries()) {
      if (p.expiresAt <= nowSec) this.pendingCodes.delete(c);
    }
    for (const [c, g] of this.consumedCodes.entries()) {
      if (g.expiresAt <= nowSec) this.consumedCodes.delete(c);
    }
    if (dirty) this.persistState();
  }

  private isAllowedRedirectUri(redirectUri: string, publicOrigin: string): boolean {
    if (this.cfg.allowedRedirectUris.has(redirectUri)) return true;
    if (
      redirectUri === `${publicOrigin}/oauth/callback` ||
      redirectUri === `${publicOrigin}/dashboard` ||
      redirectUri === `${publicOrigin}/` ||
      redirectUri === publicOrigin
    ) {
      return true;
    }

    // RFC 8252 §7.3 loopback redirect for native/CLI authorization code flows
    try {
      const u = new URL(redirectUri);
      if (
        u.protocol === "http:" &&
        (u.hostname === "127.0.0.1" ||
          u.hostname === "localhost" ||
          u.hostname === "[::1]") &&
        u.pathname === "/oauth/callback" &&
        !u.hash
      ) {
        return true;
      }
    } catch {}
    return false;
  }

  private normalizeScopes(rawScope: string | null, role: UserRole): string {
    const requested = (
      rawScope || "openid profile offline_access training:write training:retrain"
    )
      .split(/\s+/)
      .filter(Boolean);
    const allowed = new Set<string>(SUPPORTED_SCOPES);
    if (role !== "admin") {
      // Non-admin contributors can upload training telemetry (`training:write`), not trigger GPU retrains
      allowed.delete("training:retrain");
    }
    const valid = requested.filter((s) => allowed.has(s));
    if (!valid.includes("openid")) valid.unshift("openid");
    return Array.from(new Set(valid)).join(" ");
  }

  private signJwt(
    header: Record<string, unknown>,
    payload: Record<string, unknown>,
  ): string {
    const h = b64urlEncode(JSON.stringify(header));
    const p = b64urlEncode(JSON.stringify(payload));
    const signingInput = `${h}.${p}`;
    const signer = createSign("RSA-SHA256");
    signer.update(signingInput);
    signer.end();
    const sig = b64urlEncode(signer.sign(this.activeKey.priv));
    return `${signingInput}.${sig}`;
  }

  private verifyJwsWithKey(
    alg: string,
    signingInput: Buffer,
    signature: Buffer,
    pubKey: KeyObject,
  ): boolean {
    if (alg === "RS256") {
      return cryptoVerify("RSA-SHA256", signingInput, pubKey, signature);
    }
    if (alg === "RS384") {
      return cryptoVerify("RSA-SHA384", signingInput, pubKey, signature);
    }
    if (alg === "RS512") {
      return cryptoVerify("RSA-SHA512", signingInput, pubKey, signature);
    }
    if (alg === "ES256") {
      return cryptoVerify(
        "sha256",
        signingInput,
        { key: pubKey, dsaEncoding: "ieee-p1363" },
        signature,
      );
    }
    if (alg === "ES384") {
      return cryptoVerify(
        "sha384",
        signingInput,
        { key: pubKey, dsaEncoding: "ieee-p1363" },
        signature,
      );
    }
    if (alg === "EdDSA") {
      return cryptoVerify(null, signingInput, pubKey, signature);
    }
    return false;
  }

  private async fetchExternalDiscovery(
    issuerUrl: string,
    forceJwksRefresh = false,
  ): Promise<ExternalDiscoveryCache> {
    const nowMs = Date.now();
    if (
      this.externalCache &&
      this.externalCache.issuer === issuerUrl &&
      nowMs - this.externalCache.fetchedAtMs < 600_000 &&
      (!forceJwksRefresh || nowMs - this.externalCache.lastJwksRefreshMs < 15_000)
    ) {
      return this.externalCache;
    }

    let jwksUri = this.externalCache?.jwksUri;
    let authEp = this.externalCache?.authorizationEndpoint || "";
    let tokenEp = this.externalCache?.tokenEndpoint || "";
    let userEp = this.externalCache?.userinfoEndpoint;
    let revEp = this.externalCache?.revocationEndpoint;

    if (!jwksUri || nowMs - (this.externalCache?.fetchedAtMs ?? 0) >= 600_000) {
      const discRes = await fetch(
        `${issuerUrl}/.well-known/openid-configuration`,
        {
          headers: { Accept: "application/json" },
          signal: AbortSignal.timeout(6000),
        },
      );
      if (!discRes.ok) {
        throw new Error(`OIDC discovery HTTP ${discRes.status}`);
      }
      const disc = (await discRes.json()) as Record<string, unknown>;
      if (
        typeof disc.issuer !== "string" ||
        normalizeOriginUrl(disc.issuer) !== issuerUrl
      ) {
        throw new Error("OIDC discovery issuer mismatch");
      }
      if (typeof disc.jwks_uri !== "string") {
        throw new Error("OIDC discovery missing jwks_uri");
      }
      jwksUri = disc.jwks_uri;
      authEp = String(disc.authorization_endpoint || "");
      tokenEp = String(disc.token_endpoint || "");
      userEp =
        typeof disc.userinfo_endpoint === "string"
          ? disc.userinfo_endpoint
          : undefined;
      revEp =
        typeof disc.revocation_endpoint === "string"
          ? disc.revocation_endpoint
          : undefined;
    }

    const jwksRes = await fetch(jwksUri, {
      headers: { Accept: "application/json" },
      signal: AbortSignal.timeout(6000),
    });
    if (!jwksRes.ok) {
      throw new Error(`OIDC JWKS HTTP ${jwksRes.status}`);
    }
    const jwksDoc = (await jwksRes.json()) as {
      keys?: Array<Record<string, unknown>>;
    };
    const map = new Map<string, { key: KeyObject; alg?: string }>();
    for (const jwk of jwksDoc.keys ?? []) {
      if (jwk.use && jwk.use !== "sig") continue;
      try {
        const keyObj = createPublicKey({
          key: jwk as any,
          format: "jwk",
        });
        const kid = typeof jwk.kid === "string" ? jwk.kid : "default";
        const alg = typeof jwk.alg === "string" ? jwk.alg : undefined;
        map.set(kid, { key: keyObj, alg });
      } catch {}
    }
    if (map.size === 0) {
      throw new Error("No usable signing keys in OIDC JWKS");
    }

    this.externalCache = {
      issuer: issuerUrl,
      jwksUri,
      authorizationEndpoint: authEp,
      tokenEndpoint: tokenEp,
      userinfoEndpoint: userEp,
      revocationEndpoint: revEp,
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
  ): Promise<VerifiedAccessPrincipal | null> {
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
        let cache = await this.fetchExternalDiscovery(expectedIssuer, false);
        let entry = cache.keysByKid.get(kid) ?? (cache.keysByKid.size === 1 ? [...cache.keysByKid.values()][0] : undefined);
        if (!entry) {
          cache = await this.fetchExternalDiscovery(expectedIssuer, true);
          entry = cache.keysByKid.get(kid);
        }
        if (!entry) return null;
        if (entry.alg && entry.alg !== alg) return null;
        if (!this.verifyJwsWithKey(alg, signingInput, sigBuf, entry.key)) {
          return null;
        }
      } catch {
        return null;
      }
    } else {
      if (alg !== "RS256") return null;
      const pubKey = this.verifyKeys.get(kid);
      if (!pubKey) return null;
      if (!this.verifyJwsWithKey("RS256", signingInput, sigBuf, pubKey)) {
        return null;
      }
    }

    const nowSec = Math.floor(Date.now() / 1000);
    if (
      typeof claims.iss !== "string" ||
      normalizeOriginUrl(claims.iss) !== expectedIssuer
    ) {
      return null;
    }
    if (typeof claims.sub !== "string" || claims.sub.length === 0) {
      return null;
    }
    if (typeof claims.exp !== "number" || claims.exp + CLOCK_SKEW_SEC <= nowSec) {
      return null;
    }
    if (typeof claims.nbf === "number" && claims.nbf - CLOCK_SKEW_SEC > nowSec) {
      return null;
    }

    if (!this.isExternalMode()) {
      const jti = typeof claims.jti === "string" ? claims.jti : "";
      const fam = typeof claims.fam === "string" ? claims.fam : "";
      if (!jti || this.state.revokedJtis[jti]) return null;
      if (fam && this.state.revokedFamilies[fam]) return null;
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
        audList.includes(this.cfg.defaultClientId) ||
        (this.cfg.audience ? audList.includes(this.cfg.audience) : false);
      if (!audMatches) return null;
    }

    // Collect scopes from `scope` (RFC 8693), `scp` (Okta/Azure), or `permissions` (Auth0)
    const scopes = new Set<string>();
    if (typeof claims.scope === "string") {
      for (const s of claims.scope.split(/\s+/)) if (s) scopes.add(s);
    }
    if (Array.isArray(claims.scp)) {
      for (const s of claims.scp) if (typeof s === "string") scopes.add(s);
    }
    if (Array.isArray(claims.permissions)) {
      for (const s of claims.permissions) if (typeof s === "string") scopes.add(s);
    }

    const username =
      (typeof claims.preferred_username === "string" && claims.preferred_username) ||
      (typeof claims.username === "string" && claims.username) ||
      (typeof claims.email === "string" && claims.email) ||
      claims.sub;

    return {
      issuer: claims.iss,
      subject: claims.sub,
      username,
      scopes,
      clientId: typeof claims.client_id === "string" ? claims.client_id : undefined,
      jti: typeof claims.jti === "string" ? claims.jti : undefined,
    };
  }

  private mintTokens(params: {
    issuer: string;
    audience: string;
    clientId: string;
    familyId: string;
    sub: string;
    username: string;
    name: string;
    role: UserRole;
    scope: string;
    authTime: number;
    nonce?: string;
    issueRefresh: boolean;
  }) {
    const now = Math.floor(Date.now() / 1000);
    const jti = b64urlEncode(randomBytes(18));
    const accessExp = now + ACCESS_TTL_SEC;

    const accessToken = this.signJwt(
      { alg: "RS256", typ: "at+jwt", kid: this.activeKey.kid },
      {
        iss: params.issuer,
        sub: params.sub,
        aud: params.audience,
        client_id: params.clientId,
        preferred_username: params.username,
        role: params.role,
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
      sub: params.sub,
      aud: params.clientId,
      iat: now,
      exp: now + ID_TOKEN_TTL_SEC,
      auth_time: params.authTime,
      at_hash: atHash,
    };
    if (scopes.includes("profile")) {
      idPayload.preferred_username = params.username;
      idPayload.name = params.name;
      idPayload.role = params.role;
    }
    if (params.nonce) {
      idPayload.nonce = params.nonce;
    }
    const idToken = scopes.includes("openid")
      ? this.signJwt(
          { alg: "RS256", typ: "JWT", kid: this.activeKey.kid },
          idPayload,
        )
      : undefined;

    let refreshToken: string | undefined;
    if (params.issueRefresh) {
      refreshToken = `skrt_${b64urlEncode(randomBytes(32))}`;
      const refreshHash = sha256Buf(refreshToken).toString("hex");
      this.state.refreshTokens[refreshHash] = {
        familyId: params.familyId,
        sub: params.sub,
        username: params.username,
        name: params.name,
        role: params.role,
        clientId: params.clientId,
        scope: params.scope,
        issuer: params.issuer,
        authTime: params.authTime,
        lastAccessJti: jti,
        lastAccessExp: accessExp,
        consumed: false,
        exp: now + REFRESH_TTL_SEC,
      };
      this.persistState();
    }

    return {
      accessToken,
      accessJti: jti,
      accessExp,
      idToken,
      refreshToken,
    };
  }

  private signCsrf(binding: string, tsSec: number): string {
    const mac = createHmac("sha256", Buffer.from(this.state.csrfSecretHex, "hex"))
      .update(`${tsSec}.${binding}`)
      .digest("base64url");
    return `${tsSec}.${mac}`;
  }

  private verifyCsrf(token: string, binding: string): boolean {
    const dot = token.indexOf(".");
    if (dot <= 0) return false;
    const ts = Number(token.slice(0, dot));
    const now = Math.floor(Date.now() / 1000);
    if (!Number.isFinite(ts) || Math.abs(now - ts) > 900) return false;
    return safeEqualStr(token, this.signCsrf(binding, ts));
  }

  private cookieName(isHttps: boolean): string {
    return isHttps ? "__Host-skysolve_oidc" : "skysolve_oidc";
  }

  private makeSessionCookie(user: StoredUser, isHttps: boolean): string {
    const exp = Math.floor(Date.now() / 1000) + SSO_SESSION_TTL_SEC;
    const data = b64urlEncode(
      JSON.stringify({ sub: user.sub, u: user.username, exp }),
    );
    const sig = createHmac("sha256", Buffer.from(this.state.csrfSecretHex, "hex"))
      .update(`sess.${data}`)
      .digest("base64url");
    const attrs = isHttps
      ? "Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=43200"
      : "Path=/oauth; HttpOnly; SameSite=Lax; Max-Age=43200";
    return `${this.cookieName(isHttps)}=${data}.${sig}; ${attrs}`;
  }

  private readSessionUser(req: Request, isHttps: boolean): StoredUser | null {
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
      const expected = createHmac(
        "sha256",
        Buffer.from(this.state.csrfSecretHex, "hex"),
      )
        .update(`sess.${data}`)
        .digest("base64url");
      if (!safeEqualStr(sig, expected)) return null;
      try {
        const parsed = JSON.parse(b64urlDecode(data).toString("utf8"));
        const now = Math.floor(Date.now() / 1000);
        if (typeof parsed?.exp !== "number" || parsed.exp <= now) return null;
        const user = this.state.users[String(parsed.u || "").toLowerCase()];
        if (user && !user.disabled && user.sub === parsed.sub) return user;
      } catch {}
    }
    return null;
  }

  private checkRateLimit(bucketKey: string, limitPerMin = 20): boolean {
    const now = Date.now();
    const cur = this.rateBuckets.get(bucketKey);
    if (!cur || cur.resetAtMs <= now) {
      this.rateBuckets.set(bucketKey, { count: 1, resetAtMs: now + 60_000 });
      return true;
    }
    cur.count += 1;
    return cur.count <= limitPerMin;
  }

  private securityHeaders(isHttps: boolean): Record<string, string> {
    const h: Record<string, string> = {
      "X-Content-Type-Options": "nosniff",
      "Referrer-Policy": "no-referrer",
    };
    if (isHttps) {
      h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
    }
    return h;
  }

  private jsonResponse(
    body: unknown,
    status: number,
    isHttps: boolean,
    corsHeaders: Record<string, string> = {},
    extraHeaders: Record<string, string> = {},
  ): Response {
    return new Response(JSON.stringify(body), {
      status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        Pragma: "no-cache",
        ...this.securityHeaders(isHttps),
        ...corsHeaders,
        ...extraHeaders,
      },
    });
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
    codeChallengeMethod: string;
    csrfToken: string;
    sessionUser: StoredUser | null;
    errorMessage?: string;
    status?: number;
  }): Response {
    const cspNonce = randomBytes(16).toString("base64");
    const redirectScheme = (() => {
      try {
        return new URL(opts.redirectUri).protocol;
      } catch {
        return "'self'";
      }
    })();
    const formActionAllow =
      redirectScheme === "http:" || redirectScheme === "https:"
        ? `'self' ${new URL(opts.redirectUri).origin}`
        : `'self' ${redirectScheme}`;

    const csp = [
      "default-src 'none'",
      `style-src 'nonce-${cspNonce}'`,
      `script-src 'nonce-${cspNonce}' 'strict-dynamic'`,
      `form-action ${formActionAllow}`,
      "frame-ancestors 'none'",
      "base-uri 'none'",
      "object-src 'none'",
    ].join("; ");

    const scopeBadges = opts.scope
      .split(" ")
      .filter(Boolean)
      .map((s) => `<span class="badge">${escapeHtml(s)}</span>`)
      .join("");

    const hiddenInputs = `
      <input type="hidden" name="response_type" value="code">
      <input type="hidden" name="client_id" value="${escapeHtml(opts.clientId)}">
      <input type="hidden" name="redirect_uri" value="${escapeHtml(opts.redirectUri)}">
      <input type="hidden" name="scope" value="${escapeHtml(opts.scope)}">
      <input type="hidden" name="state" value="${escapeHtml(opts.state)}">
      <input type="hidden" name="nonce" value="${escapeHtml(opts.nonce)}">
      <input type="hidden" name="code_challenge" value="${escapeHtml(opts.codeChallenge)}">
      <input type="hidden" name="code_challenge_method" value="${escapeHtml(opts.codeChallengeMethod)}">
      <input type="hidden" name="csrf_token" value="${escapeHtml(opts.csrfToken)}">
    `;

    const errorBanner = opts.errorMessage
      ? `<div class="alert" role="alert">${escapeHtml(opts.errorMessage)}</div>`
      : "";

    const sessionBlock = opts.sessionUser
      ? `
      <form method="POST" action="/oauth/authorize" class="sso-box">
        ${hiddenInputs}
        <input type="hidden" name="auth_mode" value="session">
        <button type="submit" class="primary">Continue as ${escapeHtml(opts.sessionUser.username)}</button>
      </form>
      <div class="divider"><span>or sign in with another account</span></div>
      `
      : "";

    const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>Sign In · ${escapeHtml(opts.issuerHost)}</title>
  <style nonce="${cspNonce}">
    :root {
      color-scheme: light dark;
      --bg: #eef4f8;
      --card: #ffffff;
      --ink: #0f1c28;
      --muted: #4e6375;
      --border: #cbd9e6;
      --accent: #0b6bcb;
      --accent-ink: #ffffff;
      --danger-bg: #fdecec;
      --danger-ink: #9e1c1c;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b131b;
        --card: #14212e;
        --ink: #eef4fa;
        --muted: #98aec2;
        --border: #283c50;
        --accent: #3b9eff;
        --accent-ink: #06121e;
        --danger-bg: #3b171b;
        --danger-ink: #ffb4b8;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100dvh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      display: flex;
      justify-content: center;
      align-items: flex-start;
      padding: max(18px, env(safe-area-inset-top)) 16px 28px;
    }
    main {
      width: 100%;
      max-width: 400px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 22px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
    }
    h1 {
      margin: 0 0 4px;
      font-size: 1.22rem;
      letter-spacing: -0.01em;
    }
    .sub {
      margin: 0 0 16px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .alert {
      background: var(--danger-bg);
      color: var(--danger-ink);
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 0.86rem;
      margin-bottom: 14px;
    }
    form { margin: 0; }
    .field { margin-bottom: 12px; }
    label {
      display: block;
      font-size: 0.82rem;
      font-weight: 600;
      margin-bottom: 5px;
    }
    .pw-wrap {
      display: flex;
      gap: 8px;
      align-items: center;
    }
    input[type="text"], input[type="password"] {
      width: 100%;
      padding: 11px 12px;
      font-size: 1rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--ink);
    }
    button.toggle {
      flex-shrink: 0;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--ink);
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary {
      width: 100%;
      padding: 12px 16px;
      border: 0;
      border-radius: 12px;
      background: var(--accent);
      color: var(--accent-ink);
      font-size: 0.98rem;
      font-weight: 700;
      cursor: pointer;
      margin-top: 4px;
    }
    .divider {
      text-align: center;
      margin: 12px 0;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .meta {
      margin-top: 16px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 0.77rem;
      color: var(--muted);
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.72rem;
    }
  </style>
</head>
<body>
  <main>
    <h1>Sign In</h1>
    <p class="sub">${escapeHtml(opts.issuerHost)} · Authorize <strong>${escapeHtml(opts.clientId)}</strong></p>
    ${errorBanner}
    ${sessionBlock}
    <form method="POST" action="/oauth/authorize">
      ${hiddenInputs}
      <input type="hidden" name="auth_mode" value="password">
      <div class="field">
        <label for="username">Username</label>
        <input
          type="text"
          id="username"
          name="username"
          autocomplete="username"
          spellcheck="false"
          autocorrect="off"
          autocapitalize="none"
          enterkeyhint="next"
          required
        >
      </div>
      <div class="field">
        <label for="current-password">Password</label>
        <div class="pw-wrap">
          <input
            type="password"
            id="current-password"
            name="password"
            autocomplete="current-password"
            enterkeyhint="done"
            required
          >
          <button
            type="button"
            id="toggle-pw"
            class="toggle"
            aria-controls="current-password"
            aria-pressed="false"
          >Show</button>
        </div>
      </div>
      <button type="submit" class="primary">Sign In</button>
    </form>
    <section class="meta" aria-label="Requested permissions">
      <div>Scopes requested:</div>
      <div class="badges">${scopeBadges}</div>
    </section>
  </main>
  <script nonce="${cspNonce}">
    const btn = document.getElementById("toggle-pw");
    const pw = document.getElementById("current-password");
    if (btn && pw) {
      btn.addEventListener("click", () => {
        const show = pw.type === "password";
        pw.type = show ? "text" : "password";
        btn.setAttribute("aria-pressed", show ? "true" : "false");
        btn.textContent = show ? "Hide" : "Show";
      });
    }
  </script>
</body>
</html>`;

    return new Response(html, {
      status: opts.status ?? 200,
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        "Content-Security-Policy": csp,
        "X-Frame-Options": "DENY",
        "Cross-Origin-Resource-Policy": "same-origin",
        ...this.securityHeaders(opts.isHttps),
      },
    });
  }

  private renderFatalOauthError(
    message: string,
    isHttps: boolean,
    status = 400,
  ): Response {
    return new Response(
      `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OIDC Error</title></head><body><main><h1>OAuth 2.0 / OIDC Error</h1><p>${escapeHtml(message)}</p></main></body></html>`,
      {
        status,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
          "Content-Security-Policy":
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
          "X-Frame-Options": "DENY",
          ...this.securityHeaders(isHttps),
        },
      },
    );
  }

  private parseClientId(req: Request, params: URLSearchParams): string {
    const auth = req.headers.get("authorization") || "";
    if (auth.toLowerCase().startsWith("basic ")) {
      try {
        const decoded = Buffer.from(auth.slice(6).trim(), "base64").toString(
          "utf8",
        );
        const colon = decoded.indexOf(":");
        if (colon >= 0) return decodeURIComponent(decoded.slice(0, colon));
      } catch {}
    }
    return params.get("client_id") || "";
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

  public async handleOidcEndpoint(
    req: Request,
    corsHeaders: Record<string, string>,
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
      return new Response(null, { status: 204, headers: corsHeaders });
    }

    const publicOrigin = this.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");

    // When configured against an external domain OIDC IdP, this service acts purely as an OAuth2/OIDC Resource Server
    if (this.isExternalMode()) {
      return this.jsonResponse(
        {
          error: "external_oidc_configured",
          issuer: this.cfg.externalIssuerUrl,
          discovery_url: `${this.cfg.externalIssuerUrl}/.well-known/openid-configuration`,
        },
        404,
        isHttps,
        corsHeaders,
      );
    }

    const nowSec = Math.floor(Date.now() / 1000);
    this.pruneExpired(nowSec);
    const issuer = publicOrigin;
    const issuerHost = new URL(issuer).host;
    const audience = this.resolveExpectedAudience(req);

    if (path === "/.well-known/openid-configuration" && req.method === "GET") {
      return this.jsonResponse(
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
          token_endpoint_auth_methods_supported: [
            "none",
            "client_secret_post",
            "client_secret_basic",
          ],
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
        corsHeaders,
      );
    }

    if (path === "/.well-known/jwks.json" && req.method === "GET") {
      return this.jsonResponse(
        { keys: this.publicJwks },
        200,
        isHttps,
        corsHeaders,
      );
    }

    if (
      path === "/oauth/authorize" &&
      (req.method === "GET" || req.method === "POST")
    ) {
      const params =
        req.method === "GET"
          ? url.searchParams
          : await this.parseFormOrJson(req);

      const responseType = params.get("response_type") || "";
      const clientId = params.get("client_id") || "";
      const redirectUri = params.get("redirect_uri") || "";
      const state = params.get("state") || "";
      const nonce = params.get("nonce") || "";
      const prompt = params.get("prompt") || "";
      const codeChallenge = params.get("code_challenge") || "";
      const codeChallengeMethod = params.get("code_challenge_method") || "";
      const requestedScope =
        params.get("scope") ||
        "openid profile offline_access training:write training:retrain";

      if (!this.cfg.allowedClientIds.has(clientId)) {
        return this.renderFatalOauthError(
          `Unregistered OAuth client_id '${clientId}'.`,
          isHttps,
        );
      }
      if (!this.isAllowedRedirectUri(redirectUri, publicOrigin)) {
        return this.renderFatalOauthError(
          `Unregistered redirect_uri '${redirectUri}'.`,
          isHttps,
        );
      }
      if (responseType !== "code") {
        return this.redirectOauthError(
          redirectUri,
          "unsupported_response_type",
          "Authorization Code grant (response_type=code) required",
          state,
          issuer,
          isHttps,
        );
      }
      if (
        codeChallengeMethod !== "S256" ||
        !/^[A-Za-z0-9\-_]{43,128}$/.test(codeChallenge)
      ) {
        return this.redirectOauthError(
          redirectUri,
          "invalid_request",
          "PKCE S256 code_challenge (43-128 base64url chars) required",
          state,
          issuer,
          isHttps,
        );
      }

      if (!this.hasConfiguredUsers()) {
        return this.renderFatalOauthError(
          "No OIDC operator accounts are provisioned on this server yet. Provision one with `bun serve.ts user create <username>` or set OIDC_BOOTSTRAP_USER and OIDC_BOOTSTRAP_PASSWORD.",
          isHttps,
          503,
        );
      }

      const csrfBinding = `${clientId}|${redirectUri}|${codeChallenge}|${state}|${nonce}`;
      const sessionUser =
        prompt === "login" ? null : this.readSessionUser(req, isHttps);
      const displayScope = this.normalizeScopes(requestedScope, "admin");

      if (req.method === "GET") {
        if (prompt === "none") {
          if (!sessionUser) {
            return this.redirectOauthError(
              redirectUri,
              "login_required",
              "Interactive authentication required",
              state,
              issuer,
              isHttps,
            );
          }
          return this.issueCodeRedirect({
            user: sessionUser,
            clientId,
            redirectUri,
            codeChallenge,
            requestedScope,
            state,
            nonce,
            issuer,
            isHttps,
            setCookie: null,
          });
        }

        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: displayScope,
          state,
          nonce,
          codeChallenge,
          codeChallengeMethod,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser,
        });
      }

      if (!this.checkRateLimit(`authz:${clientIp}`, 15)) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: displayScope,
          state,
          nonce,
          codeChallenge,
          codeChallengeMethod,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser: null,
          errorMessage: "Rate limit exceeded. Wait 60 seconds before retrying.",
          status: 429,
        });
      }

      if (!this.verifyCsrf(params.get("csrf_token") || "", csrfBinding)) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: displayScope,
          state,
          nonce,
          codeChallenge,
          codeChallengeMethod,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser,
          errorMessage: "Authorization form expired. Please sign in again.",
          status: 400,
        });
      }

      const authMode = params.get("auth_mode") || "password";
      let authedUser: StoredUser | null = null;
      let setCookie: string | null = null;

      if (authMode === "session") {
        authedUser = this.readSessionUser(req, isHttps);
      } else {
        authedUser = this.verifyPassword(
          params.get("username") || "",
          params.get("password") || "",
        );
        if (authedUser) {
          setCookie = this.makeSessionCookie(authedUser, isHttps);
        }
      }

      if (!authedUser) {
        return this.renderAuthorizePage({
          issuerHost,
          isHttps,
          clientId,
          redirectUri,
          scope: displayScope,
          state,
          nonce,
          codeChallenge,
          codeChallengeMethod,
          csrfToken: this.signCsrf(csrfBinding, nowSec),
          sessionUser: null,
          errorMessage: "Invalid username or password.",
          status: 401,
        });
      }

      return this.issueCodeRedirect({
        user: authedUser,
        clientId,
        redirectUri,
        codeChallenge,
        requestedScope,
        state,
        nonce,
        issuer,
        isHttps,
        setCookie,
      });
    }

    if (path === "/oauth/token" && req.method === "POST") {
      if (!this.checkRateLimit(`token:${clientIp}`, 30)) {
        return this.jsonResponse(
          { error: "temporarily_unavailable", error_description: "Rate limited" },
          429,
          isHttps,
          corsHeaders,
        );
      }

      const params = await this.parseFormOrJson(req);
      const grantType = params.get("grant_type") || "";
      const clientId = this.parseClientId(req, params);

      if (!this.cfg.allowedClientIds.has(clientId)) {
        return this.jsonResponse(
          { error: "invalid_client", error_description: "Unknown client_id" },
          401,
          isHttps,
          corsHeaders,
        );
      }

      if (grantType === "authorization_code") {
        const code = params.get("code") || "";
        const redirectUri = params.get("redirect_uri") || "";
        const codeVerifier = params.get("code_verifier") || "";

        // RFC 6749 §10.5: Authorization code replay revokes the entire token family immediately
        const replayed = this.consumedCodes.get(code);
        if (replayed) {
          this.state.revokedFamilies[replayed.familyId] =
            nowSec + REFRESH_TTL_SEC;
          this.state.revokedJtis[replayed.accessJti] = replayed.accessExp;
          this.persistState();
          this.consumedCodes.delete(code);
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "Authorization code already consumed",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }

        const pending = this.pendingCodes.get(code);
        this.pendingCodes.delete(code);
        if (!pending || pending.expiresAt <= nowSec) {
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "Authorization code invalid or expired",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }
        if (
          pending.clientId !== clientId ||
          pending.redirectUri !== redirectUri
        ) {
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "client_id or redirect_uri mismatch",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }
        if (!/^[A-Za-z0-9\-._~]{43,128}$/.test(codeVerifier)) {
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "Invalid PKCE code_verifier",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }
        const computedChallenge = b64urlEncode(sha256Buf(codeVerifier));
        if (!safeEqualStr(computedChallenge, pending.codeChallenge)) {
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "PKCE S256 verification failed",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }

        const familyId = `fam_${b64urlEncode(randomBytes(15))}`;
        const wantRefresh = pending.scope
          .split(" ")
          .includes("offline_access");
        const minted = this.mintTokens({
          issuer: pending.issuer,
          audience,
          clientId: pending.clientId,
          familyId,
          sub: pending.sub,
          username: pending.username,
          name: pending.name,
          role: pending.role,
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

        return this.jsonResponse(
          {
            access_token: minted.accessToken,
            token_type: "Bearer",
            expires_in: ACCESS_TTL_SEC,
            scope: pending.scope,
            ...(minted.idToken ? { id_token: minted.idToken } : {}),
            ...(minted.refreshToken
              ? { refresh_token: minted.refreshToken }
              : {}),
          },
          200,
          isHttps,
          corsHeaders,
        );
      }

      if (grantType === "refresh_token") {
        const rawRt = params.get("refresh_token") || "";
        if (!rawRt) {
          return this.jsonResponse(
            { error: "invalid_request", error_description: "Missing refresh_token" },
            400,
            isHttps,
            corsHeaders,
          );
        }
        const rtHash = sha256Buf(rawRt).toString("hex");
        const stored = this.state.refreshTokens[rtHash];

        if (!stored || stored.exp <= nowSec || stored.clientId !== clientId) {
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "Refresh token invalid or expired",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }

        // OAuth 2.1 Refresh-Token Reuse Detection: compromise of a rotated token revokes entire family
        if (
          stored.consumed ||
          this.state.revokedFamilies[stored.familyId]
        ) {
          this.state.revokedFamilies[stored.familyId] = stored.exp;
          this.state.revokedJtis[stored.lastAccessJti] = stored.lastAccessExp;
          for (const [h, rec] of Object.entries(this.state.refreshTokens)) {
            if (rec.familyId === stored.familyId) {
              this.state.revokedJtis[rec.lastAccessJti] = rec.lastAccessExp;
              delete this.state.refreshTokens[h];
            }
          }
          this.persistState();
          return this.jsonResponse(
            {
              error: "invalid_grant",
              error_description: "Refresh token reuse detected; grant family revoked",
            },
            400,
            isHttps,
            corsHeaders,
          );
        }

        const liveUser = Object.values(this.state.users).find(
          (u) => u.sub === stored.sub && !u.disabled,
        );
        if (!liveUser) {
          delete this.state.refreshTokens[rtHash];
          this.persistState();
          return this.jsonResponse(
            { error: "invalid_grant", error_description: "Account disabled" },
            400,
            isHttps,
            corsHeaders,
          );
        }

        stored.consumed = true;
        const minted = this.mintTokens({
          issuer,
          audience,
          clientId: stored.clientId,
          familyId: stored.familyId,
          sub: liveUser.sub,
          username: liveUser.username,
          name: liveUser.name,
          role: liveUser.role,
          scope: this.normalizeScopes(stored.scope, liveUser.role),
          authTime: stored.authTime,
          issueRefresh: true,
        });

        return this.jsonResponse(
          {
            access_token: minted.accessToken,
            token_type: "Bearer",
            expires_in: ACCESS_TTL_SEC,
            scope: this.normalizeScopes(stored.scope, liveUser.role),
            ...(minted.idToken ? { id_token: minted.idToken } : {}),
            ...(minted.refreshToken
              ? { refresh_token: minted.refreshToken }
              : {}),
          },
          200,
          isHttps,
          corsHeaders,
        );
      }

      return this.jsonResponse(
        {
          error: "unsupported_grant_type",
          error_description: "Supported: authorization_code, refresh_token",
        },
        400,
        isHttps,
        corsHeaders,
      );
    }

    if (
      path === "/oauth/userinfo" &&
      (req.method === "GET" || req.method === "POST")
    ) {
      const bearer = this.extractBearer(req);
      const principal = bearer
        ? await this.verifyAccessToken(bearer, req, false)
        : null;
      if (!principal || !principal.scopes.has("openid")) {
        return this.jsonResponse(
          { error: "invalid_token" },
          401,
          isHttps,
          corsHeaders,
          {
            "WWW-Authenticate":
              'Bearer realm="SkySolve", error="invalid_token"',
          },
        );
      }
      const user = Object.values(this.state.users).find(
        (u) => u.sub === principal.subject,
      );
      return this.jsonResponse(
        {
          sub: principal.subject,
          preferred_username: user?.username ?? principal.username,
          name: user?.name ?? principal.username,
          role: user?.role ?? "contributor",
          scope: [...principal.scopes].join(" "),
        },
        200,
        isHttps,
        corsHeaders,
      );
    }

    if (path === "/oauth/revoke" && req.method === "POST") {
      const params = await this.parseFormOrJson(req);
      const token = params.get("token") || "";
      if (token.startsWith("skrt_")) {
        const h = sha256Buf(token).toString("hex");
        const rec = this.state.refreshTokens[h];
        if (rec) {
          this.state.revokedFamilies[rec.familyId] = rec.exp;
          this.state.revokedJtis[rec.lastAccessJti] = rec.lastAccessExp;
          delete this.state.refreshTokens[h];
          this.persistState();
        }
      } else if (token.includes(".")) {
        const principal = await this.verifyAccessToken(token, req, false);
        if (principal?.jti) {
          this.state.revokedJtis[principal.jti] = nowSec + ACCESS_TTL_SEC + 60;
          this.persistState();
        }
      }
      return this.jsonResponse({ ok: true }, 200, isHttps, corsHeaders);
    }

    if (
      path === "/oauth/logout" &&
      (req.method === "GET" || req.method === "POST")
    ) {
      const postRedirect = url.searchParams.get("post_logout_redirect_uri");
      const headers: Record<string, string> = {
        "Clear-Site-Data": '"cookies", "cache"',
        "Cache-Control": "no-store",
        "Set-Cookie": `${this.cookieName(isHttps)}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax${isHttps ? "; Secure" : ""}`,
        ...this.securityHeaders(isHttps),
      };
      if (postRedirect && this.isAllowedRedirectUri(postRedirect, publicOrigin)) {
        return new Response(null, {
          status: 303,
          headers: { ...headers, Location: postRedirect },
        });
      }
      return this.jsonResponse(
        { ok: true, logged_out: true },
        200,
        isHttps,
        corsHeaders,
        headers,
      );
    }

    return this.jsonResponse({ error: "not_found" }, 404, isHttps, corsHeaders);
  }

  private redirectOauthError(
    redirectUri: string,
    error: string,
    description: string,
    state: string,
    issuer: string,
    isHttps: boolean,
  ): Response {
    const u = new URL(redirectUri);
    u.searchParams.set("error", error);
    u.searchParams.set("error_description", description);
    u.searchParams.set("iss", issuer);
    if (state) u.searchParams.set("state", state);
    return new Response(null, {
      status: 303,
      headers: {
        Location: u.toString(),
        "Cache-Control": "no-store",
        ...this.securityHeaders(isHttps),
      },
    });
  }

  private issueCodeRedirect(opts: {
    user: StoredUser;
    clientId: string;
    redirectUri: string;
    codeChallenge: string;
    requestedScope: string;
    state: string;
    nonce: string;
    issuer: string;
    isHttps: boolean;
    setCookie: string | null;
  }): Response {
    const nowSec = Math.floor(Date.now() / 1000);
    const code = b64urlEncode(randomBytes(32));
    const grantedScope = this.normalizeScopes(
      opts.requestedScope,
      opts.user.role,
    );

    this.pendingCodes.set(code, {
      code,
      clientId: opts.clientId,
      redirectUri: opts.redirectUri,
      codeChallenge: opts.codeChallenge,
      codeChallengeMethod: "S256",
      scope: grantedScope,
      nonce: opts.nonce || undefined,
      sub: opts.user.sub,
      username: opts.user.username,
      name: opts.user.name,
      role: opts.user.role,
      issuer: opts.issuer,
      authTime: nowSec,
      expiresAt: nowSec + AUTH_CODE_TTL_SEC,
    });

    const dest = new URL(opts.redirectUri);
    dest.searchParams.set("code", code);
    dest.searchParams.set("iss", opts.issuer);
    if (opts.state) dest.searchParams.set("state", opts.state);

    const headers: Record<string, string> = {
      Location: dest.toString(),
      "Cache-Control": "no-store",
      ...this.securityHeaders(opts.isHttps),
    };
    if (opts.setCookie) {
      headers["Set-Cookie"] = opts.setCookie;
    }
    return new Response(null, { status: 303, headers });
  }

  public extractBearer(req: Request): string | null {
    const hdr = req.headers.get("authorization") || "";
    if (!hdr.toLowerCase().startsWith("bearer ")) return null;
    const tok = hdr.slice(7).trim();
    return tok.length > 0 ? tok : null;
  }

  public async authorizeApi(
    req: Request,
    requiredScope?: OidcScope,
    corsHeaders: Record<string, string> = {},
  ): Promise<
    | { ok: true; principal: VerifiedAccessPrincipal }
    | { ok: false; response: Response }
  > {
    const publicOrigin = this.resolvePublicOrigin(req);
    const isHttps = publicOrigin.startsWith("https://");
    const issuer = this.resolveIssuer(req);
    const bearer = this.extractBearer(req);

    if (!bearer) {
      return {
        ok: false,
        response: this.jsonResponse(
          {
            ok: false,
            error: "authentication_required",
            error_description: "OIDC Bearer access token required",
            discovery_url: `${issuer}/.well-known/openid-configuration`,
          },
          401,
          isHttps,
          corsHeaders,
          {
            "WWW-Authenticate": `Bearer realm="SkySolve", issuer="${issuer}"`,
          },
        ),
      };
    }

    const principal = await this.verifyAccessToken(bearer, req, true);
    if (!principal) {
      return {
        ok: false,
        response: this.jsonResponse(
          {
            ok: false,
            error: "invalid_token",
            error_description: "Access token invalid, expired, or revoked",
            discovery_url: `${issuer}/.well-known/openid-configuration`,
          },
          401,
          isHttps,
          corsHeaders,
          {
            "WWW-Authenticate":
              'Bearer realm="SkySolve", error="invalid_token", error_description="Access token invalid, expired, or revoked"',
          },
        ),
      };
    }

    if (requiredScope && !principal.scopes.has(requiredScope)) {
      return {
        ok: false,
        response: this.jsonResponse(
          {
            ok: false,
            error: "insufficient_scope",
            error_description: `Missing required OAuth scope '${requiredScope}'`,
          },
          403,
          isHttps,
          corsHeaders,
          {
            "WWW-Authenticate": `Bearer realm="SkySolve", error="insufficient_scope", scope="${requiredScope}"`,
          },
        ),
      };
    }

    return { ok: true, principal };
  }
}
