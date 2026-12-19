import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
} from "node:fs";
import { join } from "node:path";
import { createPrivateKey, createPublicKey, KeyObject, randomBytes } from "node:crypto";
import { atomicWriteJson } from "../http/response";
import {
  generateSigningKeyRecord,
  hashPasswordScrypt,
  verifyPasswordScrypt,
} from "./crypto";
import {
  PersistedOidcState,
  SigningKeyRecord,
  StoredUser,
  UserRole,
} from "./types";

export class AuthStateStore {
  private readonly statePath: string;
  public state: PersistedOidcState;
  public activeKey!: {
    kid: string;
    priv: KeyObject;
    pub: KeyObject;
    jwk: Record<string, unknown>;
  };
  public verifyKeys = new Map<string, KeyObject>();
  public publicJwks: Record<string, unknown>[] = [];

  constructor(authDir: string) {
    mkdirSync(authDir, { recursive: true, mode: 0o700 });
    try {
      chmodSync(authDir, 0o700);
    } catch {}

    this.statePath = join(authDir, "oidc-state.json");
    this.state = this.loadOrInitializeState();
    this.hydrateKeyRing();

    const bootUser = process.env.OIDC_BOOTSTRAP_USER?.trim();
    const bootPass = process.env.OIDC_BOOTSTRAP_PASSWORD;
    if (bootUser && bootPass && bootPass.length >= 6) {
      this.upsertUser(bootUser, bootPass, "admin", bootUser);
    }
    this.pruneExpired(Math.floor(Date.now() / 1000));
  }

  private loadOrInitializeState(): PersistedOidcState {
    if (existsSync(this.statePath)) {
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
      throw new Error(`Invalid auth state format at ${this.statePath}`);
    }

    const fresh: PersistedOidcState = {
      version: 2,
      keys: [generateSigningKeyRecord()],
      csrfSecretHex: randomBytes(32).toString("hex"),
      users: {},
      refreshTokens: {},
      revokedJtis: {},
      revokedFamilies: {},
    };
    atomicWriteJson(this.statePath, fresh);
    return fresh;
  }

  public persist(): void {
    atomicWriteJson(this.statePath, this.state);
  }

  private hydrateKeyRing(): void {
    this.verifyKeys.clear();
    this.publicJwks = [];
    let chosenActive: SigningKeyRecord | undefined;

    for (const k of this.state.keys) {
      const pub = createPublicKey(k.publicPem);
      const exp = pub.export({ format: "jwk" }) as Record<string, unknown>;
      const jwk = {
        kty: "RSA",
        use: "sig",
        alg: "RS256",
        kid: k.kid,
        n: exp.n,
        e: exp.e,
      };
      this.verifyKeys.set(k.kid, pub);
      this.publicJwks.push(jwk);
      if (k.active && !chosenActive) chosenActive = k;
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
    const next = generateSigningKeyRecord();
    this.state.keys.unshift(next);
    if (this.state.keys.length > 4) this.state.keys.length = 4;
    this.persist();
    this.hydrateKeyRing();
    return next.kid;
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
      throw new Error("Username must be 2-64 characters matching [a-zA-Z0-9._@-]");
    }
    if (password.length < 6) {
      throw new Error("Password must be at least 6 characters");
    }
    const key = clean.toLowerCase();
    const prev = this.state.users[key];
    const { saltHex, hashHex } = hashPasswordScrypt(password);
    const rec: StoredUser = {
      sub: prev?.sub ?? `sub_${randomBytes(12).toString("hex")}`,
      username: clean,
      name: displayName,
      role,
      saltHex,
      hashHex,
      disabled: false,
      sessionEpoch: (prev?.sessionEpoch ?? 0) + 1,
      createdAt: prev?.createdAt ?? Math.floor(Date.now() / 1000),
    };
    this.state.users[key] = rec;
    this.persist();
    return { sub: rec.sub, username: rec.username, role: rec.role };
  }

  public setUserDisabled(username: string, disabled: boolean): boolean {
    const key = username.trim().toLowerCase();
    const u = this.state.users[key];
    if (!u) return false;
    u.disabled = disabled;
    u.sessionEpoch = (u.sessionEpoch ?? 1) + 1;
    if (disabled) {
      for (const [h, rt] of Object.entries(this.state.refreshTokens)) {
        if (rt.sub === u.sub) {
          this.state.revokedFamilies[rt.familyId] = rt.exp;
          this.state.revokedJtis[rt.lastAccessJti] = rt.lastAccessExp;
          delete this.state.refreshTokens[h];
        }
      }
    }
    this.persist();
    return true;
  }

  public disableUser(username: string): boolean {
    return this.setUserDisabled(username, true);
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

  public verifyCredentials(username: string, password: string): StoredUser | null {
    const u = this.state.users[username.trim().toLowerCase()];
    if (!u || u.disabled) {
      verifyPasswordScrypt(password);
      return null;
    }
    if (!verifyPasswordScrypt(password, u.saltHex, u.hashHex)) {
      return null;
    }
    return u;
  }

  public findActiveUserBySub(sub: string): StoredUser | undefined {
    return Object.values(this.state.users).find((u) => u.sub === sub && !u.disabled);
  }

  public pruneExpired(nowSec: number): void {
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
    if (dirty) this.persist();
  }
}
