export type OidcScope =
  | "openid"
  | "profile"
  | "offline_access"
  | "telemetry:write"
  | "training:write"
  | "training:retrain"
  | "admin:manage";

export type UserRole = "admin" | "contributor";

export const SUPPORTED_SCOPES: readonly OidcScope[] = [
  "openid",
  "profile",
  "offline_access",
  "telemetry:write",
  "training:write",
  "training:retrain",
  "admin:manage",
];

export interface Principal {
  issuer: string;
  subject: string;
  username: string;
  role: UserRole;
  scopes: Set<string>;
  authMethod: "session" | "bearer";
  clientId?: string;
  jti?: string;
}

export interface StoredUser {
  sub: string;
  username: string;
  name: string;
  role: UserRole;
  saltHex: string;
  hashHex: string;
  disabled?: boolean;
  sessionEpoch?: number;
  createdAt: number;
}

export interface SigningKeyRecord {
  kid: string;
  alg: "RS256";
  privatePem: string;
  publicPem: string;
  active: boolean;
  createdAt: number;
}

export interface StoredRefreshRecord {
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

export interface PersistedOidcState {
  version: 2;
  keys: SigningKeyRecord[];
  csrfSecretHex: string;
  users: Record<string, StoredUser>;
  refreshTokens: Record<string, StoredRefreshRecord>;
  revokedJtis: Record<string, number>;
  revokedFamilies: Record<string, number>;
}
