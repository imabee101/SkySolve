import {
  createHash,
  createHmac,
  createPublicKey,
  createSign,
  generateKeyPairSync,
  KeyObject,
  randomBytes,
  scryptSync,
  timingSafeEqual,
  verify as cryptoVerify,
} from "node:crypto";
import { SigningKeyRecord } from "./types";

const SCRYPT_OPTS = { N: 16384, r: 8, p: 1 };

export function b64urlEncode(buf: Buffer | Uint8Array | string): string {
  const b = typeof buf === "string" ? Buffer.from(buf, "utf8") : Buffer.from(buf);
  return b
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

export function b64urlDecode(input: string): Buffer {
  const norm = input.replace(/-/g, "+").replace(/_/g, "/");
  const pad = norm.length % 4 === 0 ? "" : "=".repeat(4 - (norm.length % 4));
  return Buffer.from(norm + pad, "base64");
}

export function sha256Buf(data: string | Buffer | Uint8Array): Buffer {
  return createHash("sha256").update(data).digest();
}

export function safeEqualStr(a: string, b: string): boolean {
  const ba = Buffer.from(a, "utf8");
  const bb = Buffer.from(b, "utf8");
  if (ba.length !== bb.length) return false;
  return timingSafeEqual(ba, bb);
}

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function hashPasswordScrypt(password: string): { saltHex: string; hashHex: string } {
  const salt = randomBytes(16);
  const hash = scryptSync(password, salt, 32, SCRYPT_OPTS);
  return { saltHex: salt.toString("hex"), hashHex: hash.toString("hex") };
}

export function verifyPasswordScrypt(
  password: string,
  saltHex?: string,
  hashHex?: string,
): boolean {
  if (!saltHex || !hashHex) {
    scryptSync(password, Buffer.alloc(16, 0x5a), 32, SCRYPT_OPTS);
    return false;
  }
  const salt = Buffer.from(saltHex, "hex");
  const expected = Buffer.from(hashHex, "hex");
  const actual = scryptSync(password, salt, expected.length, SCRYPT_OPTS);
  return actual.length === expected.length && timingSafeEqual(actual, expected);
}

export function hmacBase64Url(secretHex: string, payload: string): string {
  return createHmac("sha256", Buffer.from(secretHex, "hex"))
    .update(payload)
    .digest("base64url");
}

export function generateSigningKeyRecord(): SigningKeyRecord {
  const { privateKey, publicKey } = generateKeyPairSync("rsa", {
    modulusLength: 2048,
    publicKeyEncoding: { type: "spki", format: "pem" },
    privateKeyEncoding: { type: "pkcs8", format: "pem" },
  });
  const jwk = createPublicKey(publicKey).export({ format: "jwk" }) as Record<string, string>;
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

export function signJwtRs256(
  privateKey: KeyObject,
  header: Record<string, unknown>,
  payload: Record<string, unknown>,
): string {
  const h = b64urlEncode(JSON.stringify(header));
  const p = b64urlEncode(JSON.stringify(payload));
  const signingInput = `${h}.${p}`;
  const signer = createSign("RSA-SHA256");
  signer.update(signingInput);
  signer.end();
  return `${signingInput}.${b64urlEncode(signer.sign(privateKey))}`;
}

export function verifyJwsWithKey(
  alg: string,
  signingInput: Buffer,
  signature: Buffer,
  pubKey: KeyObject,
): boolean {
  if (alg === "RS256") return cryptoVerify("RSA-SHA256", signingInput, pubKey, signature);
  if (alg === "RS384") return cryptoVerify("RSA-SHA384", signingInput, pubKey, signature);
  if (alg === "RS512") return cryptoVerify("RSA-SHA512", signingInput, pubKey, signature);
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
  if (alg === "EdDSA") return cryptoVerify(null, signingInput, pubKey, signature);
  return false;
}
