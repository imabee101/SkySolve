import { existsSync, readFileSync } from "node:fs";
import { TLS_CERT_PATH } from "../config";

function pemCertsFromChain(chainPath: string): string[] {
  if (!existsSync(chainPath)) return [];
  const txt = readFileSync(chainPath, "utf8");
  const matches =
    txt.match(/-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g) || [];
  return matches.map((m) =>
    m
      .replace(/-----BEGIN CERTIFICATE-----/g, "")
      .replace(/-----END CERTIFICATE-----/g, "")
      .replace(/\s+/g, ""),
  );
}

export function buildAppleCaMobileconfig(): string | null {
  if (!TLS_CERT_PATH || !existsSync(TLS_CERT_PATH)) return null;
  const certs = pemCertsFromChain(TLS_CERT_PATH);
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
