import { chmodSync, existsSync, unlinkSync } from "node:fs";
import { AuthService } from "./server/auth/service";
import { AuthStateStore } from "./server/auth/store";
import { runOperatorCli } from "./server/cli";
import {
  AUTH_DIR,
  BIND_HOST,
  BIND_PORT,
  DATA_DIR,
  ensureDataDirectories,
  PUBLIC_ORIGIN,
  TLS_CERT_PATH,
  TLS_KEY_PATH,
  UNIX_SOCKET_PATH,
} from "./server/config";
import { logEvent } from "./server/http/response";
import { createHttpHandler } from "./server/router";
import { buildAppleCaMobileconfig } from "./server/services/pki";

ensureDataDirectories();
const store = new AuthStateStore(AUTH_DIR);

if (await runOperatorCli(process.argv.slice(2), store)) {
  process.exit(0);
}

const auth = new AuthService(store);
const handleRequest = createHttpHandler(auth);

if (!auth.isExternalMode() && !store.hasConfiguredUsers()) {
  logEvent("warn", "no_users_provisioned", {
    hint: "Run `OIDC_USER_PASSWORD=... bun serve.ts user create <username>`",
  });
}

if (UNIX_SOCKET_PATH && existsSync(UNIX_SOCKET_PATH)) {
  try {
    unlinkSync(UNIX_SOCKET_PATH);
  } catch {}
}

const server = UNIX_SOCKET_PATH
  ? Bun.serve({
      unix: UNIX_SOCKET_PATH,
      maxRequestBodySize: 134_217_728,
      fetch: handleRequest,
    })
  : Bun.serve({
      port: Number(BIND_PORT || (TLS_CERT_PATH && TLS_KEY_PATH ? 443 : 8080)),
      hostname: BIND_HOST || "0.0.0.0",
      maxRequestBodySize: 134_217_728,
      tls:
        TLS_CERT_PATH && TLS_KEY_PATH
          ? { cert: Bun.file(TLS_CERT_PATH), key: Bun.file(TLS_KEY_PATH) }
          : undefined,
      fetch: handleRequest,
    });

if (UNIX_SOCKET_PATH) {
  try {
    chmodSync(UNIX_SOCKET_PATH, 0o660);
  } catch {}
}

if (
  TLS_CERT_PATH &&
  TLS_KEY_PATH &&
  !UNIX_SOCKET_PATH &&
  Number(BIND_PORT || 443) === 443
) {
  try {
    Bun.serve({
      port: 80,
      hostname: BIND_HOST || "0.0.0.0",
      fetch(req) {
        const u = new URL(req.url);
        if (u.pathname === "/ca.mobileconfig") {
          const profile = buildAppleCaMobileconfig();
          if (profile) {
            return new Response(profile, {
              status: 200,
              headers: {
                "Content-Type": "application/x-apple-aspen-config; charset=utf-8",
                "Content-Disposition": 'attachment; filename="skysolve-ca.mobileconfig"',
              },
            });
          }
        }
        const origin = PUBLIC_ORIGIN || `https://${u.hostname}`;
        return new Response(null, {
          status: 308,
          headers: { Location: `${origin}${u.pathname}${u.search}` },
        });
      },
    });
  } catch {}
}

logEvent("info", "server_listening", {
  bind: UNIX_SOCKET_PATH ? `unix:${UNIX_SOCKET_PATH}` : server.url.href,
  public_origin: PUBLIC_ORIGIN || null,
  oidc_mode: auth.isExternalMode() ? "external" : "builtin",
  data_dir: DATA_DIR,
});
