import { AuthStateStore } from "./auth/store";
import { UserRole } from "./auth/types";

export async function runOperatorCli(
  args: string[],
  store: AuthStateStore,
): Promise<boolean> {
  if (args.length === 0) return false;
  const [cmd, sub, arg1, ...rest] = args;

  if (cmd === "user") {
    if (sub === "create" && arg1) {
      const roleIdx = rest.indexOf("--role");
      const roleRaw = roleIdx >= 0 ? rest[roleIdx + 1] : "admin";
      const role: UserRole = roleRaw === "contributor" ? "contributor" : "admin";
      let password = process.env.OIDC_USER_PASSWORD || "";
      if (!password) {
        if (process.stdin.isTTY) {
          process.stderr.write(`Enter password for '${arg1}' (min 6 chars): `);
        }
        const stdinTxt = await new Response(Bun.stdin.stream()).text();
        password = stdinTxt.split(/\r?\n/)[0] || "";
      }
      const created = store.upsertUser(arg1, password, role, arg1);
      console.log(JSON.stringify({ ok: true, action: "user_upserted", ...created }));
      return true;
    }
    if (sub === "list") {
      console.log(JSON.stringify({ ok: true, users: store.listUsers() }, null, 2));
      return true;
    }
    if (sub === "disable" && arg1) {
      const disabled = store.disableUser(arg1);
      if (!disabled) {
        console.error(JSON.stringify({ ok: false, error: "user_not_found" }));
        process.exit(1);
      }
      console.log(JSON.stringify({ ok: true, action: "user_disabled", username: arg1 }));
      return true;
    }
    console.error(
      "Usage:\n  OIDC_USER_PASSWORD=... bun serve.ts user create <username> [--role admin|contributor]\n  bun serve.ts user list\n  bun serve.ts user disable <username>\n  bun serve.ts keys rotate",
    );
    process.exit(2);
  }

  if (cmd === "keys" && sub === "rotate") {
    const kid = store.rotateSigningKey();
    console.log(JSON.stringify({ ok: true, action: "key_rotated", active_kid: kid }));
    return true;
  }

  return false;
}
