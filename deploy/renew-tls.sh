#!/usr/bin/env bash
# Issue/renew $DOMAIN from the AppSynergy Intermediate Sub-Root CA on vault-k2
# (pki_int/issue/skysolve) when the installed leaf has under 30 days remaining,
# then restart skysolve.service.
#
# Credentials live in /etc/skysolve/approle.env (root, 0600) and reach curl via
# stdin only — never argv or stdout.
set -euo pipefail

DIR=/etc/skysolve/tls
RENEW_BELOW_DAYS=${RENEW_BELOW_DAYS:-30}

die() { echo "skysolve-renew-tls: $*" >&2; exit 1; }
[[ $EUID -eq 0 ]] || die "must run as root"
[[ -r /etc/skysolve/install.env ]] || die "missing /etc/skysolve/install.env"
# shellcheck source=/dev/null
. /etc/skysolve/install.env
[[ -n "${DOMAIN:-}" && -n "${VAULT_ADDR:-}" && -n "${SERVICE_USER:-}" ]] \
  || die "DOMAIN, VAULT_ADDR and SERVICE_USER must be set in /etc/skysolve/install.env"
[[ -r /etc/skysolve/approle.env ]] || die "missing /etc/skysolve/approle.env"
# shellcheck source=/dev/null
. /etc/skysolve/approle.env
[[ -n "${VAULT_ROLE_ID:-}" && -n "${VAULT_SECRET_ID:-}" ]] \
  || die "no AppRole credentials in /etc/skysolve/approle.env"

if [[ "${1:-}" != "--force" && -f "$DIR/fullchain.pem" ]] \
  && openssl x509 -in "$DIR/fullchain.pem" -noout -checkend $((RENEW_BELOW_DAYS * 86400)) >/dev/null 2>&1; then
  echo "skysolve-renew-tls: $DOMAIN valid beyond ${RENEW_BELOW_DAYS}d, nothing to do"
  exit 0
fi

staging=$(mktemp -d)
chmod 0700 "$staging"
trap 'rm -rf "$staging"' EXIT

token=$(printf '{"role_id":"%s","secret_id":"%s"}' "$VAULT_ROLE_ID" "$VAULT_SECRET_ID" \
  | curl -sS --fail-with-body -X POST "$VAULT_ADDR/v1/auth/approle/login" --data @- \
  | python3 -c 'import json,sys; sys.stdout.write(json.load(sys.stdin)["auth"]["client_token"])') \
  || die "AppRole login failed (is vault-k2 sealed?)"

printf 'X-Vault-Token: %s\n' "$token" \
  | curl -sS --fail-with-body -H @- -X POST "$VAULT_ADDR/v1/pki_int/issue/skysolve" \
    --data "{\"common_name\":\"$DOMAIN\",\"ttl\":\"8760h\"}" \
  > "$staging/issued.json" || die "pki_int/issue/skysolve failed"

python3 - "$staging" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
d = json.loads((out / "issued.json").read_text())["data"]
chain, seen = [d["certificate"].strip()], {d["certificate"].strip()}
for c in (d.get("ca_chain") or [d["issuing_ca"]]):
    c_clean = c.strip()
    if c_clean and c_clean not in seen:
        seen.add(c_clean)
        chain.append(c_clean)
(out / "fullchain.pem").write_text("\n".join(chain) + "\n")
(out / "key.pem").write_text(d["private_key"].strip() + "\n")
if len(chain) >= 2:
    (out / "subroot-ca.pem").write_text(chain[1] + "\n")
    (out / "root-ca.pem").write_text(chain[-1] + "\n")
PY

[[ $(openssl x509 -noout -pubkey -in "$staging/fullchain.pem" | openssl sha256) == \
   $(openssl pkey -pubout -in "$staging/key.pem" | openssl sha256) ]] \
  || die "issued key does not match issued certificate"
openssl x509 -in "$staging/fullchain.pem" -noout -checkend 0 \
  || die "issued certificate is already expired"

install -d -m 0750 -o root -g "$SERVICE_USER" "$DIR"
install -m 0644 "$staging/fullchain.pem" "$DIR/fullchain.pem"
install -m 0640 -o root -g "$SERVICE_USER" "$staging/key.pem" "$DIR/key.pem"
[[ -f "$staging/subroot-ca.pem" ]] && install -m 0644 "$staging/subroot-ca.pem" "$DIR/subroot-ca.pem"
[[ -f "$staging/root-ca.pem" ]] && install -m 0644 "$staging/root-ca.pem" "$DIR/root-ca.pem"

systemctl try-restart skysolve.service || true
echo "skysolve-renew-tls: issued $DOMAIN from AppSynergy pki_int, $(openssl x509 -in "$DIR/fullchain.pem" -noout -enddate)"
