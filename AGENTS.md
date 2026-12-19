# SkySolve Architecture & Deployment Rules

## 1. Strict Consumer vs. Admin Separation
- **Consumer Product (`/` -> `web/consumer/` & Native iOS `ios/SkySolve/`)**:
  - Treat end users like Google Maps consumers: everything happens **automatically and silently under the hood**.
  - Never put file uploaders (`.osm`, `.atlas`, `.skypack`, `.dng`), `"Clear maps"`, camera lens selectors, manual HFOV calibration inputs, weather classification dropdowns, raw NMEA dumps, `"OIDC"` jargon, or admin/system tabs into consumer UI.
  - Optional physics telemetry for enthusiasts belongs strictly in the read-only **Stats for Nerds** sheet (`NerdStatsSheet.swift` / `#nerdDialog`), tucked out of the default navigation flow with zero manual knobs or toggles.
- **Dedicated Admin & Analytics Console (`/admin` -> `web/admin/`)**:
  - Compiled into a separate bundle (`dist/admin.html`) and strictly enforced server-side (`role === "admin"` across `/api/admin/*` in `server/router.ts`).
  - All dataset inspection, 4-canvas PNT analytics, NMEA-0183 inspection, CUDA GPU fine-tuning, `.osm` / `.atlas` coverage publishing (`server/services/layers.ts`), and account/JWKS administration live exclusively here.
- **Zero Demo Language**: Never introduce placeholder domains (`example.com`, `yourdomain.com`) or demo/toy wording anywhere in code, UI, configs, or docs.

## 2. Production Deployment & Mac -> iPhone Workflow
1. **Linux Server (`https://skysolve.imabee.com`)**:
   - Build & verify: `cargo build --release --locked --bins && bun run build && bun run check`
   - Update manifest:
     ```sh
     LC_ALL=C find . -type f -not -path './.git/*' -not -path './target/*' -not -path './node_modules/*' -not -path './var/*' -not -name 'MANIFEST.sha256' | LC_ALL=C sort | xargs sha256sum > MANIFEST.sha256
     ```
   - Deploy service: `sudo systemctl restart skysolve.service`
2. **Mac Sync & On-Mac Keychain Prompt (`imma@192.168.101.21`)**:
   - Sync working tree to Mac:
     ```sh
     rsync -az --delete --exclude '.git/' --exclude 'target/' --exclude 'node_modules/' --exclude 'var/' --exclude 'ios/build/' --exclude 'ios/build-verify/' ./ imma@192.168.101.21:~/SkySolve/
     ```
   - Verify Swift compilation non-interactively first:
     ```sh
     ssh -o BatchMode=yes imma@192.168.101.21 "cd ~/SkySolve/ios && xcodebuild -project SkySolve.xcodeproj -scheme SkySolve -configuration Release -destination 'generic/platform=iOS' -derivedDataPath ~/SkySolve/ios/build-verify CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build"
     ```
   - Because macOS locks `login.keychain-db` over non-interactive SSH (`codesign` `errSecInternalComponent`), trigger the interactive keychain unlock and device deployment prompt **directly on the Mac desktop** via `osascript`:
     ```sh
     ssh -o BatchMode=yes imma@192.168.101.21 "osascript -e 'tell application \"Terminal\"' -e 'activate' -e 'do script \"cd ~/SkySolve/ios && ./deploy-device.sh\"' -e 'end tell'"
     ```
