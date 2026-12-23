<p align="center">
  <img src="docs/assets/logo.png" alt="SkySolve Emblem" width="184" height="184">
</p>

<h1 align="center">SkySolve</h1>

<p align="center">
  <strong>Zero-Trust, All-Weather Raw-Sensor Positioning, Navigation &amp; Timing (PNT)</strong><br>
  <em>Pure-Rust Astrometry &amp; Geophysics · CUDA PTX Micro-Nets · Offline WebAssembly · Native iOS 17+ 14-Bit Bayer RAW &amp; LiDAR</em>
</p>

<p align="center">
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2021_Edition_(Zero_ML_Crates)-dea584?logo=rust" alt="Rust 2021"></a>
  <a href="cuda/pnt_kernels.cu"><img src="https://img.shields.io/badge/CUDA_PTX-sm__89_(RTX_4090)-76b900?logo=nvidia" alt="CUDA PTX"></a>
  <a href="src/bridge.rs"><img src="https://img.shields.io/badge/WASM-Offline_Zero--Network-654ff0?logo=webassembly" alt="WebAssembly"></a>
  <a href="ios/SkySolve.xcodeproj"><img src="https://img.shields.io/badge/iOS_17%2B-14--Bit_Bayer_RAW_%2B_LiDAR-000000?logo=apple" alt="iOS 17+"></a>
  <a href="src/nmea.rs"><img src="https://img.shields.io/badge/Output-NMEA--0183_(GGA_%C2%B7_RMC_%C2%B7_ZDA_%C2%B7_GST)-0b6bcb" alt="NMEA-0183"></a>
  <a href="server/auth/service.ts"><img src="https://img.shields.io/badge/Auth-OIDC_1.0_%2B_OAuth_2.1_PKCE-1f883d" alt="OIDC 1.0 + PKCE"></a>
</p>

<p align="center">
  <a href="#system-architecture">Architecture</a> ·
  <a href="#all-weather-operating-regimes">All-Weather Regimes</a> ·
  <a href="#empirical-benchmarks--ab-ablation">Benchmarks</a> ·
  <a href="#physical--mathematical-foundations">Physics &amp; Math</a> ·
  <a href="#build--cli-reference">Build &amp; CLI</a> ·
  <a href="#native-ios-17-hardware-client">Native iOS App</a> ·
  <a href="#production-https--oidc-deployment">Production HTTPS &amp; OIDC</a>
</p>

---

**SkySolve** is an autonomous, zero-trust GPS replacement for **Positioning, Navigation, and Timing (PNT)**. Satellite GNSS signals reach Earth's surface at roughly $-130\text{ dBm}$—fainter than thermal noise—making them trivial to jam, spoof, or block indoors and in urban or terrain canyons. SkySolve eliminates RF dependency altogether by solving **independent UTC time**, **WGS-84 latitude, longitude, and altitude**, **calibrated $1\sigma$ metric covariance**, and standard **NMEA-0183 telemetry** directly from passive optical, inertial, geomagnetic, and barometric sensor physics.

Consumer display-referred camera pipelines destroy faint astronomical and atmospheric radiometry through 8-bit clipping, aggressive spatial chroma denoising, local tone-mapping, and nonlinear sRGB gamma curves. SkySolve operates directly on **10–16 bit un-demosaiced linear Bayer CMOS photon counts** (and uncompressed `.DNG` exposures) fused with **100 Hz 6-axis MEMS IMU specific-force and angular-rate traces**, **calibrated 3-axis vector magnetometry**, and **barometric static pressure**—extracting sub-pixel star/planet PSFs through haze, phase-invariant lunar limb arcs from thin crescents to full Moons, and circumsolar Mie/Rayleigh radiance dipoles through thick overcast cloud decks.

---

## System Architecture

SkySolve enforces a **Physics-Gated Hybrid** design. Three compact `i16`-quantized perception micro-networks (`data/perception.bin`, **`20,528 bytes` total**, `< 0.4 ms` CPU/WASM latency, trained via custom CUDA PTX kernels over `libcuda.so.1` Driver API FFI with **zero external ML dependencies**) reject raw-sensor artifacts and estimate non-Gaussian sky/gait priors, while **100% of navigation and clock states are solved by exact `f64` orbital mechanics, spherical harmonics, Wahba SVD, and a 15-state Error-State Extended Kalman Filter (ES-EKF)** guarded by $3\sigma$ physical consistency checks.

```mermaid
flowchart TD
    subgraph Hardware["Passive Physical Observables (Zero RF · Zero Network)"]
        RAW["10-16 Bit Linear Bayer CMOS Burst & DNG (13mm · 24mm · 77mm)"]
        IMU["100 Hz 6-Axis MEMS IMU (Specific Force + Angular Velocity)"]
        MAG["Calibrated 3-Axis Magnetometer + Barometric Static Pressure"]
        DEPTH["640px Video Stream & ARKit LiDAR (Monocular VIO + RGB-D Atlas)"]
    end

    subgraph FrontEnd["Linear Radiometric Front-End (src/raw.rs)"]
        STACK["Gyro-Warped SO(3) Shift-and-Add Stacker (Temporal Hot-Pixel Rejection)"]
        LIMB["Phase-Invariant Lunar Limb Solver (Outward-Normal Hough + Huber Circle)"]
    end

    subgraph Perception["Quantized i16 Perception Micro-Nets (20.5 KB · 3-Sigma Gated)"]
        STAR["StarPatchNet (2,275 params · Low-SNR PSF Discriminator + Sub-px Offset)"]
        DOME["SkyDomeNet (4,733 params · Cloud/Glare/Building Mask + Solar Prior)"]
        GAIT["ImuMotionNet (2,933 params · Motion Regime + Inertial Speed Prior)"]
    end

    subgraph Inversion["Exact f64 Astrometric & Geophysical Solvers"]
        EPH["DE421 Quintic Lagrange Moon · VSOP87 Sun · Standish Planets · 2,536 HYG Stars"]
        GEO["NOAA/BGS WMM-2025 (n=1..12) + Pressure/Temp Saemundsson Refraction"]
        SIGHT["Unified All-Weather Sight Solver (src/sky.rs · Wahba SVD + Cramer-Rao Cov)"]
    end

    subgraph Filter["Continuous Zero-Trust State Estimation (src/nav.rs · src/vision.rs)"]
        CLOCK["2-State Kalman DisciplinedClock (Offset + Crystal Drift ppm · 3.2-Sigma Gate)"]
        ESEKF["15-State Error-State EKF (WGS-84 Pos · ENU Vel · Attitude · Accel/Gyro Bias)"]
        VIO["Gyro-Derotated FAST+FERN VIO & P3P RANSAC 3D Scene Relocalizer"]
    end

    NMEA["WGS-84 PNT Solution + 1-Sigma Metric Covariance + NMEA-0183 ($GPGGA · $GPRMC · $GPZDA · $GPGST)"]

    RAW --> STACK
    IMU --> STACK
    STACK --> LIMB --> SIGHT
    STACK --> STAR -->|"3-Sigma PSF Gate"| SIGHT
    STACK --> DOME -->|"CIE-Perez + Rayleigh Gate"| SIGHT
    IMU --> GAIT -->|"ZUPT + Speed Constraint"| ESEKF
    EPH --> SIGHT
    MAG --> GEO --> SIGHT
    SIGHT --> CLOCK --> ESEKF
    SIGHT --> ESEKF
    DEPTH --> VIO --> ESEKF
    MAG --> ESEKF
    ESEKF --> NMEA
```

---

## All-Weather Operating Regimes

SkySolve transitions seamlessly across clear night skies, twilight haze, broad daylight, thick stratus overcast, and indoor optical blackouts—never reading unverified device wall clocks, cellular timing, Wi-Fi BSSIDs, or GNSS receivers:

| Weather / Environment Regime | Raw Sensor Observables | Independent UTC? | Measured Single-Sight / Trajectory Accuracy |
| :--- | :--- | :---: | :--- |
| **Clear or Hazy Night & Twilight** | $\ge 4$ stars/planets (`R - αB` haze band, 16-frame gyro stack) + sunlit lunar limb + low-jerk gravity | **Yes** (location-free) | **`10.24 s` UTC P50 · `4.99 km` Pos P50** (cold-start) |
| **Broken-Cloud Gap / Moonless Twilight** | $4$ stars (+ visible planets) through cloud breaks + `DisciplinedClock` holdover | Holdover (`ppm`-tracked) | **`383 m` Pos P50** (`538 m` P95, `12 / 12` sights) |
| **Broad-Daylight Sun + Moon** | Direct solar centroid + daytime lunar limb arc (`0` stars) + barometric refraction + gravity | **Yes** (5-step parallax) | **`14.42 s` UTC P50 · `5.52 km` Pos P50** (`6 / 6` global sites) |
| **Heavy Overcast / Rain / Stratus** | 14–16b linear sky-dome CIE-Perez + Rayleigh dipole (`SkyDomeNet`-masked) + **WMM-2025** $\mathbf{B}$ field | Holdover or geomagnetic cold-start | **`7.53°` Sun P50** (`11.31°` heavy-cloud P50 vs. `55.06°` static) |
| **Indoor / Storm Optical Blackout** | 100 Hz 6-axis IMU + `ImuMotionNet` ZUPT/pedestrian speed prior + gyro-derotated FAST+FERN VIO + barometer | Holdover (`ppm`-tracked) | **`11.6 m` median drift** over 60 s (`~80 m`) GPS-denied walk |
| **Surveyed Facility / Urban Canyon** | Live 640-px frame matched against a locally surveyed LiDAR / RGB-D `.atlas` map | Holdover | **Sub-decimeter (`< 0.10 m`)** 6-DoF relocalization |

---

## Empirical Benchmarks & A/B Ablation

Unconstrained neural localization models hallucinate arbitrary coordinates outside their training distribution, whereas purely static heuristics fail on cloud-edge forward-scattering spikes ("silver linings"), sunlit building walls, sub-4$\sigma$ twilight star PSFs, and pocket/handheld gait oscillations.

In SkySolve, [`src/bin/train_pnt.rs`](src/bin/train_pnt.rs) benchmarks every neural head against an analytical static baseline on held-out validation scenes and **only enables a head's bitflag (`flags = 0b111`) in `data/perception.bin` if the physics-gated hybrid strictly beats the pure-static control**.

### 1. Held-Out Perception Micro-Net Ablation (`target/release/train_pnt`)

| Micro-Network (`20,528 B` combined binary) | Pure Static Physics Control | Physics-Gated Hybrid | Empirical Gain |
| :--- | :--- | :--- | :--- |
| **`SkyDomeNet`** (`4,733` params · $8\times 16$ polar radiance/chromaticity dome across broken cumulus, buildings, lens glare & partial FOVs) | `54.46°` P50 (`109.20°` P95)<br>`55.06°` heavy-overcast P50 | **`7.53°` P50** (`36.11°` P95)<br>**`11.31°` heavy-overcast P50** | **7.2× lower median solar vector error** (`0.37 ms`/solve) |
| **`StarPatchNet`** (`2,275` params · $7\times 7$ dual-band PSF classifier + sub-pixel centroid regressor, $N = 8,192$) | `F1 = 0.6114` (`2,315` false positives)<br>`0.267 px` centroid RMS | **`F1 = 0.9822`** (`61` false positives)<br>**`0.220 px` centroid RMS** | **38× fewer false star detections** in haze & cloud wisps |
| **`ImuMotionNet`** (`2,933` params · 24-feature time/spectral 100 Hz 6-axis window, $N = 8,192$) | `70.0%` regime accuracy<br>`8.456 m/s` speed RMSE | **`100.0%` regime accuracy**<br>**`1.225 m/s` speed RMSE** | **6.9× lower inertial speed RMSE** |

### 2. End-to-End 6-Regime PNT Benchmark (`target/release/skybench --all-weather --ab-compare`)

| Benchmark Suite | Legacy 8-Bit / Static Control | SkySolve Raw-Sensor Hybrid | Improvement |
| :--- | :--- | :--- | :--- |
| **Cold-Start Night PNT** (`16`-frame linear burst stack + EKF gravity leveling vs. single 8-bit frame) | `103.00 s` UTC P50<br>`52.81 km` Position P50 | **`10.24 s` UTC P50**<br>**`4.99 km` Position P50** | **10.1× timing accuracy**<br>**10.6× position accuracy** |
| **All-Phase Lunar Astrometry** ($35^\circ$ crescent $\to 90^\circ$ quarter $\to 180^\circ$ full, $f = 1500\text{ px}$) | `2.983 px` phase centroid bias<br>(`~765 s` UTC / `~354 km` lon bias) | **`0.198 px` limb fit error**<br>(`~51 s` UTC / `~23 km` single-frame) | **15.1× lower lunar phase bias** |
| **4-Star Broken-Cloud / Twilight Sight** (with disciplined clock prior) | `0 / 12` fixes (requires $\ge 6$ stars) | **`12 / 12` fixes · `383 m` P50** (`538 m` P95) | Unlocks cloud-gap astrometry |
| **Broad-Daylight Sun + Moon Cold-Start** (`0` stars, 6 global sites) | Unsupported (`0 / 6`) | **`6 / 6` sites · `14.42 s` UTC P50 · `5.52 km` Pos P50** | Full daytime zero-star cold-start |
| **60 s GPS-Denied Storm / Indoor Walk** (`~80 m` handheld trajectory) | `15.8 m` P50 (`29.5 m` P95) | **`11.6 m` P50 (`17.3 m` P95)** | **1.7× tighter P95 dead-reckoning** |

---

## Physical & Mathematical Foundations

### 1. Gyro-Warped $\mathrm{SO}(3)$ Linear Burst Radiometry ([`src/raw.rs`](src/raw.rs))
Given $N$ raw 10–16 bit Bayer (`RGGB`/`BGGR`/`GRBG`/`GBRG`) or linear exposures at monotonic timestamps $t_0, \dots, t_{N-1}$ with 100 Hz camera-frame angular velocity $\boldsymbol{\omega}_{\text{cam}}(t)$, SkySolve integrates the exact inter-frame rotation $R_k = \prod \exp([\boldsymbol{\omega}_{\text{cam}}\,\Delta t]_\times) \in \mathrm{SO}(3)$ and projects each exposure onto the reference focal plane via $H_k = K R_k K^{-1}$. Temporal outlier rejection eliminates fixed-pattern CMOS hot pixels while achieving $\sqrt{N}$ shot-noise reduction alongside a long-wavelength Mie-haze channel $L_{\text{haze}} = \max(0, R - \alpha B)$.

### 2. Location-Free Lunar UTC & 2-State Kalman `DisciplinedClock` ([`src/ephemeris.rs`](src/ephemeris.rs), [`src/sky.rs`](src/sky.rs), [`src/nav.rs`](src/nav.rs))
The Moon moves across the ICRS celestial sphere at $\sim 0.55''/\text{s}$ while exhibiting up to $\sim 1^\circ$ of topocentric diurnal parallax. Simultaneously locking 3D camera attitude in ICRS (via 4-star geometric hashing over 2,536 HYG v3.8 stars, Wahba SVD, and Standish J2000 bright-planet refinement) and the Moon's true center of figure (via outward-normal bilinear gradient NMS, Hough center voting, and Huber-reweighted Gauss-Newton circle fitting along the sunlit limb) determines **independent absolute UTC** via 5-step topocentric parallax contraction over 6-point quintic Lagrange JPL DE421 tables. Verified UTC fixes discipline a 2-state `[offset_s, drift_ppm]` Kalman clock filter that tracks local quartz crystal frequency skew and gates out $>3.2\sigma$ timing anomalies.

### 3. Overcast CIE-Perez Sky-Dome Inversion & NOAA WMM-2025 ([`src/raw.rs`](src/raw.rs), [`src/geophys.rs`](src/geophys.rs))
Even beneath opaque stratus overcast ($\tau > 10$), anisotropic Mie multiple scattering preserves an $8\text{–}25\%$ circumsolar radiance gradient modulated by zenith-brightened CIE luminance $\text{CIE}(z) = (1 + b\cos z)/(1 + b)$. While clipped or crushed in 8-bit JPEG/WebRTC video, this gradient is cleanly resolved in 14–16 bit linear Bayer super-pixels. `SkyDomeNet` masks out horizon buildings, tree canopies, and cloud-edge silver-lining spikes, feeding a $3\sigma$-gated weighted least-squares inversion over CIE-normalized linear radiance $L(\mathbf{d})/\text{CIE}(z)$ and centered Rayleigh $(B-R)/(B+R)$ chromaticity. Combining this solar vector with all 90 official NOAA/BGS **WMM-2025** ($n = 1..12$) spherical harmonic Gauss coefficients + secular rates and 2-step fixed-point Saemundsson barometric refraction yields overcast WGS-84 fixes across all seasons.

### 4. 15-State Error-State EKF, Monocular VIO & NMEA-0183 ([`src/nav.rs`](src/nav.rs), [`src/vision.rs`](src/vision.rs), [`src/nmea.rs`](src/nmea.rs))
Between celestial sights, a 15-state Error-State EKF integrates 100 Hz strapdown inertial kinematics over nominal WGS-84 geodetic coordinates, ENU velocity, attitude $q_{\text{body}\to\text{ENU}}$, accelerometer bias, and gyroscope bias while propagating error covariance $P \in \mathbb{R}^{15\times 15}$ over $\delta\mathbf{x} = [\delta\mathbf{p}, \delta\mathbf{v}, \delta\boldsymbol{\theta}, \delta\mathbf{b}_a, \delta\mathbf{b}_g]^T$. Low-jerk stationary bursts converge gravity tilt uncertainty below $0.01^\circ$; barometric pressure stabilizes vertical altitude; `ImuMotionNet` applies ZUPT and pedestrian speed constraints; and gyro-derotated FAST features + 128-bit FERN descriptors provide monocular optical-flow odometry. Every state update emits checksummed NMEA-0183 `$GPGGA`, `$GPRMC`, `$GPZDA`, and `$GPGST` (1-sigma latitude/longitude/altitude meter error ellipse) sentences.

---

## Build & CLI Reference

### Prerequisites
- **Rust** `1.80+` with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- **Bun** `1.5.0+` for single-file WASM/PWA bundling, strict TypeScript checking (`bun check`), and the HTTPS/Unix-socket OIDC server
- **CUDA Toolkit** (`nvcc` + `libcuda.so.1` driver, optional — required only for GPU `train_pnt` execution)
- **Xcode 15.4+** (`iOS 17.0+`, optional — for building [`ios/SkySolve.xcodeproj`](ios/SkySolve.xcodeproj))

### Compile, Test & Verify

```sh
# 1. Build optimized native CLI binaries (skysolve_pnt, skybench, train_pnt, atlas)
cargo build --release --locked --bins

# 2. Build the isolated Consumer (dist/index.html + iOS) and Admin (dist/admin.html) bundles
bun run build

# 3. Run strict TypeScript check, all 21 Rust unit tests, and WASM + CLI isolation verification
bun run check

# 4. Verify SHA-256 cryptographic integrity across every tracked repository file
sha256sum -c MANIFEST.sha256
```

### Standalone Rust CLI Operations

```sh
# Multi-phase cold-start night -> daytime overcast -> indoor dead-reckoning NMEA-0183 self-test
target/release/skysolve_pnt --self-test --nmea

# Replay an iPhone 15 Pro 14/16-bit Bayer RAW + 100 Hz IMU .skypack capture
target/release/skysolve_pnt replay path/to/capture.skypack --nmea

# Solve an uncompressed 12–16 bit DNG/TIFF RAW sky exposure with gravity & magnetometer vectors
target/release/skysolve_pnt dng exposure.dng --up 0.0,0.42,-0.91 --mag 4.2,-21.5,38.0 --nmea

# Inspect a .skypack sensor packet or perception.bin model artifact as structured JSON
target/release/skysolve_pnt inspect path/to/capture.skypack
target/release/skysolve_pnt model-info data/perception.bin

# Run the 6-regime all-weather PNT & perception A/B ablation benchmark
target/release/skybench --all-weather --ab-compare

# Train perception micro-nets from scratch on GPU or warm-start fine-tune on real .skypack captures
target/release/train_pnt
target/release/train_pnt --ingest /var/lib/skysolve/captures
```

---

## Native iOS 17+ Hardware Client

Browser sandboxes restrict WebRTC camera streams on iOS to 8-bit tone-mapped YUV. The native Xcode application ([`ios/SkySolve.xcodeproj`](ios/SkySolve.xcodeproj)) interfaces directly with Apple's low-level camera, inertial, LiDAR, and Secure Enclave / Keychain APIs on **iPhone 15 Pro** (`iOS 17.0+`):

- **Silent Dual-Camera Radiometry ([`OpticsCaptureEngine.swift`](ios/SkySolve/Sensors/OpticsCaptureEngine.swift))**: Streams simultaneous 10-bit/8-bit BiPlanar feeds across the **0.5× Ultra-Wide (108.6° HFOV)** and **Front TrueDepth** cameras via `AVCaptureMultiCamSession`, undoing ISP white-balance gains to recover calibrated 16-bit linear RGGB spectral radiance alongside factory intrinsics, skyline horizon lock, and live FAST/Shi-Tomasi visual feature tracks with zero shutter noise.
- **100 Hz CoreMotion & Barometry ([`MotionSensorHub.swift`](ios/SkySolve/Sensors/MotionSensorHub.swift))**: Streams 100 Hz zenith-positive specific force (`accel`), 3-axis `gyro`, calibrated geomagnetic vector (`mag_ut`), and `CMAltimeter` pressure (`hPa`).
- **Tactile Consumer Live Visor & Read-Only Nerd Stats ([`LiveVisorSheet.swift`](ios/SkySolve/UI/LiveVisorSheet.swift), [`NerdStatsSheet.swift`](ios/SkySolve/UI/NerdStatsSheet.swift))**: 100% automatic continuous sky and skyline positioning with landmark reticles, horizon alignment glow, overhead Sky Compass PiP, animated Sky Lock confidence ring, haptic lock confirmation, and an optional read-only **Stats for Nerds** physics HUD.
- **Strict Reference Isolation ([`ReferenceLocationTracker.swift`](ios/SkySolve/Sensors/ReferenceLocationTracker.swift))**: `CLLocationManager` is isolated strictly for appending `EVALTRTH` calibration footers to background `.skypack` uploads when signed in; `OpticsWebBridge` and the live PNT solver have zero access to CoreLocation.
- **Native First-Party Sign-In & Silent Sync ([`OidcAuthManager.swift`](ios/SkySolve/Bridge/OidcAuthManager.swift), [`TelemetrySyncClient.swift`](ios/SkySolve/Bridge/TelemetrySyncClient.swift), [`Info.plist`](ios/SkySolve/Info.plist))**: Native SwiftUI Sign-In sheet with iOS Keychain autofill authenticating directly over `SkySolveTlsSession` (`POST /api/auth/token`, trusting the bundled CA anchor with zero browser popups), device-only Keychain token storage, single-flight coalesced `refresh_token` rotation, SHA-256 upload integrity headers, and automatic `NWPathMonitor` background queue synchronization.

### Sync & Deploy to Mac + Paired iPhone 15 Pro

Non-interactive SSH sessions cannot unlock macOS `login.keychain-db` for Apple `codesign`. To sync from the Linux server (`appsynergy`) to the Mac build host (`192.168.101.21`) and pop the keychain password prompt directly on the Mac desktop:

```sh
# 1. Sync repository working tree to ~/SkySolve on the Mac
rsync -az --delete \
  --exclude '.git/' --exclude 'target/' --exclude 'node_modules/' \
  --exclude 'var/' --exclude 'ios/build/' --exclude 'ios/build-verify/' \
  ./ imma@192.168.101.21:~/SkySolve/

# 2. Launch deploy-device.sh in Terminal.app on the Mac desktop to prompt for keychain unlock, sign, install & launch
ssh -o BatchMode=yes imma@192.168.101.21 \
  "osascript -e 'tell application \"Terminal\"' -e 'activate' -e 'do script \"cd ~/SkySolve/ios && ./deploy-device.sh\"' -e 'end tell'"
```

---

## Production HTTPS, RBAC & Admin Console Deployment

SkySolve strictly separates consumer navigation from administrative operations across two independent compiled bundles and role-enforced API zones ([`serve.ts`](serve.ts), [`server/router.ts`](server/router.ts)):

1. **Consumer Application (`/`, `dist/index.html`)**: Served publicly with zero login wall so positioning and timing work offline anywhere. Silently caches active `perception.bin` weights (`/api/public/model`) and pre-indexed regional street/atlas geometry (`/api/public/coverage`) in the background via `ETag`. Signed-in users (`contributor` or `admin`) silently contribute stride-gated `.skypack` telemetry packets (`POST /api/telemetry/skypack`).
2. **Dedicated Admin & Analytics Console (`/admin`, `dist/admin.html`)**: Strictly enforced for `role === "admin"` across every `/api/admin/*` route (`401` unauthenticated, `403` non-admin). Houses the 4-canvas PNT Analytics Observatory, responsive Captures & NMEA-0183 inspector, CUDA GPU fine-tuning controls, OpenStreetMap/atlas coverage publishing, and OIDC account & RS256 JWKS key administration.

`serve.ts` binds cleanly to a **local Unix domain socket** (`UNIX_SOCKET=/run/skysolve/skysolve.sock`, `0660`) behind Caddy/Nginx TLS `443`, or terminates **HTTPS directly on TCP `443`** when `CERT` and `KEY` are provided.

```mermaid
sequenceDiagram
    participant iOS as iPhone 15 Pro (OidcAuthManager + Keychain)
    participant Auth as ASWebAuthenticationSession
    participant Edge as HTTPS Domain (https://skysolve.imabee.com)
    participant GPU as Pre-Compiled Rust & CUDA Binaries

    iOS->>Edge: GET https://skysolve.imabee.com/api/auth/config
    Edge-->>iOS: { mode, issuer, discovery_url, client_id, scopes }
    iOS->>Edge: GET /.well-known/openid-configuration & jwks_uri
    iOS->>Auth: /oauth/authorize (PKCE S256 + state + nonce)
    Auth->>Edge: Authenticate (__Host-skysolve_oidc cookie, CSP nonce, CSRF)
    Edge-->>Auth: 303 skysolve://oauth/callback?code=...&state=...&iss=...
    Auth-->>iOS: Callback URL
    iOS->>Edge: POST /oauth/token (code + code_verifier)
    Edge-->>iOS: { access_token, id_token (at_hash), refresh_token }
    Note over iOS: Verify RS256/ES256 JWS via SecKeyVerifySignature + iss, aud, exp, nonce, at_hash -> Keychain
    iOS->>Edge: POST /api/telemetry/skypack (Bearer + X-SkySolve-Content-SHA256)
    Edge->>GPU: skysolve_pnt inspect (blind evaluation vs. EVALTRTH)
    GPU-->>Edge: Blind WGS-84 fix + radiometry + horizontal error (m)
    Edge-->>iOS: 200 OK { ok: true, synced: true }
```

### 1. Provision systemd + TLS `443` Service (Built-In Domain OIDC)

Ready-to-deploy production templates are provided in [`deploy/skysolve.service`](deploy/skysolve.service) and [`deploy/Caddyfile`](deploy/Caddyfile):

```sh
# 1. Build release binaries & isolated consumer + admin bundles
cargo build --release --locked --bins
bun run build

# 2. Provision role-scoped OIDC accounts (scrypt N=16384,r=8,p=1 in /var/lib/skysolve/auth/oidc-state.json 0600)
SKYSOLVE_DATA_DIR=/var/lib/skysolve OIDC_USER_PASSWORD='<strong-admin-secret>' \
  bun serve.ts user create admin --role admin

SKYSOLVE_DATA_DIR=/var/lib/skysolve OIDC_USER_PASSWORD='<strong-field-secret>' \
  bun serve.ts user create collector01 --role contributor

# Optional zero-downtime RS256 signing key rotation (retains prior public keys in /.well-known/jwks.json)
SKYSOLVE_DATA_DIR=/var/lib/skysolve bun serve.ts keys rotate

# 3. Enable hardened systemd daemon
sudo cp deploy/skysolve.service /etc/systemd/system/skysolve.service
sudo systemctl daemon-reload && sudo systemctl enable --now skysolve.service
```

To terminate **TLS `443` directly** in `serve.ts` without an upstream proxy:

```sh
PUBLIC_ORIGIN=https://skysolve.imabee.com \
CERT=/etc/skysolve/tls/fullchain.pem \
KEY=/etc/skysolve/tls/key.pem \
SKYSOLVE_DATA_DIR=/var/lib/skysolve \
bun run start
```

### 2. Federating with an External OIDC Domain (Keycloak, Authentik, Okta, Auth0, Zitadel)

Set `OIDC_ISSUER_URL` in [`deploy/skysolve.service`](deploy/skysolve.service) to delegate authentication to an external identity domain. [`server/auth/service.ts`](server/auth/service.ts) automatically discovers `${OIDC_ISSUER_URL}/.well-known/openid-configuration`, caches `jwks_uri` with `kid`-rotation refresh, and verifies `RS256`, `RS384`, `RS512`, `ES256` (`P-256`), `ES384`, and `EdDSA` (`Ed25519`) Bearer tokens:

```ini
Environment=PUBLIC_ORIGIN=https://skysolve.imabee.com
Environment=OIDC_ISSUER_URL=https://id.imabee.com
Environment=OIDC_CLIENT_ID=skysolve-ios
Environment=OIDC_AUDIENCE=https://skysolve.imabee.com/api
Environment=TRUST_PROXY=true
Environment=UNIX_SOCKET=/run/skysolve/skysolve.sock
```

### Production Endpoints & Configuration Reference

| Route | Auth / Role | Description |
| :--- | :--- | :--- |
| `GET /` · `/sw.js` · `/manifest.webmanifest` | Public (Offline PWA) | Consumer WebAssembly PNT map application |
| `GET /api/public/model` · `/api/public/coverage` | Public (`ETag`) | Silent background `perception.bin` & pre-indexed street/atlas sync |
| `GET /healthz` · `/ca.mobileconfig` | Public | Readiness probe & Apple Root CA trust profile |
| `GET /api/auth/config` · `/.well-known/*` | Public | Domain OIDC Discovery 1.0 & active/rotated JWKS ring |
| `GET\|POST /oauth/authorize` · `/oauth/token` | OAuth 2.1 PKCE `S256` | Native iOS & CLI Authorization Code + rotating refresh tokens |
| `GET\|POST /api/auth/{session,login,logout}` | `__Host-` `HttpOnly` Cookie | First-party web session authentication with CSRF protection |
| `POST /api/telemetry/skypack` | `contributor` \| `admin` | Silent SHA-256-verified `.skypack` ingestion & blind Rust PNT evaluation |
| `GET /admin` | Admin Console Entry | Dedicated Admin & Analytics Console (`dist/admin.html`) |
| `GET /api/admin/{overview,events}` | `admin` only | Full KPIs, 4-canvas analytics series, GPU telemetry & live SSE stream |
| `GET\|POST\|DELETE /api/admin/captures/*` | `admin` only | Capture dataset explorer, NMEA-0183 inspection, upload & deletion |
| `POST /api/admin/training/retrain` · `/models/*` | `admin` only | CUDA `train_pnt` fine-tuning jobs & perception model activation |
| `GET\|POST\|DELETE /api/admin/layers/*` | `admin` only | Server-side `.osm` street vector compiler & 3D `.atlas` publisher |
| `GET\|POST /api/admin/{users,keys/rotate}` | `admin` only | Account provisioning, status toggles & zero-downtime JWKS rotation |

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PUBLIC_ORIGIN` | Request host | Canonical HTTPS origin (`https://skysolve.imabee.com`); blocks Host-header poisoning |
| `UNIX_SOCKET` | *(Unset)* | Unix domain socket path (`/run/skysolve/skysolve.sock`, `0660`) for reverse-proxy deployments |
| `CERT` / `KEY` | *(Unset)* | TLS certificate & private key paths (defaults TCP listener to standard HTTPS `443`) |
| `TRUST_PROXY` | `false` | Honor `X-Real-IP` and `X-Forwarded-*` headers from trusted local proxy |
| `SKYSOLVE_DATA_DIR` | `var/skysolve` | Durable state root (`auth/`, `captures/`, `models/`, `jobs/`) |
| `OIDC_ISSUER_URL` | *(Built-in)* | External OIDC issuer domain URL for federated resource-server mode |
| `OIDC_CLIENT_ID` | `skysolve-ios` | OAuth 2.0 public PKCE client ID advertised by `/api/auth/config` |
| `OIDC_AUDIENCE` | `${PUBLIC_ORIGIN}/api` | Required `aud` claim on incoming Bearer access tokens |
| `OIDC_BOOTSTRAP_USER` / `OIDC_BOOTSTRAP_PASSWORD` | *(Unset)* | Declarative bootstrap of initial `admin` operator from container/systemd secrets |
| `CORS_ALLOWED_ORIGINS` | `${PUBLIC_ORIGIN}` | Explicit comma-separated web origins allowed via CORS |

---

## Wire Formats & Repository Layout

### `SKYPACK1` Binary Container ([`src/pack.rs`](src/pack.rs), [`SkyPackEncoder.swift`](ios/SkySolve/Bridge/SkyPackEncoder.swift))
```text
+------------------+-------------------+----------------------+-------------------+-----------------------+
| "SKYPACK1" (8 B) | hdr_len (u32 LE)  | UTF-8 JSON Header    | pay_len (u32 LE)  | Raw Linear Pixel Data |
+------------------+-------------------+----------------------+-------------------+-----------------------+
| Optional isolated footer (stripped by live solver): "EVALTRTH" (8 B) | eval_len (u32 LE) | JSON Truth   |
+---------------------------------------------------------------------------------------------------------+
```

### Directory Structure
```text
SkySolve/
├── Cargo.toml / Cargo.lock      # Locked Rust crate graph (serde, serde_json, nalgebra 0.33 only)
├── cuda/pnt_kernels.cu          # CUDA C++ forward/backward + AdamW kernels (StarPatchNet, ImuMotionNet, SkyDomeNet)
├── data/
│   ├── stars.bin                # 2,536 HYG v3.8 star unit vectors (mag <= 5.4)
│   ├── lunar.bin                # 2-hour NASA/JPL DE421 Moon & unwrapped Greenwich phase table (2024–2033)
│   ├── perception.bin           # Quantized i16 physics-gated micro-net weights (20,528 bytes, flags=0b111)
│   ├── fern.bin / control.bin   # Learned 128-bit binary visual descriptor & control tables
│   └── land.json                # 1:110m Natural Earth vector coastline map for offline rendering
├── src/
│   ├── ephemeris.rs             # Quintic Lagrange DE421 Moon, VSOP87 Sun, Standish J2000 planets
│   ├── geophys.rs               # 90-term NOAA WMM-2025 spherical harmonics, baro altitude, Saemundsson refraction
│   ├── perception.rs            # Pure-Rust zero-dependency quantized i16 inference & static controls
│   ├── raw.rs                   # 10–16b Bayer/DNG decoder, SO(3) gyro stacker, PSF, lunar limb, CIE-Perez sky-dome
│   ├── sky.rs                   # 4-star geometric hashing, Wahba SVD, unified all-weather PNT solver
│   ├── nav.rs                   # 2-state Kalman DisciplinedClock, 15-state ES-EKF, FAST+FERN monocular VIO
│   ├── vision.rs                # 3D LiDAR/RGB-D scene atlas builder & P3P RANSAC sub-decimeter relocalizer
│   ├── nmea.rs                  # Checksummed NMEA-0183 ($GPGGA, $GPRMC, $GPZDA, $GPGST)
│   ├── pack.rs                  # SKYPACK1 codec & strict EVALTRTH live-solver isolation
│   ├── bridge.rs                # WebAssembly JSON/binary ABI
│   └── bin/                     # skysolve_pnt, skybench, train_pnt, atlas CLI binaries
├── ios/                         # Native iOS 17+ Xcode project (Live Visor HUD, Dual-Cam Radiometry, 100 Hz CoreMotion, OIDC Keychain)
├── deploy/                      # Production systemd unit (skysolve.service), Vault PKI renewal & HTTPS 443 Caddyfile
├── serve.ts / server/           # Canonical OIDC 1.0 + OAuth 2.0 PKCE provider, RBAC router, layer indexer & CUDA job services
├── web/consumer/                # Offline consumer map & Live View PWA (compiled to dist/index.html & iOS)
├── web/admin/                   # Dedicated Admin & 4-Canvas PNT Analytics Console (compiled to dist/admin.html)
├── web/shared/                  # Shared WebAssembly ABI, cryptographic helpers & session client
├── bundle.ts                    # Dual-bundle compiler (consumer dist/index.html + admin dist/admin.html)
└── scripts/                     # Automated zero-trust WASM verification (verify.ts) & E2E RBAC/UI audit (check-ui.py)
```

---

## Zero-Trust Security Invariants

1. **Strict Ground-Truth & Host-Clock Isolation**: The web container enforces `Permissions-Policy: geolocation=()`, the WebAssembly binary imports zero wall-clock or network syscalls, and `pack::decode_live` strips trailing `EVALTRTH` evaluation footers before any live solver execution (verified on every build by [`scripts/verify.ts`](scripts/verify.ts)).
2. **Hardened OAuth 2.1 / OIDC Cryptography**: Mandatory `S256` PKCE, single-use authorization code replay revocation, refresh-token family reuse revocation, `PUBLIC_ORIGIN` Host-header pinning, per-request CSP nonces, `__Host-` HTTPS cookies, and device-only iOS Keychain storage.
3. **Minimal Auditable Dependency Graph**: The Rust core builds `--locked` with three crates (`serde`, `serde_json`, `nalgebra`), and the OIDC/HTTPS server uses built-in `node:crypto` with zero external authentication libraries.

---

## Data Provenance & Attribution

Astronomical catalogues, planetary ephemerides, geomagnetic spherical harmonics, coastline vectors, and third-party crate licenses are documented in [SOURCES.md](SOURCES.md) and [`notices/`](notices/).
