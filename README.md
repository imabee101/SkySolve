# SkySolve

**Zero-Trust, All-Weather Raw-Sensor Positioning, Navigation & Timing (PNT) in Rust, CUDA PTX, WebAssembly, and Native iOS**

[![Language: Rust 2021](https://img.shields.io/badge/Rust-2021_Edition-dea584?logo=rust)](Cargo.toml)
[![GPU Trainer: CUDA PTX sm_89](https://img.shields.io/badge/CUDA_PTX-RTX_4090_(sm__89)-76b900?logo=nvidia)](cuda/pnt_kernels.cu)
[![Target: WebAssembly](https://img.shields.io/badge/WASM-Offline_Zero--Network-654ff0?logo=webassembly)](src/bridge.rs)
[![Client: Native iOS 17+](https://img.shields.io/badge/iOS_17%2B-14--Bit_Bayer_RAW_%2B_LiDAR-000000?logo=apple)](ios/SkySolve.xcodeproj)
[![Output: NMEA-0183](https://img.shields.io/badge/PNT-NMEA--0183_(%24GPGGA_%24GPRMC_%24GPZDA_%24GPGST)-0b6bcb)](src/nmea.rs)
[![Auth: OIDC 1.0 + PKCE](https://img.shields.io/badge/Auth-OIDC_1.0_%2B_OAuth_2.1_PKCE-1f883d)](oidc.ts)

SkySolve is an offline, zero-trust GPS replacement for **Positioning, Navigation, and Timing (PNT)**. Rather than trusting RF satellite signals—which arrive at roughly $-130\text{ dBm}$ and are readily jammed, spoofed, or obstructed—SkySolve recovers independent **UTC time**, **WGS-84 latitude/longitude/altitude**, **calibrated $1\sigma$ metric covariance**, and **NMEA-0183 sentences** directly from raw optical, inertial, geomagnetic, and barometric physics.

Standard consumer camera pipelines destroy faint atmospheric and astronomical observables through 8-bit quantization, aggressive chroma denoising, local tone-mapping, and nonlinear gamma curves. SkySolve bypasses display-referred rendering by operating on **10–16 bit un-demosaiced linear Bayer CMOS bursts** (and uncompressed `.DNG` frames) fused with **100 Hz 6-axis MEMS IMU traces**, **calibrated 3-axis magnetometry**, and **barometric static pressure**, recovering celestial PsFs through haze, phase-invariant lunar limb geometry from thin crescents to full Moons, and anisotropic Mie/Rayleigh solar polarization-proxy dipoles even beneath thick overcast cloud decks.

---

## Architecture Overview

SkySolve uses a **Physics-Gated Hybrid** architecture: three tiny quantized (`i16`) perception micro-networks (`data/perception.bin`, **`20,528 bytes` total**, `< 0.4 ms` CPU/WASM execution, trained in pure Rust + CUDA PTX via `libcuda.so.1` Driver API FFI with **zero external ML crates**) handle noisy raw-sensor artifact rejection and non-Gaussian priors, while **100% of coordinate, attitude, and clock solutions are computed by exact `f64` orbital mechanics, spherical harmonics, Wahba SVD, and a 15-state Error-State Extended Kalman Filter (ES-EKF)** enforcing $3\sigma$ physical consistency gates.

```mermaid
flowchart TD
    subgraph Sensors["Raw Hardware Observables (Zero RF / Zero Network)"]
        RAW["10-16 Bit Bayer CMOS Burst and DNG (0.5x · 1x · 3x)"]
        IMU["100 Hz 6-Axis MEMS IMU (Specific Force + Angular Rate)"]
        MAG["Calibrated 3-Axis Magnetometer + Barometric Pressure"]
        LIDAR["Live 640px Video and ARKit LiDAR (VIO + RGB-D Survey)"]
    end

    subgraph Radiometry["Linear Radiometric Front-End (src/raw.rs)"]
        STACK["Gyro-Warped SO(3) Shift-and-Add Stacker (Hot-Pixel Clipping)"]
        LIMB["Phase-Invariant Lunar Limb Solver (Outward-Normal Hough + Huber Circle)"]
    end

    subgraph MicroNets["Quantized i16 Perception Micro-Nets (20.5 KB · 3-Sigma Gated)"]
        STARNET["StarPatchNet (2.3K params · Low-SNR PSF Filter + Sub-px Offset)"]
        SKYNET["SkyDomeNet (4.7K params · Cloud/Glare Mask + Overcast Sun Prior)"]
        IMUNET["ImuMotionNet (2.9K params · Motion Regime + Inertial Speed Prior)"]
    end

    subgraph Physics["Exact f64 Astrometric and Geophysical Inversion"]
        EPH["DE421 Quintic Lagrange Moon · VSOP87 Sun · Standish Planets · HYG 2,536 Stars"]
        GEO["NOAA/BGS WMM-2025 (n=1..12) + Pressure/Temp Saemundsson Refraction"]
        SOLVE["Unified All-Weather Sight Solver (src/sky.rs · Wahba SVD + Covariance)"]
    end

    subgraph StateEst["Continuous Zero-Trust State Estimation (src/nav.rs · src/vision.rs)"]
        CLK["2-State Kalman DisciplinedClock (Offset + Crystal Skew ppm · 3.2-Sigma Gate)"]
        EKF["15-State Error-State EKF (WGS-84 Pos · Vel · Attitude · Accel/Gyro Biases)"]
        VIO["Gyro-Derotated FAST+FERN VIO and Registered 3D Scene Atlas"]
    end

    OUT["WGS-84 PNT Solution + 1-Sigma Covariance + NMEA-0183 (GGA · RMC · ZDA · GST)"]

    RAW --> STACK
    IMU --> STACK
    STACK --> LIMB
    STACK --> STARNET
    STACK --> SKYNET
    IMU --> IMUNET
    LIMB --> SOLVE
    STARNET -->|"3-Sigma Gate"| SOLVE
    SKYNET -->|"CIE-Perez + Rayleigh Gate"| SOLVE
    EPH --> SOLVE
    MAG --> GEO --> SOLVE
    SOLVE --> CLK --> EKF
    SOLVE --> EKF
    IMUNET -->|"ZUPT + Speed Prior"| EKF
    LIDAR --> VIO --> EKF
    MAG --> EKF
    EKF --> OUT
```

---

## All-Weather Operating Regimes

SkySolve automatically transitions across six physical regimes without trusting device wall clocks, cell towers, Wi-Fi BSSIDs, or satellite GNSS:

| Sky / Environment Regime | Primary Raw Observables | Independent UTC? | Demonstrated Accuracy |
| :--- | :--- | :---: | :--- |
| **Clear / Hazy Night & Twilight** | $\ge 4$ stars/planets (`R - αB` haze channel, 16-frame gyro stack) + sunlit lunar limb + low-jerk gravity | **Yes** (location-free) | **`10.24 s` UTC P50 · `4.99 km` Pos P50** (single-sight cold-start) |
| **Broken-Cloud Gap / Moonless Twilight** | Only $4$ stars (+ visible bright planets) through cloud holes + `DisciplinedClock` holdover | Holdover (`ppm`-tracked) | **`383 m` Pos P50** (`538 m` P95, `12/12` sights solved) |
| **Broad-Daylight Sun + Moon** | Direct solar centroid + daytime lunar limb arc (`0` stars) + barometric refraction + gravity | **Yes** (5-step parallax) | **`14.42 s` UTC P50 · `5.52 km` Pos P50** (`6/6` global sites) |
| **Heavy Overcast / Rain / Stratus** | 14–16b linear sky-dome CIE-Perez + Rayleigh chromaticity (`SkyDomeNet`-masked) + **WMM-2025** $\mathbf{B}$ vector | Holdover or geomagnetic cold-start | **`7.53°` Sun P50** (`11.31°` heavy-cloud P50 vs. `55.06°` static) |
| **Indoor / Storm Optical Blackout** | 100 Hz 6-axis IMU + `ImuMotionNet` ZUPT/pedestrian speed prior + gyro-derotated FAST+FERN VIO + barometer | Holdover (`ppm`-tracked) | **`11.6 m` median drift** over 60 s / ~80 m GPS-denied walk |
| **Registered Local Facility / Canyon** | Monocular camera frame matched against a locally surveyed LiDAR / RGB-D `.atlas` point cloud | Holdover | **Sub-decimeter (`< 0.10 m`)** metric relocalization |

---

## Empirical Benchmarks & RTX 4090 A/B Ablation

Pure end-to-end neural localization hallucinates unconstrained coordinates outside its training distribution, while purely static threshold/least-squares pipelines break down on bright cloud-edge scattering ("silver linings"), urban building silhouettes, low-SNR twilight PSFs, and handheld gait dynamics.

In SkySolve, `train_pnt` evaluates every neural head against a strict analytical/static control on held-out validation data and **only sets the enable bit (`flags = 0b111`) in `data/perception.bin` if the physics-gated hybrid strictly outperforms the static baseline**:

### 1. Held-Out Perception Micro-Net Ablation (`cargo run --release --locked --bin train_pnt`)

| Subsystem (`data/perception.bin` = `20,528 B` total) | Pure Static Physics Control | Physics-Gated Hybrid | Measured Gain |
| :--- | :--- | :--- | :--- |
| **`SkyDomeNet`** (`4,733` params · $8\times 16$ polar radiance/chromaticity dome across broken clouds, buildings, glare & partial FOVs) | `54.46°` P50 (`109.20°` P95)<br>`55.06°` heavy-overcast P50 | **`7.53°` P50** (`36.11°` P95)<br>**`11.31°` heavy-overcast P50** | **7.2× lower median solar angular error** (`0.37 ms`/solve) |
| **`StarPatchNet`** (`2,275` params · $7\times 7$ dual-band PSF discriminator + sub-pixel centroid regressor, $N = 8,192$) | `F1 = 0.6114` (`2,315` false positives)<br>`0.267 px` centroid RMS | **`F1 = 0.9822`** (`61` false positives)<br>**`0.220 px` centroid RMS** | **38× fewer false celestial peaks** in haze & cloud wisps |
| **`ImuMotionNet`** (`2,933` params · 24-feature time/spectral 100 Hz 6-axis window, $N = 8,192$) | `70.0%` regime accuracy<br>`8.456 m/s` speed RMSE | **`100.0%` regime accuracy**<br>**`1.225 m/s` speed RMSE** | **6.9× lower inertial velocity error** |

### 2. End-to-End 6-Regime PNT Benchmark (`cargo run --release --locked --bin skybench -- --all-weather --ab-compare`)

| Benchmark Scenario | Legacy 8-Bit / Static Baseline | SkySolve Raw-Sensor Hybrid | Improvement |
| :--- | :--- | :--- | :--- |
| **Cold-Start Night PNT** (`16`-frame linear burst stack + EKF tilt leveling vs. single 8-bit frame) | `103.00 s` UTC P50<br>`52.81 km` Position P50 | **`10.24 s` UTC P50**<br>**`4.99 km` Position P50** | **10.1× timing accuracy**<br>**10.6× position accuracy** |
| **All-Phase Lunar Astrometry** ($35^\circ$ thin crescent $\to 90^\circ$ quarter $\to 180^\circ$ full, $f = 1500\text{ px}$) | `2.983 px` phase centroid bias<br>(`~765 s` UTC / `~354 km` lon bias) | **`0.198 px` limb fit error**<br>(`~51 s` UTC / `~23 km` single-frame) | **15.1× lower lunar phase bias** |
| **4-Star Cloud-Gap / Twilight** (with disciplined clock prior) | `0 / 12` fixes (requires $\ge 6$ stars) | **`12 / 12` fixes · `383 m` P50** (`538 m` P95) | Unlocks cloud-gap astrometry |
| **Broad-Daylight Sun + Moon Cold-Start** (`0` stars, 6 global sites) | Unsupported (`0 / 6`) | **`6 / 6` sites · `14.42 s` UTC P50 · `5.52 km` Pos P50** | Full daytime zero-star cold-start |
| **60 s GPS-Denied Storm / Indoor Walk** (`~80 m` pocket/handheld trajectory) | `15.8 m` P50 (`29.5 m` P95) | **`11.6 m` P50 (`17.3 m` P95)** | **1.7× tighter P95 dead-reckoning** |

---

## Physical & Mathematical Foundations

### 1. Gyro-Warped Multi-Frame Linear Radiometry (`src/raw.rs`)
Given $N$ raw 10–16 bit Bayer (`RGGB`/`BGGR`/`GRBG`/`GBRG`) or linear frames captured at monotonic timestamps $t_0, \dots, t_{N-1}$ alongside 100 Hz gyroscope angular rates $\boldsymbol{\omega}_{\text{cam}}(t)$, SkySolve integrates the exact $\mathrm{SO}(3)$ inter-frame camera rotation $R_k = \prod \exp([\boldsymbol{\omega}_{\text{cam}}\,\Delta t]_\times)$ and warps each frame onto the reference optical plane via projective homography $H_k = K R_k K^{-1}$. Per-pixel temporal outlier clipping rejects fixed-pattern CMOS hot pixels while boosting faint star and sky-dome photon SNR by $\sqrt{N}$, paired with a long-wavelength haze-penetrating luminance channel $L_{\text{haze}} = \max(0, R - \alpha B)$.

### 2. Zero-Trust Lunar UTC & 2-State Kalman `DisciplinedClock` (`src/ephemeris.rs`, `src/sky.rs`, `src/nav.rs`)
Because the Moon advances across the ICRS star background at $\sim 0.55''/\text{s}$ and its topocentric parallax shifts by up to $\sim 1^\circ$ across Earth's radius, simultaneous observation of camera attitude in ICRS (via 4-star geometric hashing over 2,536 HYG v3.8 stars + Wahba SVD + bright planet refinement) and the Moon's geometric center (via outward-normal gradient Hough voting + Huber-reweighted Gauss-Newton circle fitting on the sunlit outer limb) yields **location-free absolute UTC** without knowing the user's latitude, longitude, or calendar clock. Validated independent UTC sights feed a 2-state `[offset_s, drift_ppm]` Kalman `DisciplinedClock` that learns the local quartz oscillator's frequency skew and rejects spoofed or anomalous time jumps beyond $3.2\sigma$.

### 3. Overcast CIE-Perez Sky-Dome & NOAA WMM-2025 Geomagnetism (`src/raw.rs`, `src/geophys.rs`)
Under 100% overcast stratus cloud cover where no solar disk or stars exist, multiple Mie scattering preserves a subtle ($8\text{–}25\%$) circumsolar radiance dipole atop zenith-brightened CIE overcast luminance $\text{CIE}(z) = (1 + b\cos z)/(1 + b)$, invisible in 8-bit clipped sRGB but well-resolved in 14–16 bit linear Bayer data. `SkyDomeNet` masks out horizon obstructions, wet-lens glare, and broken-cloud edge spikes so an analytical weighted least-squares dipole fit on $L(\mathbf{d})/\text{CIE}(z)$ and centered Rayleigh $(B-R)/(B+R)$ chromaticity recovers the true solar vector. Fusing this vector with all 90 official NOAA/BGS **WMM-2025** ($n = 1..12$) spherical harmonic Gauss coefficients and secular rates resolves overcast horizontal position—even cold-start across all seasons via joint geomagnetic $(|\mathbf{B}|, \text{Dip } I)$ disambiguation.

### 4. 15-State Error-State EKF & Monocular Visual-Inertial Odometry (`src/nav.rs`, `src/vision.rs`)
Between sky sights, a 15-state Error-State EKF propagates nominal WGS-84 position, ENU velocity, unit quaternion attitude $q_{\text{body}\to\text{ENU}}$, accelerometer bias, and gyroscope bias at 100 Hz while tracking error covariance $P \in \mathbb{R}^{15\times 15}$ over $\delta\mathbf{x} = [\delta\mathbf{p}, \delta\mathbf{v}, \delta\boldsymbol{\theta}, \delta\mathbf{b}_a, \delta\mathbf{b}_g]^T$. Stationary low-jerk windows tighten gravity alignment below $0.01^\circ$; barometric static pressure stabilizes vertical altitude; `ImuMotionNet` applies ZUPT and pedestrian pseudo-velocity constraints; and gyro-derotated FAST corners + 128-bit learned FERN binary descriptors provide monocular optical-parallax odometry and sub-decimeter relocalization inside surveyed `.atlas` scenes.

---

## Quick Start

### Prerequisites
- **Rust** (`1.80+` with `wasm32-unknown-unknown` target installed)
- **Bun** (`1.1+`) for bundling the single-file offline PWA and running the OIDC/Training server
- **CUDA Toolkit** (`nvcc` + NVIDIA Driver `libcuda.so.1`, optional — only required when running GPU `train_pnt` without `--cpu`)
- **Xcode 15.4+** (`iOS 17.0+`, optional — for building and deploying the native iPhone 15 Pro hardware app)

### Build, Test & Benchmark

```sh
# 1. Compile native release CLI binaries (skysolve_pnt, skybench, train_pnt, atlas)
cargo build --release --locked --bins

# 2. Compile the offline WebAssembly engine & sync bundle to dist/ and ios/SkySolve/Resources/
bun run build

# 3. Run strict TypeScript check, all 21 Rust unit tests, and end-to-end WASM + CLI verification
bun run check

# 4. Run the 6-regime all-weather PNT & A/B ablation benchmark
cargo run --release --locked --bin skybench -- --all-weather --ab-compare

# 5. Run the multi-phase cold-start -> overcast -> indoor EKF + NMEA-0183 self-test
cargo run --release --locked --bin skysolve_pnt -- --self-test --nmea

# 6. Verify SHA-256 integrity across all tracked repository files
sha256sum -c MANIFEST.sha256
```

### Solve Raw `.DNG` Photos or `.skypack` Field Bundles via CLI

```sh
# Replay a multi-frame 14/16-bit Bayer RAW + 100 Hz IMU .skypack capture to NMEA-0183
target/release/skysolve_pnt replay path/to/capture.skypack --nmea

# Solve an uncompressed 12–16 bit DNG/TIFF RAW sky photo directly with gravity & magnetometer vectors
target/release/skysolve_pnt dng sky.dng --up 0.0,0.42,-0.91 --mag 4.2,-21.5,38.0 --nmea
```

### Train or Fine-Tune Perception Micro-Nets on GPU (CUDA PTX)

```sh
# Full radiative-transfer + PSF + 100 Hz IMU simulation, CUDA PTX training & A/B gate from scratch
target/release/train_pnt

# Warm-start GPU fine-tuning ingesting real iPhone 15 Pro .skypack field captures (64x azimuth-augmented)
target/release/train_pnt --ingest var/skysolve/captures
```

---

## Native iOS 17+ Hardware Application (`ios/SkySolve.xcodeproj`)

While the offline WebAssembly PWA (`dist/index.html`) runs in any modern browser, iOS Safari caps WebRTC video streams to 8-bit tone-mapped sRGB. The native Xcode application under [`ios/`](ios/) unlocks the full physical sensor hardware of the **iPhone 15 Pro** (`iOS 17.0+`):

- **True 14-Bit Bayer RAW Burst Capture ([`OpticsCaptureEngine.swift`](ios/SkySolve/Sensors/OpticsCaptureEngine.swift))**: Drives `AVCapturePhotoOutput` (`isBayerRAWPixelFormat`) across the **0.5× Ultra-Wide (13 mm)**, **1× Main (24 mm)**, and **3× Telephoto (77 mm)** lenses, rotating $2\times 2$ Bayer CFA quads $90^\circ$ CW into portrait device alignment and aggregating $k\times k$ same-color super-pixels into 16-bit linear photon counts (`+12 dB` per-site SNR) with exact `AVCameraCalibrationData` intrinsics and optional lossless 12 MP `.DNG` sidecars.
- **100 Hz CoreMotion + Barometer ([`MotionSensorHub.swift`](ios/SkySolve/Sensors/MotionSensorHub.swift))**: Streams 100 Hz zenith-referenced specific force (`accel`), angular velocity (`gyro`), calibrated 3-axis geomagnetic flux density (`mag_ut`), and `CMAltimeter` static pressure (`hPa`).
- **ARKit LiDAR RGB-D Scene Survey**: Streams aligned 640-px luminance + millimeter-quantized `sceneDepth` + 6-DoF ENU poses to construct local 3D `.atlas` maps on-device.
- **Zero-Trust Ground-Truth Isolation ([`TrainingGroundTruth.swift`](ios/SkySolve/Sensors/TrainingGroundTruth.swift))**: `CLLocationManager` is instantiated exclusively inside **Training Studio** to write trailing `EVALTRTH` evaluation footers into uploaded training packs; the live PNT solver and `OpticsWebBridge` have zero reference to CoreLocation.

### Building in Xcode
1. Run `bun run build` on your workstation (or run [`ios/scripts/build_rust_ios.sh`](ios/scripts/build_rust_ios.sh) if linking `libskysolve.a` directly via C FFI [`skysolve.h`](ios/SkySolveCore/skysolve.h)).
2. Open [`ios/SkySolve.xcodeproj`](ios/SkySolve.xcodeproj) in Xcode 15.4+.
3. Optionally set `SkySolveDefaultDomain` in [`ios/SkySolve/Info.plist`](ios/SkySolve/Info.plist) to your production HTTPS domain, select your Apple Developer signing team and connected iPhone, and click **Run**.

---

## Production HTTPS Domain & OIDC / OAuth 2.0 PKCE Service

The offline PNT web application (`/`) requires zero authentication and works permanently offline after first load. All `/api/*` training ingestion, model distribution, and GPU retraining endpoints are protected by **OpenID Connect 1.0 + OAuth 2.0 Authorization Code with PKCE (`S256`)** ([`oidc.ts`](oidc.ts), [`serve.ts`](serve.ts), [`OidcAuthManager.swift`](ios/SkySolve/Bridge/OidcAuthManager.swift)).

```mermaid
sequenceDiagram
    participant App as iOS App (OidcAuthManager + Keychain)
    participant AS as ASWebAuthenticationSession
    participant API as SkySolve Domain (serve.ts / oidc.ts)
    participant GPU as Pre-Compiled Rust + CUDA Binaries

    App->>API: GET https://domain/api/auth/config
    API-->>App: { issuer, discovery_url, client_id, scopes }
    App->>API: GET /.well-known/openid-configuration & jwks_uri
    App->>AS: Launch /oauth/authorize (PKCE S256 + state + nonce)
    AS->>API: Authenticate (Passkey / Password / SSO, __Host- cookie)
    API-->>AS: 303 skysolve://oauth/callback?code=...&state=...&iss=...
    AS-->>App: Callback URL
    App->>API: POST /oauth/token (code + code_verifier)
    API-->>App: { access_token, id_token, refresh_token }
    Note over App: Verify RS256/ES256 JWS via SecKeyVerifySignature + iss, aud, exp, nonce, at_hash -> Keychain
    App->>API: POST /api/training/skypack (Bearer + X-SkySolve-Content-SHA256)
    API->>GPU: skysolve_pnt replay (blind accuracy vs. EVALTRTH)
    GPU-->>API: Blind PNT solution + metric error
    API-->>App: 200 OK { sha256, deduplicated, blind_eval }
    App->>API: POST /api/training/retrain (requires training:retrain scope)
    API->>GPU: train_pnt --ingest var/skysolve/captures (RTX 4090 PTX)
    GPU-->>API: Validated perception-<sha>.bin promoted
```

### Deployment Mode A: Self-Contained Domain OIDC Provider

`serve.ts` includes a complete RFC-compliant OIDC 1.0 provider featuring multi-key `RS256` JWKS rotation, `scrypt` (`N=16384, r=8, p=1`) credential storage, HMAC-bound CSRF tokens, per-request cryptographic nonce CSP, `__Host-` HTTPS session cookies, single-use authorization code replay revocation (RFC 6749 §10.5), and OAuth 2.1 refresh-token family reuse detection.

```sh
# 1. Build release binaries & frontend bundle
cargo build --release --locked --bins
bun run build

# 2. Provision role-scoped OIDC accounts (stored 0600 in var/skysolve/auth/oidc-state.json)
OIDC_USER_PASSWORD='<strong-admin-secret>' bun serve.ts user create admin --role admin
OIDC_USER_PASSWORD='<strong-field-secret>' bun serve.ts user create field01 --role contributor

# Optional zero-downtime RS256 signing key rotation (retains prior public keys in JWKS)
bun serve.ts keys rotate

# 3. Launch behind your TLS reverse proxy (or pass CERT=... KEY=... directly)
PUBLIC_ORIGIN=https://pnt.yourdomain.com \
TRUST_PROXY=true \
HOST=127.0.0.1 PORT=3000 \
bun run start
```

### Deployment Mode B: External OIDC Identity Provider Federation

Point `OIDC_ISSUER_URL` at any external OIDC-compliant domain (Keycloak, Authentik, Okta, Auth0, Zitadel, Pocket ID, etc.). `oidc.ts` discovers `${OIDC_ISSUER_URL}/.well-known/openid-configuration`, caches `jwks_uri` with automatic `kid`-miss rotation refresh, and verifies `RS256`, `RS384`, `RS512`, `ES256` (`P-256`), `ES384`, and `EdDSA` (`Ed25519`) JWT signatures:

```sh
PUBLIC_ORIGIN=https://pnt.yourdomain.com \
OIDC_ISSUER_URL=https://id.yourdomain.com \
OIDC_CLIENT_ID=skysolve-ios \
OIDC_AUDIENCE=https://pnt.yourdomain.com/api \
TRUST_PROXY=true \
HOST=127.0.0.1 PORT=3000 \
bun run start
```

### HTTP Endpoints & Environment Configuration

| Endpoint | Auth / Required Scope | Purpose |
| :--- | :--- | :--- |
| `GET /` · `/sw.js` · `/manifest.webmanifest` | Public (Offline PWA) | Zero-network WebAssembly PNT application |
| `GET /healthz` | Public | Readiness probe (`skysolve_pnt`, `train_pnt`, OIDC state) |
| `GET /api/auth/config` | Public | Domain OIDC discovery bootstrap for native iOS client |
| `GET /.well-known/openid-configuration` | Public (Built-in mode) | OpenID Connect Discovery 1.0 metadata |
| `GET /.well-known/jwks.json` | Public (Built-in mode) | Active + rotated public signing JWK ring |
| `GET\|POST /oauth/authorize` | Interactive + PKCE `S256` | Authorization Code sign-in & consent endpoint |
| `POST /oauth/token` | PKCE / Refresh Rotation | Issues `access_token`, `id_token` (`at_hash`), `refresh_token` |
| `GET\|POST /oauth/userinfo` | Bearer (`openid`) | Standard OIDC UserInfo claims |
| `POST /oauth/revoke` · `GET /oauth/logout` | Public / Session | RFC 7009 revocation & `Clear-Site-Data` logout |
| `GET /api/status` | Bearer (any valid token) | Capture counts, active/latest GPU job telemetry, model hash |
| `GET /api/models/latest` | Bearer (`If-None-Match`) | Versioned `perception.bin` download with `ETag` & SHA-256 |
| `POST /api/training/skypack` | Bearer (`training:write`) | Atomic SHA-256-verified `.skypack` (+ `.dng`) upload & blind eval |
| `POST /api/training/dng` | Bearer (`training:write`) | Atomic SHA-256-verified raw `.DNG` upload |
| `POST /api/training/retrain` | Bearer (`training:retrain`) | Launches asynchronous `train_pnt --ingest` GPU fine-tuning job |
| `GET /api/training/jobs/:id` | Bearer (any valid token) | Durable job status, exit code, promoted model SHA-256 & logs |

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `PUBLIC_ORIGIN` | Request host | Canonical HTTPS origin (`https://pnt.yourdomain.com`); prevents Host-header poisoning |
| `TRUST_PROXY` | `false` | Trust `X-Forwarded-Proto` / `X-Forwarded-Host` from upstream reverse proxy |
| `SKYSOLVE_DATA_DIR` | `var/skysolve` | Durable runtime storage (`auth/`, `captures/`, `models/`, `jobs/`) |
| `OIDC_ISSUER_URL` | *(Built-in)* | External OIDC issuer domain URL for federated resource-server mode |
| `OIDC_CLIENT_ID` | `skysolve-ios` | Default OAuth 2.0 public PKCE client identifier |
| `OIDC_AUDIENCE` | `${PUBLIC_ORIGIN}/api` | Expected `aud` claim on incoming Bearer JWTs |
| `OIDC_BOOTSTRAP_USER` / `OIDC_BOOTSTRAP_PASSWORD` | *(Unset)* | Optional declarative bootstrap of initial `admin` operator on container startup |
| `CORS_ALLOWED_ORIGINS` | `${PUBLIC_ORIGIN}` | Comma-separated cross-origin web origins permitted via CORS |
| `CERT` / `KEY` | *(Unset)* | Direct TLS certificate and private key paths when not behind a reverse proxy |

---

## Wire Formats & Repository Layout

### `SKYPACK1` Field Capture Container (`src/pack.rs`, `SkyPackEncoder.swift`)
```text
+------------------+-------------------+----------------------+-------------------+-----------------------+
| "SKYPACK1" (8 B) | hdr_len (u32 LE)  | UTF-8 JSON Header    | pay_len (u32 LE)  | Raw Linear Pixel Data |
+------------------+-------------------+----------------------+-------------------+-----------------------+
| Optional isolated footer (unread by live PNT solver): "EVALTRTH" (8 B) | eval_len (u32 LE) | JSON Truth |
+---------------------------------------------------------------------------------------------------------+
```

### Repository Structure
```text
SkySolve/
├── Cargo.toml / Cargo.lock      # Locked Rust crate graph (serde, serde_json, nalgebra 0.33 only)
├── cuda/
│   └── pnt_kernels.cu           # CUDA C++ forward/backward + AdamW kernels (StarPatchNet, ImuMotionNet, SkyDomeNet)
├── data/
│   ├── stars.bin                # 2,536 HYG v3.8 unit vectors (mag <= 5.4)
│   ├── lunar.bin                # 2-hour NASA/JPL DE421 Moon & Earth rotation table (2024–2033)
│   ├── perception.bin           # Quantized i16 physics-gated micro-net weights (20,528 bytes)
│   ├── fern.bin / control.bin   # Learned 128-bit binary visual descriptor & control tables
│   └── land.json                # 1:110m Natural Earth vector coastline map for offline display
├── src/
│   ├── ephemeris.rs             # Quintic Lagrange DE421 Moon, VSOP87 Sun, Standish J2000 planets
│   ├── geophys.rs               # 90-term NOAA WMM-2025 spherical harmonics, baro altitude, Saemundsson refraction
│   ├── perception.rs            # Pure-Rust zero-dependency quantized i16 inference & static fallbacks
│   ├── raw.rs                   # 10–16b Bayer/DNG decoder, SO(3) gyro burst stacker, PSF, lunar limb, sky-dome
│   ├── sky.rs                   # 4-star geometric hashing, Wahba SVD, all-weather celestial/geomagnetic PNT solver
│   ├── nav.rs                   # 2-state Kalman DisciplinedClock, 15-state ES-EKF, FAST+FERN monocular VIO
│   ├── vision.rs                # 3D LiDAR/RGB-D scene atlas builder & P3P RANSAC sub-decimeter relocalizer
│   ├── nmea.rs                  # Checksummed NMEA-0183 ($GPGGA, $GPRMC, $GPZDA, $GPGST)
│   ├── pack.rs                  # SKYPACK1 encoder/decoder & strict EVALTRTH solver isolation
│   ├── bridge.rs                # WebAssembly JSON/binary ABI
│   └── bin/
│       ├── skysolve_pnt.rs      # Standalone CLI PNT daemon, .skypack replay & 12–16b .DNG solver
│       ├── skybench.rs          # 6-regime all-weather & A/B ablation benchmark suite
│       ├── train_pnt.rs         # Multi-threaded radiative simulator + CUDA Driver API PTX trainer & .skypack ingester
│       └── atlas.rs             # Offline RGB-D scene atlas compiler
├── ios/
│   ├── SkySolve.xcodeproj       # Native iOS 17+ Xcode project (SwiftUI + AVFoundation RAW + CoreMotion + ARKit)
│   ├── SkySolve/Sensors/        # 14-bit Bayer RAW super-pixel engine, 100 Hz CoreMotion hub, isolated Eval GPS
│   ├── SkySolve/Bridge/         # OidcAuthManager (PKCE + SecKey RS256/ES256 + Keychain), TrainingApiClient, WebBridge
│   └── SkySolve/UI/             # Full-bleed offline PNT WebContainer & native OIDC Training Studio
├── web/                         # TypeScript offline PWA frontend, interactive globe/metric map & burst capture UI
├── oidc.ts                      # Production OpenID Connect 1.0 + OAuth 2.0 PKCE provider & external JWKS verifier
├── serve.ts                     # HTTPS domain server, operator CLI, SHA-256 capture ingestion & GPU job orchestrator
├── bundle.ts                    # Inline single-file WASM/HTML compiler & iOS resource synchronizer
└── scripts/verify.ts            # Automated zero-trust WASM isolation, 16-bit RAW burst & CLI replay test suite
```

---

## Zero-Trust Security Invariants

1. **Zero Geolocation / Clock Leakage into Live PNT**: The web container enforces `Permissions-Policy: geolocation=()`, the WASM module imports zero host clock or network syscalls, and `pack::decode_live` strips any trailing `EVALTRTH` bytes before passing `.skypack` payloads to the solver (enforced continuously by [`scripts/verify.ts`](scripts/verify.ts) and unit tests).
2. **Minimal Auditable Supply Chain**: The Rust engine compiles `--locked` with only three foundational crates (`serde`, `serde_json`, `nalgebra`), and the OIDC/OAuth 2.0 server uses Node/Bun's built-in `node:crypto` with zero third-party authentication packages.

---

## Data Provenance & Attribution

Astronomical catalogues, planetary ephemerides, geomagnetic coefficients, coastline vectors, and third-party crate licenses are documented in [SOURCES.md](SOURCES.md) and [`notices/`](notices/).
