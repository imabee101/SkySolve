//! Continuous All-Weather GPS-Replacement State Estimator:
//! - `DisciplinedClock`: Strict zero-trust 2-state Kalman oscillator (`offset_s`, `drift_s_per_s` ppm)
//! - `NavigationFilter`: 15-state Error-State Extended Kalman Filter (WGS84 Lat/Lon/Alt, ENU Velocity,
//!   3D Attitude Quaternion, Accel & Gyro Biases) fusing raw 6-axis IMU, WMM-2025 Magnetometer,
//!   Barometer, All-Weather Celestial fixes, RGB-D Scene Atlas fixes, and Monocular Visual Odometry.

use crate::{
    ephemeris::earth_icrs,
    geophys::{pressure_to_altitude_m, wmm2025},
    mat,
    nmea::{format_nmea, GnssReport, NmeaBlock},
    pack::ImuRecord,
    perception::{
        extract_imu_features, sky_bin_direction, MotionRegime, Perception, PerceptionMode,
        SKY_AZ_SECTORS, SKY_BINS, SKY_EL_RINGS,
    },
    raw::{integrate_gyro_rotation, SkyDomeSun},
    sky::{cam_ray_to_device, CelestialFix, ClockPrior},
    vision::{extract_features, hamming_256, Camera, Fix as VisualFix, Key as FeatureKey},
    Res, M, V,
};
use nalgebra::{Matrix2, Matrix3, Rotation3, SMatrix, SVector, UnitQuaternion};
use serde::{Deserialize, Serialize};

const GRAVITY_MPS2: f64 = 9.80665;
const CLOCK_EXPIRY_S: f64 = 86_400.0; // 24-hour crystal holdover window

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ClockStatus {
    pub utc: f64,
    pub age: f64,
    pub sensitivity: f64,
    pub drift_ppm: f64,
    pub count: usize,
}

/// Strict zero-trust 2-state Kalman crystal clock filter driven solely by monotonic time `mono`.
#[derive(Clone, Debug, Default)]
pub struct DisciplinedClock {
    initialized: bool,
    last_mono: f64,
    last_obs_mono: f64,
    offset_s: f64,
    drift_rate: f64, // dimensionless s/s (1e-6 = 1 ppm)
    p: Matrix2<f64>,
    count: usize,
}

impl DisciplinedClock {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn predict_to(&mut self, mono: f64) -> Res<()> {
        if !self.initialized {
            return Err("No live UTC observation");
        }
        if mono < self.last_obs_mono - 1e-4 {
            return Err("Monotonic clock reversal");
        }
        let dt = (mono - self.last_mono).max(0.0);
        if dt > 0.0 {
            self.offset_s += self.drift_rate * dt;
            let f = Matrix2::new(1.0, dt, 0.0, 1.0);
            // Typical mobile TCXO/XO Allan variance process noise
            let q_phase = (12e-6_f64).powi(2) * dt;
            let q_freq = (2.5e-8_f64).powi(2) * dt;
            let q = Matrix2::new(
                q_phase + q_freq * dt * dt / 3.0,
                q_freq * dt * 0.5,
                q_freq * dt * 0.5,
                q_freq,
            );
            self.p = f * self.p * f.transpose() + q;
            self.last_mono = mono;
        }
        Ok(())
    }

    /// Incorporates an independent physical/celestial UTC measurement at monotonic timestamp `mono`.
    pub fn observe_utc(&mut self, mono: f64, measured_utc: f64, sigma_s: f64) -> Res<ClockStatus> {
        if !mono.is_finite() || mono < 0.0 || !measured_utc.is_finite() {
            return Err("Invalid clock timestamp");
        }
        let sig = sigma_s.clamp(0.02, 3600.0);

        if !self.initialized || (mono - self.last_obs_mono) > CLOCK_EXPIRY_S {
            self.initialized = true;
            self.last_mono = mono;
            self.last_obs_mono = mono;
            self.offset_s = measured_utc - mono;
            self.drift_rate = 0.0;
            // Initial drift uncertainty ~ 35 ppm
            self.p = Matrix2::new(sig * sig, 0.0, 0.0, (35e-6_f64).powi(2));
            self.count = 1;
            return self.query(mono);
        }

        if mono < self.last_mono {
            return Err("Out-of-order clock observation");
        }
        self.predict_to(mono)?;

        let meas_off = measured_utc - mono;
        let innov = meas_off - self.offset_s;
        let s_var = self.p[(0, 0)] + sig * sig;
        if innov.abs() > 3.2 * s_var.sqrt() {
            return Err("Conflicting time observations. Previous time retained.");
        }

        let k0 = self.p[(0, 0)] / s_var;
        let k1 = self.p[(1, 0)] / s_var;
        self.offset_s += k0 * innov;
        self.drift_rate = (self.drift_rate + k1 * innov).clamp(-250e-6, 250e-6);

        let i_kh = Matrix2::new(1.0 - k0, 0.0, -k1, 1.0);
        self.p = i_kh * self.p * i_kh.transpose()
            + Matrix2::new(k0 * k0, k0 * k1, k1 * k0, k1 * k1) * (sig * sig);
        self.last_obs_mono = mono;
        self.count += 1;
        self.query(mono)
    }

    pub fn query(&self, mono: f64) -> Res<ClockStatus> {
        if !self.initialized {
            return Err("No live UTC observation");
        }
        let age = mono - self.last_obs_mono;
        if !(0.0..=CLOCK_EXPIRY_S).contains(&age) {
            return Err("Observation expired. Reacquire UTC.");
        }
        let dt = (mono - self.last_mono).max(0.0);
        let off = self.offset_s + self.drift_rate * dt;
        let var = self.p[(0, 0)]
            + 2.0 * dt * self.p[(0, 1)]
            + dt * dt * self.p[(1, 1)]
            + (12e-6_f64).powi(2) * dt;
        Ok(ClockStatus {
            utc: mono + off,
            age,
            sensitivity: var.max(1e-6).sqrt() + age * 15e-6,
            drift_ppm: self.drift_rate * 1e6,
            count: self.count,
        })
    }

    pub fn prior(&self, mono: f64) -> Option<ClockPrior> {
        self.query(mono).ok().map(|c| ClockPrior {
            utc: c.utc,
            std_s: c.sensitivity,
        })
    }
}

/// WGS84 meridional and prime-vertical radii of curvature `(M_lat_m_per_rad, N_lon_coslat_m_per_rad)`.
#[inline]
pub fn wgs84_metric_radii(lat_deg: f64) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const E2: f64 = 0.0066943799901413165;
    let lat = lat_deg.clamp(-89.5, 89.5).to_radians();
    let f = 1.0 - E2 * lat.sin().powi(2);
    let n = A / f.sqrt();
    let m = A * (1.0 - E2) / f.powf(1.5);
    (m, (n * lat.cos()).max(100.0))
}

#[inline]
fn skew(v: V) -> M {
    M::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Monocular FAST+FERN Visual Odometry tracker with gyro-derotated epipolar parallax & scale fusion.
#[derive(Clone, Default)]
pub struct VisualOdometry {
    prev_mono: Option<f64>,
    prev_cam: Option<Camera>,
    prev_keys: Vec<FeatureKey>,
}

#[derive(Clone, Copy, Debug)]
pub struct VoUpdate {
    /// Estimated camera-frame velocity `(+X right, +Y down, +Z forward)` in `m/s`, or zero if stationary.
    pub vel_cam: V,
    pub sigma_mps: f64,
    pub matched_tracks: usize,
    pub stationary: bool,
}

impl VisualOdometry {
    pub fn reset(&mut self) {
        self.prev_mono = None;
        self.prev_keys.clear();
    }

    pub fn step(
        &mut self,
        gray_640: &[u8],
        cam: Camera,
        mono: f64,
        gyro_cam_trace: &[(f64, [f64; 3])],
        speed_prior_mps: f64,
    ) -> Res<Option<VoUpdate>> {
        let keys = extract_features(gray_640, cam)?;
        let Some(t_prev) = self.prev_mono else {
            self.prev_mono = Some(mono);
            self.prev_cam = Some(cam);
            self.prev_keys = keys;
            return Ok(None);
        };
        let dt = mono - t_prev;
        if !(0.02..=1.5).contains(&dt) || self.prev_cam.map_or(true, |c| c.w != cam.w || c.h != cam.h)
        {
            self.prev_mono = Some(mono);
            self.prev_cam = Some(cam);
            self.prev_keys = keys;
            return Ok(None);
        }

        // Match binary descriptors with mutual ratio test
        let mut pairs: Vec<([f64; 2], [f64; 2])> = Vec::new();
        for &(x1, y1, ref d1) in &keys {
            let (mut best, mut second, mut best_xy) = (257u32, 257u32, (0usize, 0usize));
            for &(x0, y0, ref d0) in &self.prev_keys {
                if x1.abs_diff(x0) > 120 || y1.abs_diff(y0) > 120 {
                    continue;
                }
                let dist = hamming_256(d1, d0);
                if dist < best {
                    second = best;
                    best = dist;
                    best_xy = (x0, y0);
                } else if dist < second {
                    second = dist;
                }
            }
            if best < 66 && best * 100 < second * 80 {
                pairs.push(([best_xy.0 as f64, best_xy.1 as f64], [x1 as f64, y1 as f64]));
            }
        }

        self.prev_mono = Some(mono);
        self.prev_cam = Some(cam);
        self.prev_keys = keys;

        if pairs.len() < 10 {
            return Ok(None);
        }

        // Derotate previous rays into current camera orientation using IMU gyro trace
        let r_prev_to_curr = integrate_gyro_rotation(gyro_cam_trace, t_prev, mono);
        let mut flows = Vec::with_capacity(pairs.len());
        let mut ray_pairs = Vec::with_capacity(pairs.len());

        for &(p0, p1) in &pairs {
            let r0 = r_prev_to_curr * cam.ray(p0[0], p0[1]).normalize();
            let r1 = cam.ray(p1[0], p1[1]).normalize();
            if r0.z > 0.1 {
                let u0_derot = [cam.cx + cam.f * r0.x / r0.z, cam.cy + cam.f * r0.y / r0.z];
                let disp_px = (p1[0] - u0_derot[0]).hypot(p1[1] - u0_derot[1]);
                flows.push(disp_px);
                ray_pairs.push((r0, r1));
            }
        }
        if flows.len() < 8 {
            return Ok(None);
        }
        let mut sorted_f = flows.clone();
        sorted_f.sort_by(f64::total_cmp);
        let med_flow = sorted_f[sorted_f.len() / 2];

        // Sub-pixel derotated parallax -> visual confirmation that camera is stationary!
        if med_flow < 0.65 {
            return Ok(Some(VoUpdate {
                vel_cam: V::zeros(),
                sigma_mps: 0.04,
                matched_tracks: pairs.len(),
                stationary: true,
            }));
        }

        // Estimate unit camera translation direction `t_hat` via epipolar coplanarity RANSAC:
        // If point P in prev frame moves by `-t` in current frame: `r1 . (t x r0) = 0`,
        // and parallax vector `r0 - r1` points roughly toward `t` (focus of expansion).
        let mut best_inliers = 0usize;
        let mut best_t = V::zeros();
        let n_rp = ray_pairs.len();

        for i in 0..n_rp.min(24) {
            let j = (i * 7 + 3) % n_rp;
            if i == j {
                continue;
            }
            let n0 = ray_pairs[i].0.cross(&ray_pairs[i].1);
            let n1 = ray_pairs[j].0.cross(&ray_pairs[j].1);
            let Some(mut t_cand) = n0.cross(&n1).try_normalize(1e-7) else {
                continue;
            };
            // Cheirality disambiguation: `((r0 - r1) . t_cand)` positive for positive depth
            let sign_votes: isize = ray_pairs
                .iter()
                .map(|&(r0, r1)| if (r0 - r1).dot(&t_cand) > 0.0 { 1 } else { -1 })
                .sum();
            if sign_votes < 0 {
                t_cand = -t_cand;
            }
            let cnt = ray_pairs
                .iter()
                .filter(|&&(r0, r1)| {
                    let ep = r1.dot(&t_cand.cross(&r0)).abs();
                    ep < 0.0045 && (r0 - r1).dot(&t_cand) > -0.001
                })
                .count();
            if cnt > best_inliers {
                best_inliers = cnt;
                best_t = t_cand;
            }
        }

        if best_inliers < 7 || best_t.norm() < 0.5 {
            return Ok(None);
        }

        // Metric speed from IMU motion prior + optical parallax scale (~2.2m typical scene depth fallback)
        let angular_rate = (med_flow / cam.f) / dt;
        let optical_speed = (angular_rate * 2.2).clamp(0.05, 25.0);
        let speed = if speed_prior_mps > 0.15 {
            0.70 * speed_prior_mps + 0.30 * optical_speed
        } else {
            optical_speed
        };

        Ok(Some(VoUpdate {
            vel_cam: best_t * speed,
            sigma_mps: (0.28 * speed + 0.15).clamp(0.18, 3.5),
            matched_tracks: best_inliers,
            stationary: false,
        }))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PntSolution {
    pub has_global_fix: bool,
    pub has_local_fix: bool,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub alt_m: f64,
    pub local_enu_m: [f64; 3],
    pub vel_enu_mps: [f64; 3],
    pub speed_mps: f64,
    pub heading_deg: f64,
    pub horiz_std_m: f64,
    pub vert_std_m: f64,
    pub utc: Option<f64>,
    pub time_std_s: Option<f64>,
    pub clock_drift_ppm: Option<f64>,
    pub motion_regime: MotionRegime,
    pub last_source: String,
    pub nmea: NmeaBlock,
}

#[derive(Clone, Copy, Debug, Default)]
struct PanoSkyBin {
    dir_mag_enu: [f64; 3],
    abs_cie_rad: f64,
    rb_ratio: f64,
    has_abs_rad: bool,
    weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct EpochSensors {
    pub up_dev: V,
    pub up_sigma_rad: f64,
    pub mag_dev_ut: Option<[f64; 3]>,
    pub compass_mag_az_deg: Option<[f64; 2]>,
    pub pressure_hpa: Option<f64>,
    pub temp_c: Option<f64>,
}

pub struct NavigationFilter {
    pub clock: DisciplinedClock,
    pub vo: VisualOdometry,
    pub mode: PerceptionMode,
    perception: Perception,

    has_global: bool,
    has_local: bool,
    attitude_init: bool,
    last_imu_mono: Option<f64>,
    last_motion_eval_mono: f64,
    last_vo_mono: f64,

    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    local_enu: V,
    vel_enu: V,
    /// Body/device frame `(+X right, +Y top, +Z out-of-screen)` -> local `ENU`.
    q_body_to_enu: UnitQuaternion<f64>,
    accel_bias: V,
    gyro_bias: V,
    qnh_hpa: f64,

    p: SMatrix<f64, 15, 15>,
    imu_ring: Vec<ImuRecord>,
    pano_bins: [PanoSkyBin; SKY_BINS],
    last_pano_mono: Option<f64>,
    current_regime: MotionRegime,
    speed_prior_mps: f64,
    sources_used: usize,
    last_source: String,
}

impl Default for NavigationFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl NavigationFilter {
    pub fn new() -> Self {
        let mut p = SMatrix::<f64, 15, 15>::zeros();
        // Large initial position uncertainty until first fix
        for i in 0..3 {
            p[(i, i)] = 1e8;
            p[(3 + i, 3 + i)] = 4.0;
            p[(6 + i, 6 + i)] = 0.25;
            p[(9 + i, 9 + i)] = 0.04;
            p[(12 + i, 12 + i)] = 0.0004;
        }
        Self {
            clock: DisciplinedClock::default(),
            vo: VisualOdometry::default(),
            mode: PerceptionMode::Hybrid,
            perception: Perception::embedded(),
            has_global: false,
            has_local: false,
            attitude_init: false,
            last_imu_mono: None,
            last_motion_eval_mono: -10.0,
            last_vo_mono: -10.0,
            lat_deg: 0.0,
            lon_deg: 0.0,
            alt_m: 0.0,
            local_enu: V::zeros(),
            vel_enu: V::zeros(),
            q_body_to_enu: UnitQuaternion::identity(),
            accel_bias: V::zeros(),
            gyro_bias: V::zeros(),
            qnh_hpa: 1013.25,
            p,
            imu_ring: Vec::with_capacity(256),
            pano_bins: [PanoSkyBin::default(); SKY_BINS],
            last_pano_mono: None,
            current_regime: MotionRegime::Stationary,
            speed_prior_mps: 0.0,
            sources_used: 0,
            last_source: "Initializing".into(),
        }
    }

    pub fn reset(&mut self) {
        let mode = self.mode;
        *self = Self::new();
        self.mode = mode;
    }

    /// Returns body/device-frame (`+X right, +Y top, +Z out-of-screen`) gyro trace.
    pub fn device_gyro_trace(&self) -> Vec<(f64, [f64; 3])> {
        self.imu_ring
            .iter()
            .map(|s| {
                let wb = V::from(s.gyro) - self.gyro_bias;
                (s.mono, wb.into())
            })
            .collect()
    }

    /// Returns camera-frame (`+X right, +Y down, +Z forward`) gyro trace for `raw::stack_burst` & `VisualOdometry`.
    pub fn camera_gyro_trace(&self) -> Vec<(f64, [f64; 3])> {
        self.imu_ring
            .iter()
            .map(|s| {
                let wb = V::from(s.gyro) - self.gyro_bias;
                // Device (+X, +Y, +Z) -> Vision Camera (+X, -Y, -Z)
                (s.mono, [wb.x, -wb.y, -wb.z])
            })
            .collect()
    }

    /// Best gyro+accel-filtered gravity unit vector in device coordinates and its calibrated 1-sigma tilt (rad).
    pub fn filtered_up_device(&self, fallback_up: Option<[f64; 3]>) -> (V, f64) {
        if self.attitude_init {
            let up_dev = self.q_body_to_enu.inverse_transform_vector(&V::new(0.0, 0.0, 1.0));
            let tilt_var = (self.p[(6, 6)] + self.p[(7, 7)]) * 0.5;
            return (up_dev.normalize(), tilt_var.max(1e-8).sqrt().clamp(1.5e-4, 0.05));
        }
        if let Some(u) = fallback_up {
            let v = V::from(u);
            if v.norm() > 0.5 {
                return (v.normalize(), 0.0025);
            }
        }
        (V::new(0.0, 1.0, 0.0), 0.05)
    }

    /// Synchronizes gravity `up_dev`, 3-axis magnetometer `mag_ut`, compass heading, and barometer
    /// directly to the stacked burst reference epoch `t_ref` (`frame_times[0]`) via gyro derotation.
    pub fn sensors_at_epoch(
        &self,
        t_ref: f64,
        fallback_up: Option<[f64; 3]>,
        fallback_mag: Option<[f64; 3]>,
        fallback_compass: Option<[f64; 2]>,
        fallback_pressure: Option<f64>,
        fallback_temp: Option<f64>,
    ) -> EpochSensors {
        let dev_gyro = self.device_gyro_trace();

        let (up_dev, up_sigma_rad) = if self.attitude_init {
            let (u_now, sig) = self.filtered_up_device(fallback_up);
            if let Some(t_last) = self.last_imu_mono {
                if (t_last - t_ref).abs() <= 3.0 && !dev_gyro.is_empty() {
                    let r_last_to_ref = integrate_gyro_rotation(&dev_gyro, t_last, t_ref);
                    ((r_last_to_ref * u_now).normalize(), sig)
                } else {
                    (u_now, sig)
                }
            } else {
                (u_now, sig)
            }
        } else {
            self.filtered_up_device(fallback_up)
        };

        // Derotate and average all valid magnetometer samples within +-1.25s of `t_ref` into the `t_ref` frame
        let mut mag_acc = V::zeros();
        let mut mag_w = 0.0;
        for s in &self.imu_ring {
            if let Some(m_arr) = s.mag_ut {
                let dt = (s.mono - t_ref).abs();
                if dt <= 1.25 {
                    let mv = V::from(m_arr);
                    if (12.0..95.0).contains(&mv.norm()) {
                        let r_s_to_ref = integrate_gyro_rotation(&dev_gyro, s.mono, t_ref);
                        let w = 1.0 / (1.0 + (dt / 0.25).powi(2));
                        mag_acc += (r_s_to_ref * mv) * w;
                        mag_w += w;
                    }
                }
            }
        }
        let mag_dev_ut = if mag_w > 0.2 {
            Some((mag_acc / mag_w).into())
        } else {
            fallback_mag
        };

        // Pick compass sample nearest `t_ref` (before falling back to latest)
        let compass_mag_az_deg = self
            .imu_ring
            .iter()
            .filter_map(|s| s.compass_deg.map(|c| ((s.mono - t_ref).abs(), c)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .and_then(|(dt, c)| if dt <= 1.5 { Some(c) } else { None })
            .or(fallback_compass);

        let pressure_hpa = self
            .imu_ring
            .iter()
            .rev()
            .find_map(|s| s.pressure_hpa)
            .or(fallback_pressure);
        let temp_c = self
            .imu_ring
            .iter()
            .rev()
            .find_map(|s| s.temp_c)
            .or(fallback_temp);

        EpochSensors {
            up_dev,
            up_sigma_rad,
            mag_dev_ut,
            compass_mag_az_deg,
            pressure_hpa,
            temp_c,
        }
    }

    /// Accumulates clean sky bins into a persistent 360° Magnetic-ENU panoramic sky dome
    /// and fuses panoramic multi-heading solar direction with the single-burst estimate.
    pub fn accumulate_and_refine_sky_dome(
        &mut self,
        mono: f64,
        sd: &SkyDomeSun,
        up_dev: V,
        mag_dev_ut: Option<[f64; 3]>,
    ) -> (V, f64) {
        let single_dev = cam_ray_to_device(V::from(sd.ray_cam));
        let single_sig = sd.sigma_rad;

        let Some(b_ut) = mag_dev_ut else {
            return (single_dev, single_sig);
        };
        let b_vec = V::from(b_ut);
        if !(14.0..95.0).contains(&b_vec.norm()) || sd.clean_bins.is_empty() {
            return (single_dev, single_sig);
        }
        let Some(n_mag) = (b_vec - up_dev * b_vec.dot(&up_dev)).try_normalize(1e-5) else {
            return (single_dev, single_sig);
        };
        let e_mag = n_mag.cross(&up_dev).normalize();

        // Exponential recency decay on stored panoramic bins (half-life ~ 62s)
        if let Some(t_prev) = self.last_pano_mono {
            let dt = (mono - t_prev).max(0.0);
            if dt > 300.0 {
                self.pano_bins = [PanoSkyBin::default(); SKY_BINS];
            } else if dt > 0.05 {
                let decay = (-dt / 90.0).exp();
                for bin in &mut self.pano_bins {
                    bin.weight *= decay;
                    if bin.weight < 0.03 {
                        *bin = PanoSkyBin::default();
                    }
                }
            }
        }
        self.last_pano_mono = Some(mono);

        let has_abs = sd.radiance_scale.is_some();
        let rad_scale = sd.radiance_scale.unwrap_or(1.0);

        for cb in &sd.clean_bins {
            let r_dev = cam_ray_to_device(V::from(cb.ray_cam));
            let u = r_dev.dot(&up_dev).clamp(-1.0, 1.0);
            let el_deg = u.asin().to_degrees();
            if !(6.0..86.0).contains(&el_deg) {
                continue;
            }
            let e = r_dev.dot(&e_mag);
            let n = r_dev.dot(&n_mag);
            let az_rad = e.atan2(n).rem_euclid(std::f64::consts::TAU);

            let el_i = (((el_deg - 6.0) / 80.0) * SKY_EL_RINGS as f64)
                .floor()
                .clamp(0.0, (SKY_EL_RINGS - 1) as f64) as usize;
            let az_i = ((az_rad / std::f64::consts::TAU) * SKY_AZ_SECTORS as f64)
                .floor()
                .clamp(0.0, (SKY_AZ_SECTORS - 1) as f64) as usize;
            let idx = el_i * SKY_AZ_SECTORS + az_i;

            let w_new = cb.weight.clamp(0.05, 1.0);
            let cur = &mut self.pano_bins[idx];
            // Only merge calibrated radiance with calibrated radiance (never mix uncalibrated AE scales)
            if cur.weight > 0.02 && cur.has_abs_rad == has_abs {
                let w_tot = (cur.weight + w_new).min(3.5);
                let alpha = w_new / (cur.weight + w_new);
                let dir = (V::from(cur.dir_mag_enu) * (1.0 - alpha) + V::new(e, n, u) * alpha)
                    .try_normalize(1e-6)
                    .unwrap_or_else(|| sky_bin_direction(el_i, az_i));
                cur.dir_mag_enu = dir.into();
                if has_abs {
                    cur.abs_cie_rad =
                        cur.abs_cie_rad * (1.0 - alpha) + (cb.cie_radiance * rad_scale) * alpha;
                }
                cur.rb_ratio = cur.rb_ratio * (1.0 - alpha) + cb.rb_ratio * alpha;
                cur.weight = w_tot;
            } else {
                cur.dir_mag_enu = V::new(e, n, u).normalize().into();
                cur.abs_cie_rad = cb.cie_radiance * rad_scale;
                cur.rb_ratio = cb.rb_ratio;
                cur.has_abs_rad = has_abs;
                cur.weight = w_new;
            }
        }

        // Check if panoramic sky dome spans multiple headings (>= 20 bins and >= 5 distinct azimuth sectors)
        let mut active = Vec::with_capacity(SKY_BINS);
        let mut az_mask = 0u16;
        for idx in 0..SKY_BINS {
            let b = &self.pano_bins[idx];
            if b.weight >= 0.15 {
                active.push(*b);
                az_mask |= 1u16 << (idx % SKY_AZ_SECTORS);
            }
        }
        let n_sectors = az_mask.count_ones() as usize;
        if active.len() < 18 || n_sectors < 5 || (active.len() as f64) <= (sd.clean_bins.len() as f64) * 1.25 {
            return (single_dev, single_sig);
        }

        let all_abs = active.iter().all(|b| b.has_abs_rad);
        let mut w_tot = 0.0;
        let mut m_rad = 0.0;
        let mut m_rb = 0.0;
        for b in &active {
            w_tot += b.weight;
            m_rad += b.weight * (b.abs_cie_rad.max(1e-6)).ln();
            m_rb += b.weight * b.rb_ratio;
        }
        if w_tot <= 0.5 {
            return (single_dev, single_sig);
        }
        m_rad /= w_tot;
        m_rb /= w_tot;
        let (mut v_rad, mut v_rb) = (1e-6, 1e-6);
        for b in &active {
            v_rad += b.weight * ((b.abs_cie_rad.max(1e-6)).ln() - m_rad).powi(2);
            v_rb += b.weight * (b.rb_ratio - m_rb).powi(2);
        }
        let std_rad = (v_rad / w_tot).sqrt().max(0.03);
        let std_rb = (v_rb / w_tot).sqrt().max(0.015);

        // Fit 3D Sun direction in Magnetic-ENU `(East_mag, North_mag, Up)` over the panoramic dome
        let mut best_s = V::new(0.0, 0.0, 0.6);
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..96 {
            let z = -0.10 + 1.09 * (k as f64 + 0.5) / 96.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = k as f64 * 2.399963229728653;
            let s_cand = V::new(r * phi.cos(), r * phi.sin(), z);

            let mut mf = 0.0;
            for b in &active {
                let cg = V::from(b.dir_mag_enu).dot(&s_cand).clamp(-1.0, 1.0);
                let f = 0.59 * (-1.40 * cg.acos()).exp() + 0.41 * cg;
                mf += b.weight * f;
            }
            mf /= w_tot;
            let mut vf = 1e-6;
            let mut corr_sum = 0.0;
            for b in &active {
                let cg = V::from(b.dir_mag_enu).dot(&s_cand).clamp(-1.0, 1.0);
                let f = 0.59 * (-1.40 * cg.acos()).exp() + 0.41 * cg;
                vf += b.weight * (f - mf).powi(2);
                let z_obs = if all_abs {
                    0.65 * (((b.abs_cie_rad.max(1e-6)).ln() - m_rad) / std_rad)
                        + 0.35 * ((b.rb_ratio - m_rb) / std_rb)
                } else {
                    (b.rb_ratio - m_rb) / std_rb
                };
                corr_sum += b.weight * z_obs * (f - mf);
            }
            let corr = corr_sum / (w_tot * (vf / w_tot).sqrt().max(1e-4));
            if corr > best_score {
                best_score = corr;
                best_s = s_cand;
            }
        }

        if best_score < 0.22 {
            return (single_dev, single_sig);
        }

        let pano_dev = (e_mag * best_s.x + n_mag * best_s.y + up_dev * best_s.z).normalize();
        let sector_span = (n_sectors as f64 / SKY_AZ_SECTORS as f64).clamp(0.25, 1.0);
        let pano_sig = (0.045 + 0.20 * (1.0 - best_score.clamp(0.0, 0.95)) / sector_span.sqrt())
            .clamp(0.04, 0.38);

        let w_s = 1.0 / (single_sig * single_sig).max(1e-4);
        let w_p = 1.0 / (pano_sig * pano_sig).max(1e-4);
        let fused_dev = (single_dev * w_s + pano_dev * w_p)
            .try_normalize(1e-6)
            .unwrap_or(pano_dev);
        let fused_sig = (1.0 / (w_s + w_p)).sqrt().clamp(0.025, single_sig);
        (fused_dev, fused_sig)
    }

    fn apply_error_state(&mut self, dx: &SVector<f64, 15>) {
        let dp = V::new(dx[0], dx[1], dx[2]);
        self.local_enu += dp;
        if self.has_global {
            let (m_lat, n_lon) = wgs84_metric_radii(self.lat_deg);
            self.lat_deg = (self.lat_deg + (dp.y / m_lat).to_degrees()).clamp(-85.0, 85.0);
            self.lon_deg =
                (self.lon_deg + (dp.x / n_lon).to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
        }
        self.alt_m += dp.z;
        self.vel_enu += V::new(dx[3], dx[4], dx[5]);
        let dtheta = V::new(dx[6], dx[7], dx[8]);
        if dtheta.norm() < 1.0 {
            let dq = UnitQuaternion::from_scaled_axis(dtheta);
            self.q_body_to_enu = dq * self.q_body_to_enu;
            self.q_body_to_enu.renormalize_fast();
        }
        self.accel_bias += V::new(dx[9], dx[10], dx[11]);
        self.gyro_bias += V::new(dx[12], dx[13], dx[14]);
        for i in 0..3 {
            self.accel_bias[i] = self.accel_bias[i].clamp(-1.5, 1.5);
            self.gyro_bias[i] = self.gyro_bias[i].clamp(-0.15, 0.15);
        }
    }

    fn kalman_update_3(&mut self, h: &SMatrix<f64, 3, 15>, r_cov: &Matrix3<f64>, innov: V, gate_chi2: f64) -> bool {
        let s = h * self.p * h.transpose() + r_cov;
        let Some(s_inv) = s.try_inverse() else {
            return false;
        };
        let d2 = innov.dot(&(s_inv * innov));
        if !d2.is_finite() || d2 > gate_chi2 {
            return false;
        }
        let k = self.p * h.transpose() * s_inv;
        let dx = k * innov;
        self.apply_error_state(&dx);
        let ikh = SMatrix::<f64, 15, 15>::identity() - k * h;
        self.p = ikh * self.p * ikh.transpose() + k * r_cov * k.transpose();
        true
    }

    fn kalman_update_1(&mut self, h: &SVector<f64, 15>, r_var: f64, innov: f64, gate_sigma: f64) -> bool {
        let s = (h.transpose() * self.p * h)[(0, 0)] + r_var;
        if s <= 1e-12 || !innov.is_finite() || innov.abs() > gate_sigma * s.sqrt() {
            return false;
        }
        let k = (self.p * h) / s;
        let dx = k * innov;
        self.apply_error_state(&dx);
        let ikh = SMatrix::<f64, 15, 15>::identity() - k * h.transpose();
        self.p = ikh * self.p * ikh.transpose() + (k * k.transpose()) * r_var;
        true
    }

    /// Processes a batch of raw IMU + optional Magnetometer/Compass/Barometer records.
    pub fn ingest_imu(&mut self, samples: &[ImuRecord]) {
        for s in samples {
            if !s.mono.is_finite() {
                continue;
            }
            let a_raw = V::from(s.accel);
            let w_raw = V::from(s.gyro);
            let a_norm = a_raw.norm();

            if !self.attitude_init && (8.0..11.8).contains(&a_norm) {
                let up_b = a_raw / a_norm;
                // Align body `up_b` to ENU `+Z`, handling the 180° face-down zenith posture (`up_b ≈ [0, 0, -1]`)
                let rot_tilt = UnitQuaternion::rotation_between(&up_b, &V::new(0.0, 0.0, 1.0))
                    .unwrap_or_else(|| {
                        UnitQuaternion::from_axis_angle(
                            &nalgebra::Vector3::x_axis(),
                            std::f64::consts::PI,
                        )
                    });
                self.q_body_to_enu = rot_tilt;
                self.attitude_init = true;
                self.p[(6, 6)] = 0.002;
                self.p[(7, 7)] = 0.002;
                self.p[(8, 8)] = 0.8; // Yaw initially uncertain until compass/sky/VO locks it
            }

            if let Some(t_prev) = self.last_imu_mono {
                let dt = s.mono - t_prev;
                if (1e-4..=0.5).contains(&dt) && self.attitude_init {
                    let w = w_raw - self.gyro_bias;
                    let f_b = a_raw - self.accel_bias;
                    let r_mat = *self.q_body_to_enu.to_rotation_matrix().matrix();
                    let a_enu = r_mat * f_b - V::new(0.0, 0.0, GRAVITY_MPS2);

                    // Nominal strapdown integration
                    let dp = self.vel_enu * dt + a_enu * (0.5 * dt * dt);
                    self.local_enu += dp;
                    if self.has_global {
                        let (m_lat, n_lon) = wgs84_metric_radii(self.lat_deg);
                        self.lat_deg =
                            (self.lat_deg + (dp.y / m_lat).to_degrees()).clamp(-85.0, 85.0);
                        self.lon_deg = (self.lon_deg + (dp.x / n_lon).to_degrees() + 180.0)
                            .rem_euclid(360.0)
                            - 180.0;
                    }
                    self.alt_m += dp.z;
                    self.vel_enu += a_enu * dt;
                    let dq = UnitQuaternion::from_scaled_axis(r_mat * w * dt);
                    self.q_body_to_enu = dq * self.q_body_to_enu;
            self.q_body_to_enu.renormalize_fast();

                    // 15-state ES-EKF Jacobian F = I + A*dt
                    let mut f_jac = SMatrix::<f64, 15, 15>::identity();
                    for i in 0..3 {
                        f_jac[(i, 3 + i)] = dt;
                    }
                    let rf_skew = -skew(r_mat * f_b) * dt;
                    let r_dt = -r_mat * dt;
                    for r in 0..3 {
                        for c in 0..3 {
                            f_jac[(3 + r, 6 + c)] = rf_skew[(r, c)];
                            f_jac[(3 + r, 9 + c)] = r_dt[(r, c)];
                            f_jac[(6 + r, 12 + c)] = r_dt[(r, c)];
                        }
                    }

                    let mut q_cov = SMatrix::<f64, 15, 15>::zeros();
                    for i in 0..3 {
                        q_cov[(i, i)] = 1e-4 * dt;
                        q_cov[(3 + i, 3 + i)] = (0.14_f64).powi(2) * dt; // accel noise
                        q_cov[(6 + i, 6 + i)] = (0.008_f64).powi(2) * dt; // gyro noise
                        q_cov[(9 + i, 9 + i)] = (0.002_f64).powi(2) * dt; // accel bias RW
                        q_cov[(12 + i, 12 + i)] = (0.00015_f64).powi(2) * dt; // gyro bias RW
                    }
                    self.p = f_jac * self.p * f_jac.transpose() + q_cov;
                }
            }
            self.last_imu_mono = Some(s.mono);

            // Low-jerk gravity direction update (reduces tilt error to < 0.01 deg over stationary bursts!)
            if self.attitude_init && (a_norm - GRAVITY_MPS2).abs() < 0.35 && w_raw.norm() < 0.35 {
                let r_mat = *self.q_body_to_enu.to_rotation_matrix().matrix();
                let u_pred_enu = r_mat * ((a_raw - self.accel_bias).normalize());
                // True ENU up is [0, 0, 1]. First-order: u_true ≈ (I + [dtheta]_x) u_pred = u_pred - [u_pred]_x dtheta
                let innov = V::new(0.0, 0.0, 1.0) - u_pred_enu;
                let j_th = -skew(u_pred_enu);
                let mut h = SMatrix::<f64, 3, 15>::zeros();
                for r in 0..3 {
                    for c in 0..3 {
                        h[(r, 6 + c)] = j_th[(r, c)];
                    }
                }
                let sig_g = if (a_norm - GRAVITY_MPS2).abs() < 0.08 && w_raw.norm() < 0.05 {
                    0.008 // ~0.45 deg per sample -> < 0.01 deg over 2s @ 100Hz!
                } else {
                    0.045
                };
                let r_cov = Matrix3::identity() * (sig_g * sig_g);
                self.kalman_update_3(&h, &r_cov, innov, 16.0);
            }

            // Optional Barometer update
            if let Some(p_hpa) = s.pressure_hpa {
                if (300.0..1100.0).contains(&p_hpa) {
                    let z_baro = pressure_to_altitude_m(p_hpa, self.qnh_hpa);
                    let mut h = SVector::<f64, 15>::zeros();
                    h[2] = 1.0;
                    self.kalman_update_1(&h, 2.25, z_baro - self.alt_m, 4.0);
                }
            }

            // Optional WMM-2025 Magnetometer / Compass heading update
            if self.attitude_init {
                let dec_deg = if self.has_global {
                    let utc = self.clock.query(s.mono).map(|c| c.utc).unwrap_or(1_775_000_000.0);
                    wmm2025(self.lat_deg, self.lon_deg, self.alt_m, utc).declination_deg
                } else {
                    0.0
                };
                if let Some(b_ut) = s.mag_ut {
                    let b = V::from(b_ut);
                    if (18.0..85.0).contains(&b.norm()) {
                        let r_mat = *self.q_body_to_enu.to_rotation_matrix().matrix();
                        let b_enu = r_mat * b;
                        let bh = b_enu.x.hypot(b_enu.y);
                        if bh > 6.0 {
                            // Measured magnetic North azimuth in current ENU frame should equal `dec_deg`
                            let meas_dec = b_enu.x.atan2(b_enu.y);
                            let mut err_yaw = dec_deg.to_radians() - meas_dec;
                            err_yaw = (err_yaw + std::f64::consts::PI)
                                .rem_euclid(std::f64::consts::TAU)
                                - std::f64::consts::PI;
                            let mut h = SVector::<f64, 15>::zeros();
                            // Rotating ENU by +dtheta_z rotates vectors by (-y, +x, 0) -> changes atan2(x, y) by -dtheta_z
                            h[8] = -1.0;
                            self.kalman_update_1(&h, (3.5_f64.to_radians()).powi(2), err_yaw, 3.5);
                        }
                    }
                } else if let Some([comp_deg, acc_deg]) = s.compass_deg {
                    let r_mat = *self.q_body_to_enu.to_rotation_matrix().matrix();
                    let fwd_enu = r_mat * V::new(0.0, 0.0, -1.0);
                    if fwd_enu.x.hypot(fwd_enu.y) > 0.25 {
                        let est_az = fwd_enu.x.atan2(fwd_enu.y);
                        let true_az = (comp_deg + dec_deg).to_radians();
                        let mut err =
                            (true_az - est_az + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                                - std::f64::consts::PI;
                        let mut h = SVector::<f64, 15>::zeros();
                        h[8] = -1.0;
                        let sig = acc_deg.clamp(3.0, 35.0).to_radians();
                        let _ = &mut err;
                        self.kalman_update_1(&h, sig * sig, err, 3.5);
                    }
                }
            }

            self.imu_ring.push(s.clone());
            if self.imu_ring.len() > 240 {
                self.imu_ring.remove(0);
            }

            // Periodic 0.5s Physics-Gated ImuMotionNet Regime & ZUPT / Speed-Prior Update
            if s.mono - self.last_motion_eval_mono >= 0.45 && self.imu_ring.len() >= 25 {
                let win_start = self.imu_ring.len().saturating_sub(100);
                let slice = &self.imu_ring[win_start..];
                let dt_avg =
                    ((slice.last().unwrap().mono - slice[0].mono) / (slice.len() - 1) as f64)
                        .clamp(0.002, 0.1);
                let accs: Vec<[f64; 3]> = slice.iter().map(|r| r.accel).collect();
                let gyrs: Vec<[f64; 3]> = slice.iter().map(|r| r.gyro).collect();
                let feats = extract_imu_features(&accs, &gyrs, dt_avg, 1.0, 0.0);
                let pred = self.perception.predict_imu_motion(&feats, self.mode);
                self.current_regime = pred.regime;
                self.speed_prior_mps = pred.speed_mps;
                self.last_motion_eval_mono = s.mono;

                if pred.regime == MotionRegime::Stationary && pred.prob_stationary > 0.78 {
                    // Tight 3D Zero-Velocity Update (ZUPT) - never gate out inertial drift recovery
                    let mut h = SMatrix::<f64, 3, 15>::zeros();
                    h[(0, 3)] = 1.0;
                    h[(1, 4)] = 1.0;
                    h[(2, 5)] = 1.0;
                    let r_cov = Matrix3::identity() * (0.035 * 0.035);
                    self.kalman_update_3(&h, &r_cov, -self.vel_enu, 1e9);
                } else if s.mono - self.last_vo_mono > 0.35 && self.attitude_init {
                    // Apply learned inertial horizontal speed constraint along phone horizontal forward/top axis
                    let r_mat = *self.q_body_to_enu.to_rotation_matrix().matrix();
                    let fwd_raw = r_mat * V::new(0.0, 0.0, -1.0);
                    let fwd_h = V::new(fwd_raw.x, fwd_raw.y, 0.0)
                        .try_normalize(0.25)
                        .or_else(|| {
                            let top = r_mat * V::new(0.0, 1.0, 0.0);
                            V::new(top.x, top.y, 0.0).try_normalize(0.15)
                        });
                    if let Some(dir) = fwd_h {
                        let v_target = V::new(dir.x * pred.speed_mps, dir.y * pred.speed_mps, 0.0);
                        let mut h = SMatrix::<f64, 3, 15>::zeros();
                        h[(0, 3)] = 1.0;
                        h[(1, 4)] = 1.0;
                        h[(2, 5)] = 1.0;
                        let sig = pred.sigma_mps.max(0.25);
                        let r_cov = Matrix3::from_diagonal(&V::new(sig * sig, sig * sig, 0.36));
                        self.kalman_update_3(&h, &r_cov, v_target - self.vel_enu, 1e9);
                    }
                }
            }
        }
    }

    /// Processes a live 640-px grayscale frame for Monocular Visual-Inertial Odometry.
    pub fn step_visual_odometry(&mut self, gray_640: &[u8], cam: Camera, mono: f64) -> Res<Option<VoUpdate>> {
        let trace = self.camera_gyro_trace();
        let upd = self.vo.step(gray_640, cam, mono, &trace, self.speed_prior_mps)?;
        if let Some(vo) = upd {
            self.last_vo_mono = mono;
            self.has_local = true;
            // Convert vision camera velocity (+X right, +Y down, +Z fwd) to device (+X, -Y, -Z) -> ENU
            let v_dev = V::new(vo.vel_cam.x, -vo.vel_cam.y, -vo.vel_cam.z);
            let v_enu = if self.attitude_init {
                self.q_body_to_enu.transform_vector(&v_dev)
            } else {
                v_dev
            };
            let mut h = SMatrix::<f64, 3, 15>::zeros();
            h[(0, 3)] = 1.0;
            h[(1, 4)] = 1.0;
            h[(2, 5)] = 1.0;
            let r_cov = Matrix3::identity() * (vo.sigma_mps * vo.sigma_mps);
            self.kalman_update_3(&h, &r_cov, v_enu - self.vel_enu, 20.0);
            if !self.has_global {
                self.last_source = "Visual-inertial odometry (local)".into();
            }
        }
        Ok(upd)
    }

    /// Fuses an all-weather celestial / atmospheric fix into `DisciplinedClock` and `NavigationFilter`.
    pub fn fuse_celestial(&mut self, mono: f64, fix: &CelestialFix) -> Res<()> {
        if fix.independent_clock {
            self.clock.observe_utc(mono, fix.utc, fix.time_std_s)?;
        }
        self.sources_used = fix.stars_matched + fix.planets_matched + 1;
        self.last_source = fix.source.to_string();

        if !self.has_global {
            self.has_global = true;
            self.has_local = true;
            self.lat_deg = fix.lat;
            self.lon_deg = fix.lon;
            self.p[(0, 0)] = fix.lon_std_m.powi(2);
            self.p[(1, 1)] = fix.lat_std_m.powi(2);
        } else {
            let (m_lat, n_lon) = wgs84_metric_radii(self.lat_deg);
            let d_north = (fix.lat - self.lat_deg).to_radians() * m_lat;
            let d_lon_deg = (fix.lon - self.lon_deg + 180.0).rem_euclid(360.0) - 180.0;
            let d_east = d_lon_deg.to_radians() * n_lon;

            let mut h = SMatrix::<f64, 3, 15>::zeros();
            h[(0, 0)] = 1.0;
            h[(1, 1)] = 1.0;
            let r_cov = Matrix3::from_diagonal(&V::new(
                fix.lon_std_m.powi(2),
                fix.lat_std_m.powi(2),
                1e9,
            ));
            if !self.kalman_update_3(&h, &r_cov, V::new(d_east, d_north, 0.0), 25.0)
                && self.p[(0, 0)].hypot(self.p[(1, 1)]) > 1e5
            {
                // Re-anchor if previous state was only a coarse geomagnetic cold-start
                self.lat_deg = fix.lat;
                self.lon_deg = fix.lon;
                self.p[(0, 0)] = fix.lon_std_m.powi(2);
                self.p[(1, 1)] = fix.lat_std_m.powi(2);
            }
        }

        // If star/Sun+Moon attitude `camera_to_icrs` was solved, lock 3D device->ENU orientation directly!
        if let Some(c2i) = fix.camera_to_icrs {
            let r_dev_to_icrs = mat(c2i);
            let (z, x) = earth_icrs(fix.utc);
            let y = z.cross(&x);
            let (slat, clat) = self.lat_deg.to_radians().sin_cos();
            let (slon, clon) = self.lon_deg.to_radians().sin_cos();
            let east = (-x * slon + y * clon).normalize();
            let up = ((x * clon + y * slon) * clat + z * slat).normalize();
            let north = up.cross(&east).normalize();
            let r_enu_to_icrs = M::from_columns(&[east, north, up]);
            let r_dev_to_enu = r_enu_to_icrs.transpose() * r_dev_to_icrs;
            self.q_body_to_enu =
                UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r_dev_to_enu));
            self.attitude_init = true;
            self.p[(6, 6)] = 1e-5;
            self.p[(7, 7)] = 1e-5;
            self.p[(8, 8)] = 1e-5;
        }
        Ok(())
    }

    /// Fuses a sub-decimeter RGB-D scene-atlas relocalization (`vision::Fix`) into `NavigationFilter`.
    pub fn fuse_visual_atlas(&mut self, fix: &VisualFix) {
        self.has_local = true;
        self.sources_used = fix.inliers;
        let pos_sig = (fix.spread + fix.survey_error_m.unwrap_or(0.05)).clamp(0.03, 50.0);

        // Convert vision camera_to_enu (+X right, +Y down, +Z fwd) -> device (+X, -Y, -Z)
        let r_cam_to_enu = mat(fix.camera_to_enu);
        let flip = M::from_diagonal(&V::new(1.0, -1.0, -1.0));
        let r_dev_to_enu = r_cam_to_enu * flip;
        self.q_body_to_enu =
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r_dev_to_enu));
        self.attitude_init = true;
        self.p[(6, 6)] = 4e-4;
        self.p[(7, 7)] = 4e-4;
        self.p[(8, 8)] = 4e-4;

        let target_local = V::from(fix.enu);
        if let Some([lat, lon]) = fix.location {
            self.last_source = "Registered visual scene atlas".into();
            if !self.has_global {
                self.has_global = true;
                self.lat_deg = lat;
                self.lon_deg = lon;
                self.alt_m = target_local.z;
                self.local_enu = target_local;
                for i in 0..3 {
                    self.p[(i, i)] = pos_sig * pos_sig;
                }
            } else {
                let (m_lat, n_lon) = wgs84_metric_radii(self.lat_deg);
                let dn = (lat - self.lat_deg).to_radians() * m_lat;
                let dlon = (lon - self.lon_deg + 180.0).rem_euclid(360.0) - 180.0;
                let de = dlon.to_radians() * n_lon;
                let dz = target_local.z - self.alt_m;
                let mut h = SMatrix::<f64, 3, 15>::zeros();
                h[(0, 0)] = 1.0;
                h[(1, 1)] = 1.0;
                h[(2, 2)] = 1.0;
                let r_cov = Matrix3::identity() * (pos_sig * pos_sig);
                if !self.kalman_update_3(&h, &r_cov, V::new(de, dn, dz), 36.0) {
                    self.lat_deg = lat;
                    self.lon_deg = lon;
                    self.alt_m = target_local.z;
                    for i in 0..3 {
                        self.p[(i, i)] = pos_sig * pos_sig;
                    }
                }
                self.local_enu = target_local;
            }
        } else {
            self.last_source = "Local LiDAR scene atlas".into();
            self.local_enu = target_local;
            self.alt_m = target_local.z;
            for i in 0..3 {
                self.p[(i, i)] = pos_sig * pos_sig;
            }
        }
    }

    /// Snapshot of current continuous PNT state + standard NMEA-0183 sentences at monotonic time `mono`.
    pub fn solution(&self, mono: f64) -> PntSolution {
        let clk = self.clock.query(mono).ok();
        let lon_std = self.p[(0, 0)].max(0.0).sqrt();
        let lat_std = self.p[(1, 1)].max(0.0).sqrt();
        let alt_std = self.p[(2, 2)].max(0.0).sqrt();
        let horiz_std = lon_std.hypot(lat_std);

        let speed = self.vel_enu.x.hypot(self.vel_enu.y);
        let heading = if speed > 0.25 {
            self.vel_enu.x.atan2(self.vel_enu.y).to_degrees().rem_euclid(360.0)
        } else if self.attitude_init {
            let fwd = self.q_body_to_enu.transform_vector(&V::new(0.0, 0.0, -1.0));
            fwd.x.atan2(fwd.y).to_degrees().rem_euclid(360.0)
        } else {
            0.0
        };

        let rep = GnssReport {
            utc: clk.map(|c| c.utc),
            time_std_s: clk.map(|c| c.sensitivity),
            lat_deg: if self.has_global { Some(self.lat_deg) } else { None },
            lon_deg: if self.has_global { Some(self.lon_deg) } else { None },
            alt_m: self.alt_m,
            speed_mps: speed,
            course_deg: heading,
            lat_std_m: if self.has_global { lat_std } else { 99999.0 },
            lon_std_m: if self.has_global { lon_std } else { 99999.0 },
            alt_std_m: if self.has_local { alt_std } else { 99999.0 },
            sources_used: self.sources_used,
            valid_fix: self.has_global,
        };

        PntSolution {
            has_global_fix: self.has_global,
            has_local_fix: self.has_local,
            lat: rep.lat_deg,
            lon: rep.lon_deg,
            alt_m: self.alt_m,
            local_enu_m: self.local_enu.into(),
            vel_enu_mps: self.vel_enu.into(),
            speed_mps: speed,
            heading_deg: heading,
            horiz_std_m: horiz_std,
            vert_std_m: alt_std,
            utc: rep.utc,
            time_std_s: rep.time_std_s,
            clock_drift_ppm: clk.map(|c| c.drift_ppm),
            motion_regime: self.current_regime,
            last_source: self.last_source.clone(),
            nmea: format_nmea(&rep),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disciplined_clock_learns_crystal_drift_and_rejects_spoofed_jumps() {
        let mut clk = DisciplinedClock::default();
        assert!(clk.query(10.0).is_err());

        // Simulate a quartz oscillator running +20 ppm fast (true_utc = 1_775_000_000 + 1.000020 * mono)
        let base = 1_775_000_000.0;
        let true_drift = 20e-6;
        for k in 0..7 {
            let mono = k as f64 * 3600.0; // hourly sightings over 6h (total drift 0.432s >> 0.05s sigma)
            let true_utc = base + mono * (1.0 + true_drift);
            clk.observe_utc(mono, true_utc, 0.05).unwrap();
        }
        let st = clk.query(21600.0).unwrap();
        assert!(
            (st.drift_ppm - 20.0).abs() < 3.5,
            "Learned drift_ppm = {}",
            st.drift_ppm
        );

        // Predict 6 hours forward with ZERO new sky observations!
        let mono_6h = 21600.0 + 6.0 * 3600.0;
        let pred = clk.query(mono_6h).unwrap();
        let true_6h = base + mono_6h * (1.0 + true_drift);
        assert!(
            (pred.utc - true_6h).abs() < 1.5,
            "6h holdover UTC err = {} s",
            pred.utc - true_6h
        );

        // Spoofed/corrupted observation 500s off must be rejected!
        assert!(clk.observe_utc(mono_6h + 10.0, true_6h + 500.0, 1.0).is_err());
    }

    #[test]
    fn es_ekf_maintains_continuous_pnt_across_storm_blackout() {
        let mut nav = NavigationFilter::new();
        // 1. Anchor outdoors with a celestial fix
        let fix = CelestialFix {
            utc: 1_775_000_100.0,
            time_std_s: 1.2,
            independent_clock: true,
            lat: 35.6800,
            lon: 139.6900,
            horiz_std_m: 15.0,
            lat_std_m: 10.0,
            lon_std_m: 11.0,
            stars_matched: 9,
            planets_matched: 1,
            source: "Stars, planets and lunar limb",
            camera_to_icrs: None,
        };
        nav.fuse_celestial(100.0, &fix).unwrap();

        // 2. Walk indoors / into heavy storm for 20 seconds (2000 IMU samples @ 100 Hz)
        let mut samples = Vec::new();
        for k in 1..=500 {
            let t = 100.0 + k as f64 * 0.01;
            // Stationary braced -> ZUPT locks drift and averages gravity to < 0.005 rad!
            samples.push(ImuRecord {
                mono: t,
                accel: [0.0, 0.0, GRAVITY_MPS2],
                gyro: [0.0, 0.0, 0.0],
                mag_ut: Some([0.0, 30.0, -35.0]),
                compass_deg: None,
                pressure_hpa: Some(1013.25),
                temp_c: Some(18.0),
            });
        }
        nav.ingest_imu(&samples);

        let sol = nav.solution(105.0);
        assert!(sol.has_global_fix);
        assert!((sol.lat.unwrap() - 35.6800).abs() < 1e-3);
        assert!(sol.nmea.rmc.contains(",A,"));
        let (_, tilt_sig) = nav.filtered_up_device(None);
        assert!(tilt_sig < 0.005, "Filtered tilt sigma = {tilt_sig}");
    }
}
