//! Physics-gated tiny pure-Rust quantized perception micro-networks (< 0.2 ms in WASM, ~21 KB weights).
//! Never outputs coordinates or UTC directly; produces cloud/obstruction weights, PSF vs. artifact scores,
//! and 6-axis IMU motion-regime / velocity priors for the exact f64 physics & EKF solvers.
use crate::V;
use serde::{Deserialize, Serialize};

const EMBEDDED_WEIGHTS: &[u8] = include_bytes!("../data/perception.bin");
pub const MAGIC: &[u8; 8] = b"SKYPNN01";

pub const FLAG_SKYDOME_NET: u32 = 1 << 0;
pub const FLAG_STARPATCH_NET: u32 = 1 << 1;
pub const FLAG_IMU_NET: u32 = 1 << 2;

pub const SKY_EL_RINGS: usize = 8;
pub const SKY_AZ_SECTORS: usize = 16;
pub const SKY_BINS: usize = SKY_EL_RINGS * SKY_AZ_SECTORS; // 128
pub const SKY_BIN_FEATS: usize = 8;

pub const PATCH_FEATS: usize = 52; // 7x7 normalized patch + [log_snr, rb_color, bg_grad]
pub const IMU_FEATS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerceptionMode {
    Hybrid,
    StrictStatic,
}

impl Default for PerceptionMode {
    fn default() -> Self {
        Self::Hybrid
    }
}

#[derive(Clone, Debug)]
pub struct QuantLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>, // unpacked row-major [out_dim, in_dim]
    pub b: Vec<f32>, // [out_dim]
}

impl QuantLinear {
    pub fn forward_silu(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = silu(acc);
        }
    }

    pub fn forward_raw(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[derive(Clone, Debug)]
pub struct SkyDomeNet {
    pub l1: QuantLinear,   // 8 -> 24
    pub l2: QuantLinear,   // 72 -> 24 (self + az_neighbors + el_neighbors)
    pub mask: QuantLinear, // 24 -> 1
    pub g1: QuantLinear,   // 52 -> 48
    pub g2: QuantLinear,   // 48 -> 4 (sx, sy, sz, log_sigma_rad)
}

#[derive(Clone, Debug)]
pub struct StarPatchNet {
    pub l1: QuantLinear, // 52 -> 32
    pub l2: QuantLinear, // 32 -> 16
    pub l3: QuantLinear, // 16 -> 3 (logit_psf, dx_raw, dy_raw)
}

#[derive(Clone, Debug)]
pub struct ImuMotionNet {
    pub l1: QuantLinear, // 24 -> 48
    pub l2: QuantLinear, // 48 -> 32
    pub l3: QuantLinear, // 32 -> 5 (3 regime logits, speed_raw, log_sigma_mps)
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub skydome_hybrid_p95_deg: f32,
    pub skydome_static_p95_deg: f32,
    pub starpatch_f1: f32,
    pub starpatch_static_f1: f32,
    pub imu_vel_rmse_mps: f32,
    pub imu_static_rmse_mps: f32,
}

#[derive(Clone, Debug)]
pub struct Perception {
    pub flags: u32,
    pub metrics: ValidationMetrics,
    pub skydome: Option<SkyDomeNet>,
    pub starpatch: Option<StarPatchNet>,
    pub imu: Option<ImuMotionNet>,
}

#[derive(Clone, Debug)]
pub struct SkyDomePrediction {
    /// Per-bin clean sky confidence weight in [0, 1] (downweights cloud-gap glare, shadows, trees, walls).
    pub bin_weights: [f64; SKY_BINS],
    /// Unit Sun direction prior in the gravity-aligned local frame `(e1, e2, up)`.
    pub sun_prior_grav: V,
    /// Epistemic angular 1-sigma uncertainty (radians).
    pub sigma_rad: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct StarPatchPrediction {
    pub prob_celestial: f64,
    pub dx_px: f64,
    pub dy_px: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionRegime {
    Stationary,
    Pedestrian,
    Vehicle,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ImuMotionPrediction {
    pub regime: MotionRegime,
    pub prob_stationary: f64,
    pub speed_mps: f64,
    pub sigma_mps: f64,
}

fn read_u32(b: &[u8], off: &mut usize) -> Option<u32> {
    if *off + 4 > b.len() {
        return None;
    }
    let v = u32::from_le_bytes(b[*off..*off + 4].try_into().ok()?);
    *off += 4;
    Some(v)
}

fn read_f32(b: &[u8], off: &mut usize) -> Option<f32> {
    if *off + 4 > b.len() {
        return None;
    }
    let v = f32::from_le_bytes(b[*off..*off + 4].try_into().ok()?);
    *off += 4;
    Some(v)
}

fn read_quant_linear(b: &[u8], off: &mut usize, in_dim: usize, out_dim: usize) -> Option<QuantLinear> {
    let fi = read_u32(b, off)? as usize;
    let fo = read_u32(b, off)? as usize;
    if fi != in_dim || fo != out_dim {
        return None;
    }
    let w_scale = read_f32(b, off)?;
    let n_w = in_dim * out_dim;
    if *off + n_w * 2 + out_dim * 4 > b.len() {
        return None;
    }
    let mut w = Vec::with_capacity(n_w);
    for _ in 0..n_w {
        let q = i16::from_le_bytes([b[*off], b[*off + 1]]);
        *off += 2;
        w.push(q as f32 * w_scale);
    }
    let mut bias = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        bias.push(read_f32(b, off)?);
    }
    Some(QuantLinear {
        in_dim,
        out_dim,
        w,
        b: bias,
    })
}

pub fn serialize_quant_linear(out: &mut Vec<u8>, in_dim: usize, out_dim: usize, w: &[f32], b: &[f32]) {
    assert_eq!(w.len(), in_dim * out_dim);
    assert_eq!(b.len(), out_dim);
    let max_abs = w.iter().fold(1e-8f32, |m, v| m.max(v.abs()));
    let scale = max_abs / 32767.0;
    out.extend_from_slice(&(in_dim as u32).to_le_bytes());
    out.extend_from_slice(&(out_dim as u32).to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    for &v in w {
        let q = (v / scale).round().clamp(-32767.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    for &v in b {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

impl Perception {
    pub fn embedded() -> Self {
        Self::from_bytes(EMBEDDED_WEIGHTS)
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let fallback = Self {
            flags: 0,
            metrics: ValidationMetrics::default(),
            skydome: None,
            starpatch: None,
            imu: None,
        };
        if bytes.len() < 40 || &bytes[..8] != MAGIC {
            return fallback;
        }
        let mut off = 8;
        let Some(flags) = read_u32(bytes, &mut off) else {
            return fallback;
        };
        let Some(_ver) = read_u32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m0) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m1) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m2) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m3) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m4) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let Some(m5) = read_f32(bytes, &mut off) else {
            return fallback;
        };
        let metrics = ValidationMetrics {
            skydome_hybrid_p95_deg: m0,
            skydome_static_p95_deg: m1,
            starpatch_f1: m2,
            starpatch_static_f1: m3,
            imu_vel_rmse_mps: m4,
            imu_static_rmse_mps: m5,
        };

        let skydome = (|| {
            Some(SkyDomeNet {
                l1: read_quant_linear(bytes, &mut off, SKY_BIN_FEATS, 24)?,
                l2: read_quant_linear(bytes, &mut off, 72, 24)?,
                mask: read_quant_linear(bytes, &mut off, 24, 1)?,
                g1: read_quant_linear(bytes, &mut off, 52, 48)?,
                g2: read_quant_linear(bytes, &mut off, 48, 4)?,
            })
        })();

        let starpatch = (|| {
            Some(StarPatchNet {
                l1: read_quant_linear(bytes, &mut off, PATCH_FEATS, 32)?,
                l2: read_quant_linear(bytes, &mut off, 32, 16)?,
                l3: read_quant_linear(bytes, &mut off, 16, 3)?,
            })
        })();

        let imu = (|| {
            Some(ImuMotionNet {
                l1: read_quant_linear(bytes, &mut off, IMU_FEATS, 48)?,
                l2: read_quant_linear(bytes, &mut off, 48, 32)?,
                l3: read_quant_linear(bytes, &mut off, 32, 5)?,
            })
        })();

        if skydome.is_none() || starpatch.is_none() || imu.is_none() {
            return fallback;
        }
        Self {
            flags,
            metrics,
            skydome,
            starpatch,
            imu,
        }
    }

    pub fn predict_skydome(
        &self,
        bins: &[[f32; SKY_BIN_FEATS]; SKY_BINS],
        mode: PerceptionMode,
    ) -> Option<SkyDomePrediction> {
        if mode == PerceptionMode::StrictStatic || (self.flags & FLAG_SKYDOME_NET) == 0 {
            return None;
        }
        let net = self.skydome.as_ref()?;
        let mut h1 = [[0.0f32; 24]; SKY_BINS];
        for b in 0..SKY_BINS {
            if bins[b][4] > 0.01 {
                net.l1.forward_silu(&bins[b], &mut h1[b]);
            }
        }
        let mut h2 = [[0.0f32; 24]; SKY_BINS];
        let mut weights = [0.0f64; SKY_BINS];
        let mut cat = [0.0f32; 72];
        for el in 0..SKY_EL_RINGS {
            for az in 0..SKY_AZ_SECTORS {
                let idx = el * SKY_AZ_SECTORS + az;
                let cov = bins[idx][4];
                if cov <= 0.01 {
                    continue;
                }
                let az_l = el * SKY_AZ_SECTORS + (az + SKY_AZ_SECTORS - 1) % SKY_AZ_SECTORS;
                let az_r = el * SKY_AZ_SECTORS + (az + 1) % SKY_AZ_SECTORS;
                let el_d = el.saturating_sub(1) * SKY_AZ_SECTORS + az;
                let el_u = (el + 1).min(SKY_EL_RINGS - 1) * SKY_AZ_SECTORS + az;
                for c in 0..24 {
                    cat[c] = h1[idx][c];
                    cat[24 + c] = 0.5 * (h1[az_l][c] + h1[az_r][c]);
                    cat[48 + c] = 0.5 * (h1[el_d][c] + h1[el_u][c]);
                }
                net.l2.forward_silu(&cat, &mut h2[idx]);
                let mut m_raw = [0.0f32; 1];
                net.mask.forward_raw(&h2[idx], &mut m_raw);
                weights[idx] = (sigmoid(m_raw[0]) * cov) as f64;
            }
        }

        let mut pool = [0.0f32; 52];
        for c in 24..48 {
            pool[c] = -1e4;
        }
        let mut w_sum = 0.0f32;
        let mut valid_cnt = 0.0f32;
        let mut dir_acc = [0.0f32; 3];
        for b in 0..SKY_BINS {
            let cov = bins[b][4];
            if cov > 0.01 {
                valid_cnt += 1.0;
            }
            let w = weights[b] as f32;
            if w <= 1e-5 {
                continue;
            }
            w_sum += w;
            for c in 0..24 {
                pool[c] += w * h2[b][c];
                let wh = w * h2[b][c];
                if wh > pool[24 + c] {
                    pool[24 + c] = wh;
                }
            }
            // Brightness-weighted directional moment
            let lum_w = w * (bins[b][0].clamp(-3.0, 4.0) + 3.1);
            dir_acc[0] += lum_w * bins[b][5];
            dir_acc[1] += lum_w * bins[b][6];
            dir_acc[2] += lum_w * bins[b][7];
        }
        if w_sum <= 1e-4 {
            return None;
        }
        for c in 0..24 {
            pool[c] /= w_sum;
            if pool[24 + c] < -9e3 {
                pool[24 + c] = 0.0;
            }
        }
        let dn = (dir_acc[0] * dir_acc[0] + dir_acc[1] * dir_acc[1] + dir_acc[2] * dir_acc[2])
            .sqrt()
            .max(1e-6);
        pool[48] = dir_acc[0] / dn;
        pool[49] = dir_acc[1] / dn;
        pool[50] = dir_acc[2] / dn;
        pool[51] = valid_cnt / (SKY_BINS as f32);

        let mut g_mid = [0.0f32; 48];
        let mut g_out = [0.0f32; 4];
        net.g1.forward_silu(&pool, &mut g_mid);
        net.g2.forward_raw(&g_mid, &mut g_out);

        let raw_dir = V::new(g_out[0] as f64, g_out[1] as f64, g_out[2] as f64);
        let sun_prior_grav = raw_dir.try_normalize(1e-6)?;
        let sigma_rad = (g_out[3].clamp(-4.5, 0.8).exp() as f64).clamp(0.012, 1.2);
        Some(SkyDomePrediction {
            bin_weights: weights,
            sun_prior_grav,
            sigma_rad,
        })
    }

    pub fn predict_starpatch(
        &self,
        feats: &[f32; PATCH_FEATS],
        mode: PerceptionMode,
    ) -> Option<StarPatchPrediction> {
        if mode == PerceptionMode::StrictStatic || (self.flags & FLAG_STARPATCH_NET) == 0 {
            return None;
        }
        let net = self.starpatch.as_ref()?;
        let mut h1 = [0.0f32; 32];
        let mut h2 = [0.0f32; 16];
        let mut out = [0.0f32; 3];
        net.l1.forward_silu(feats, &mut h1);
        net.l2.forward_silu(&h1, &mut h2);
        net.l3.forward_raw(&h2, &mut out);
        Some(StarPatchPrediction {
            prob_celestial: sigmoid(out[0]) as f64,
            dx_px: 0.75 * (out[1].clamp(-8.0, 8.0).tanh() as f64),
            dy_px: 0.75 * (out[2].clamp(-8.0, 8.0).tanh() as f64),
        })
    }

    pub fn predict_imu_motion(
        &self,
        feats: &[f32; IMU_FEATS],
        mode: PerceptionMode,
    ) -> ImuMotionPrediction {
        if mode == PerceptionMode::Hybrid && (self.flags & FLAG_IMU_NET) != 0 {
            if let Some(net) = &self.imu {
                let mut h1 = [0.0f32; 48];
                let mut h2 = [0.0f32; 32];
                let mut out = [0.0f32; 5];
                net.l1.forward_silu(feats, &mut h1);
                net.l2.forward_silu(&h1, &mut h2);
                net.l3.forward_raw(&h2, &mut out);

                let m = out[0].max(out[1]).max(out[2]);
                let e0 = (out[0] - m).exp();
                let e1 = (out[1] - m).exp();
                let e2 = (out[2] - m).exp();
                let s = e0 + e1 + e2;
                let (p0, p1, p2) = ((e0 / s) as f64, (e1 / s) as f64, (e2 / s) as f64);
                let regime = if p0 >= p1 && p0 >= p2 {
                    MotionRegime::Stationary
                } else if p1 >= p2 {
                    MotionRegime::Pedestrian
                } else {
                    MotionRegime::Vehicle
                };
                let raw_speed = if regime == MotionRegime::Stationary && p0 > 0.85 {
                    0.0
                } else {
                    (silu(out[3]).max(0.0) as f64).clamp(0.0, 35.0)
                };
                let sigma_mps = (out[4].clamp(-3.5, 2.5).exp() as f64).clamp(0.03, 8.0);
                return ImuMotionPrediction {
                    regime,
                    prob_stationary: p0,
                    speed_mps: raw_speed,
                    sigma_mps,
                };
            }
        }
        static_imu_motion_fallback(feats)
    }
}

/// Deterministic static IMU motion heuristic used as control baseline and physics fallback.
pub fn static_imu_motion_fallback(feats: &[f32; IMU_FEATS]) -> ImuMotionPrediction {
    let a_horiz_rms = feats[1] as f64;
    let a_vert_rms = feats[3] as f64;
    let gyro_rms = feats[8] as f64;
    let dom_freq = feats[17] as f64;
    let step_corr = feats[18] as f64;

    let total_dyn = a_horiz_rms.hypot(a_vert_rms);
    if total_dyn < 0.14 && gyro_rms < 0.045 {
        ImuMotionPrediction {
            regime: MotionRegime::Stationary,
            prob_stationary: 0.95,
            speed_mps: 0.0,
            sigma_mps: 0.05,
        }
    } else if (1.1..=3.6).contains(&dom_freq) && a_vert_rms > 0.35 && step_corr > 0.15 {
        // Weinberg empirical pedestrian step-speed model: v ~ k * f * a_vert_rms^(1/4)
        let speed = (0.58 * dom_freq * a_vert_rms.powf(0.25)).clamp(0.3, 4.2);
        ImuMotionPrediction {
            regime: MotionRegime::Pedestrian,
            prob_stationary: 0.02,
            speed_mps: speed,
            sigma_mps: 0.45,
        }
    } else {
        ImuMotionPrediction {
            regime: MotionRegime::Vehicle,
            prob_stationary: 0.05,
            speed_mps: (a_horiz_rms * 2.5).clamp(0.0, 15.0),
            sigma_mps: 4.5,
        }
    }
}

/// Canonical unit direction of bin `(el_idx, az_idx)` in the gravity-aligned local frame `(e1, e2, up)`.
#[inline]
pub fn sky_bin_direction(el_idx: usize, az_idx: usize) -> V {
    let el_deg = 6.0 + (el_idx as f64 + 0.5) * (80.0 / SKY_EL_RINGS as f64);
    let az_rad = (az_idx as f64 + 0.5) * std::f64::consts::TAU / SKY_AZ_SECTORS as f64;
    let (sel, cel) = el_deg.to_radians().sin_cos();
    let (saz, caz) = az_rad.sin_cos();
    V::new(cel * caz, cel * saz, sel)
}

/// Builds an orthonormal gravity-aligned basis `(e1, e2, up)` from camera-frame `up`.
pub fn gravity_basis(up_cam: V) -> (V, V, V) {
    let u = up_cam.normalize();
    let seed = if u.x.abs() < 0.85 {
        V::new(1.0, 0.0, 0.0)
    } else {
        V::new(0.0, 1.0, 0.0)
    };
    let e1 = u.cross(&seed).normalize();
    let e2 = u.cross(&e1).normalize();
    (e1, e2, u)
}

/// Extracts the 24 invariant statistical & spectral features from a 1-second window of
/// `(dt_s, accel_mps2, gyro_rads)` samples (with optional `mag_norm_ut` and `baro_dz_mps`).
pub fn extract_imu_features(
    accel: &[[f64; 3]],
    gyro: &[[f64; 3]],
    dt_s: f64,
    mag_stability: f64,
    baro_dz_mps: f64,
) -> [f32; IMU_FEATS] {
    let n = accel.len().min(gyro.len());
    if n < 4 || dt_s <= 1e-5 {
        return [0.0; IMU_FEATS];
    }
    let nf = n as f64;
    let mut mean_a = V::zeros();
    for i in 0..n {
        mean_a += V::from(accel[i]);
    }
    mean_a /= nf;
    let g_norm = mean_a.norm();
    let g_hat = if g_norm > 1.0 {
        mean_a / g_norm
    } else {
        V::new(0.0, 0.0, 1.0)
    };

    let mut av = Vec::with_capacity(n);
    let mut ah = Vec::with_capacity(n);
    let mut gh = Vec::with_capacity(n);
    let mut gv = Vec::with_capacity(n);
    let mut g_tot = Vec::with_capacity(n);

    for i in 0..n {
        let a = V::from(accel[i]) - mean_a;
        let v_comp = a.dot(&g_hat);
        let h_comp = (a - g_hat * v_comp).norm();
        av.push(v_comp);
        ah.push(h_comp);

        let w = V::from(gyro[i]);
        let wv = w.dot(&g_hat).abs();
        let wh = (w - g_hat * w.dot(&g_hat)).norm();
        gv.push(wv);
        gh.push(wh);
        g_tot.push(w.norm());
    }

    let ah_mean = ah.iter().sum::<f64>() / nf;
    let ah_rms = (ah.iter().map(|x| x * x).sum::<f64>() / nf).sqrt();
    let ah_max = ah.iter().copied().fold(0.0f64, f64::max);
    let av_rms = (av.iter().map(|x| x * x).sum::<f64>() / nf).sqrt();
    let (av_min, av_max) = av
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let av_p2p = (av_max - av_min).max(0.0);
    let av_skew = if av_rms > 1e-3 {
        (av.iter().map(|x| (x / av_rms).powi(3)).sum::<f64>() / nf).clamp(-5.0, 5.0)
    } else {
        0.0
    };

    let mut jerk_sq = 0.0;
    let mut jerk_max = 0.0f64;
    for i in 1..n {
        let da = (V::from(accel[i]) - V::from(accel[i - 1])).norm() / dt_s;
        jerk_sq += da * da;
        jerk_max = jerk_max.max(da);
    }
    let jerk_rms = (jerk_sq / (n - 1) as f64).sqrt();

    let gyro_rms = (g_tot.iter().map(|x| x * x).sum::<f64>() / nf).sqrt();
    let gv_rms = (gv.iter().map(|x| x * x).sum::<f64>() / nf).sqrt();
    let gh_rms = (gh.iter().map(|x| x * x).sum::<f64>() / nf).sqrt();
    let gyro_max = g_tot.iter().copied().fold(0.0f64, f64::max);

    // Discrete spectral energy across walking/vehicle frequency bands (0.5 - 10 Hz)
    let bands = [
        (0.5, 1.0),
        (1.0, 2.0),
        (2.0, 3.0),
        (3.0, 5.0),
        (5.0, 10.0),
    ];
    let mut band_e = [0.0f64; 5];
    let mut best_f = 0.0;
    let mut best_p = 0.0;
    for fi in 1..=20 {
        let freq = fi as f64 * 0.5;
        let omega = std::f64::consts::TAU * freq * dt_s;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &v) in av.iter().enumerate() {
            let ang = omega * k as f64;
            re += v * ang.cos();
            im -= v * ang.sin();
        }
        let pwr = (re * re + im * im) / (nf * nf);
        if (0.5..=4.5).contains(&freq) && pwr > best_p {
            best_p = pwr;
            best_f = freq;
        }
        for (bi, &(lo, hi)) in bands.iter().enumerate() {
            if freq >= lo && freq <= hi {
                band_e[bi] += pwr;
            }
        }
    }

    // Normalized step-period autocorrelation peak (lags corresponding to 0.28s - 1.0s)
    let lag_min = ((0.28 / dt_s).round() as usize).max(1);
    let lag_max = ((1.0 / dt_s).round() as usize).min(n.saturating_sub(2));
    let mut max_ac = 0.0f64;
    let denom = av.iter().map(|x| x * x).sum::<f64>().max(1e-6);
    if lag_max >= lag_min {
        for lag in lag_min..=lag_max {
            let c: f64 = (0..n - lag).map(|i| av[i] * av[i + lag]).sum();
            max_ac = max_ac.max((c / denom).clamp(-1.0, 1.0));
        }
    }

    let ag_cov: f64 = (0..n)
        .map(|i| (ah[i] - ah_mean) * (g_tot[i] - gyro_rms))
        .sum::<f64>()
        / nf;
    let ag_corr = (ag_cov / (ah_rms * gyro_rms + 1e-4)).clamp(-1.0, 1.0);

    [
        ah_mean as f32,
        ah_rms as f32,
        ah_max.min(30.0) as f32,
        av_rms as f32,
        av_p2p.min(40.0) as f32,
        av_skew as f32,
        (jerk_rms * 0.05).min(20.0) as f32,
        (jerk_max * 0.02).min(20.0) as f32,
        gyro_rms as f32,
        gv_rms as f32,
        gh_rms as f32,
        gyro_max.min(15.0) as f32,
        (band_e[0] + 1e-6).ln() as f32,
        (band_e[1] + 1e-6).ln() as f32,
        (band_e[2] + 1e-6).ln() as f32,
        (band_e[3] + 1e-6).ln() as f32,
        (band_e[4] + 1e-6).ln() as f32,
        best_f as f32,
        max_ac as f32,
        ag_corr as f32,
        gh_rms as f32,
        mag_stability.clamp(0.0, 2.0) as f32,
        baro_dz_mps.clamp(-10.0, 10.0) as f32,
        (g_norm - 9.80665).clamp(-5.0, 5.0) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graceful_fallback_and_quantization_roundtrip() {
        let p = Perception::from_bytes(b"short");
        assert_eq!(p.flags, 0);
        let feats = [0.0f32; IMU_FEATS];
        let m = p.predict_imu_motion(&feats, PerceptionMode::Hybrid);
        assert_eq!(m.regime, MotionRegime::Stationary);

        let mut buf = Vec::new();
        let w = vec![0.25f32, -0.5, 0.75, -0.125, 0.0, 0.9];
        let b = vec![0.1f32, -0.2];
        serialize_quant_linear(&mut buf, 3, 2, &w, &b);
        let mut off = 0;
        let ql = read_quant_linear(&buf, &mut off, 3, 2).unwrap();
        for (a, c) in w.iter().zip(&ql.w) {
            assert!((a - c).abs() < 1e-4);
        }
    }

    #[test]
    fn imu_feature_extractor_detects_stationary_vs_walking() {
        let stationary_a = vec![[0.0, 0.0, 9.81]; 100];
        let stationary_g = vec![[0.002, -0.001, 0.001]; 100];
        let f_stat = extract_imu_features(&stationary_a, &stationary_g, 0.01, 1.0, 0.0);
        let p_stat = static_imu_motion_fallback(&f_stat);
        assert_eq!(p_stat.regime, MotionRegime::Stationary);

        let mut walk_a = Vec::with_capacity(100);
        let mut walk_g = Vec::with_capacity(100);
        for k in 0..100 {
            let t = k as f64 * 0.01;
            let s = (std::f64::consts::TAU * 2.0 * t).sin();
            walk_a.push([0.4 * s, 0.2, 9.81 + 2.2 * s]);
            walk_g.push([0.3 * s, 0.25 * s.cos(), 0.15]);
        }
        let f_walk = extract_imu_features(&walk_a, &walk_g, 0.01, 1.0, 0.0);
        let p_walk = static_imu_motion_fallback(&f_walk);
        assert_eq!(p_walk.regime, MotionRegime::Pedestrian);
        assert!((0.8..2.6).contains(&p_walk.speed_mps));
    }
}
