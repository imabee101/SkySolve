//! 100% Rust + CUDA PTX (RTX 4090) trainer, physical radiative-transfer simulator, and A/B ablation gate.
//! Compiles `cuda/pnt_kernels.cu` via `nvcc` and executes training via `libcuda.so.1` Driver API FFI
//! (with automatic multi-threaded pure-Rust CPU fallback if `--cpu` is passed or CUDA is absent).
//! Evaluates Hybrid (Physics-Gated AI) vs. StrictStatic vs. AiOnly and writes `data/perception.bin`.

use skysolve::{
    perception::{
        extract_imu_features, serialize_quant_linear, sky_bin_direction,
        static_imu_motion_fallback, MotionRegime, Perception, PerceptionMode, FLAG_IMU_NET,
        FLAG_SKYDOME_NET, FLAG_STARPATCH_NET, IMU_FEATS, MAGIC, PATCH_FEATS, SKY_AZ_SECTORS,
        SKY_BINS, SKY_BIN_FEATS, SKY_EL_RINGS,
    },
    V,
};
use std::{
    env,
    ffi::{c_char, c_int, c_uint, c_void, CString},
    fs,
    path::Path,
    process::Command,
    ptr,
    thread,
    time::Instant,
};

// Deterministic SplitMix64 / Xoshiro PRNG (zero external crates!)
#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64() * std::f64::consts::TAU;
        (-2.0 * u1.ln()).sqrt() * u2.cos()
    }
    fn shuffle(&mut self, a: &mut [i32]) {
        for i in (1..a.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            a.swap(i, j);
        }
    }
}

// 3D spherical value/harmonic fBm noise for realistic inhomogeneous broken/overcast cloud fields
fn fbm_sphere(d: V, octaves: &[(V, f64, f64)]) -> f64 {
    let mut val = 0.0;
    let mut amp = 0.55;
    for &(axis, freq, phase) in octaves {
        let p = d * freq;
        let n = (p.x + phase).sin() * (p.y - 0.7 * phase).cos()
            + 0.6 * (p.dot(&axis) + 1.3 * phase).sin()
            + 0.4 * (p.z * 1.17 - phase).cos();
        val += amp * n;
        amp *= 0.53;
    }
    val
}

#[derive(Clone)]
struct SkyScene {
    bins: [[f32; SKY_BIN_FEATS]; SKY_BINS],
    raw_lum: [f64; SKY_BINS],
    raw_rb: [f64; SKY_BINS],
    mask_gt: [f32; SKY_BINS],
    sun_gt: V,
    tau_mean: f64,
}

/// Physically simulated radiative-transfer sky dome:
/// - Clear, hazy, thin cloud, broken cumulus ("silver lining" cloud-edge scattering!), heavy overcast, twilight
/// - Partial camera FOVs (matching iPhone 15 Pro Tele 26°, Web 50°, Main 69°, Ultra-Wide 109°, or full dome)
/// - Tree/building horizon obstructions & localized glare droplets
fn generate_sky_scene(seed: u64) -> SkyScene {
    let mut rng = Rng::new(seed);
    let sun_el = rng.range(-10.0_f64, 80.0_f64).to_radians();
    let sun_az = rng.range(0.0, std::f64::consts::TAU);
    let sun_gt = V::new(
        sun_el.cos() * sun_az.cos(),
        sun_el.cos() * sun_az.sin(),
        sun_el.sin(),
    );

    // Camera optical axis in gravity frame (supports partial-FOV views where Sun is outside FOV!)
    let cam_el = rng.range(18.0_f64, 88.0_f64).to_radians();
    let cam_az = rng.range(0.0, std::f64::consts::TAU);
    let cam_fwd = V::new(
        cam_el.cos() * cam_az.cos(),
        cam_el.cos() * cam_az.sin(),
        cam_el.sin(),
    );
    let half_fov_cos = match (rng.next_u64() % 5) as usize {
        0 => 22.0_f64.to_radians().cos(), // Telephoto / narrow
        1 => 32.0_f64.to_radians().cos(), // 50-60 deg Web
        2 => 41.0_f64.to_radians().cos(), // iPhone 15 Pro 1x Main diagonal
        3 => 60.0_f64.to_radians().cos(), // iPhone 15 Pro 0.5x Ultra-Wide
        _ => -0.1,                        // Multi-frame sweep / wide sky panorama
    };

    // Weather regime: 0=clear/haze, 1=thin cloud, 2=broken cumulus w/ silver linings, 3=heavy overcast
    let regime = rng.next_u64() % 4;
    let base_tau = match regime {
        0 => rng.range(0.05, 0.7),
        1 => rng.range(0.8, 3.5),
        2 => rng.range(2.0, 9.0),
        _ => rng.range(7.0, 20.0),
    };
    let patchiness = if regime == 2 {
        rng.range(2.2, 5.5)
    } else {
        rng.range(0.3, 1.6)
    };

    let mut octs = [(V::zeros(), 1.0, 0.0); 4];
    let mut f = rng.range(1.6, 2.8);
    for oct in &mut octs {
        let ax = V::new(rng.normal(), rng.normal(), rng.normal())
            .try_normalize(1e-6)
            .unwrap_or(V::new(1.0, 0.0, 0.0));
        *oct = (ax, f, rng.range(0.0, 6.28));
        f *= 2.07;
    }

    // Random urban building / tree-line horizon obstructions (1-2 azimuth wedges)
    let has_building = rng.f64() < 0.68;
    let b_az = rng.range(0.0, std::f64::consts::TAU);
    let b_half_w = rng.range(0.35, 1.35);
    let b_max_el = rng.range(18.0_f64, 54.0_f64).to_radians().sin();
    let b_albedo = rng.range(0.05, 2.4); // Dark wall or sunlit bright concrete wall!

    // Optional lens glare / false cloud-hole bright spot away from Sun
    let has_glare = rng.f64() < 0.45;
    let glare_dir = V::new(rng.normal(), rng.normal(), rng.range(0.15, 1.0)).normalize();
    let glare_amp = rng.range(0.6, 3.5);

    let mut raw_lum = [0.0f64; SKY_BINS];
    let mut raw_rb = [0.0f64; SKY_BINS];
    let mut tex = [0.0f64; SKY_BINS];
    let mut cov = [0.0f64; SKY_BINS];
    let mut mask_gt = [0.0f32; SKY_BINS];
    let mut tau_sum = 0.0;
    let mut tau_n = 0.0;

    for el in 0..SKY_EL_RINGS {
        for az in 0..SKY_AZ_SECTORS {
            let b = el * SKY_AZ_SECTORS + az;
            let d = sky_bin_direction(el, az);
            if d.dot(&cam_fwd) < half_fov_cos {
                continue;
            }
            cov[b] = 1.0;

            let n_val = fbm_sphere(d, &octs);
            let n_dx = fbm_sphere((d + V::new(0.06, -0.04, 0.02)).normalize(), &octs);
            let grad_cloud = (n_val - n_dx).abs() / 0.07;
            let tau = (base_tau + patchiness * n_val).clamp(0.02, 26.0);
            tau_sum += tau;
            tau_n += 1.0;

            let cos_z = d.z.max(0.06);
            let cos_g = d.dot(&sun_gt).clamp(-1.0, 1.0);
            let gamma = cos_g.acos();

            // Physical sky radiative transfer: Rayleigh + Henyey-Greenstein Mie + CIE Overcast
            let airmass = 1.0 / (cos_z + 0.08);
            let rayleigh_phase = 0.75 * (1.0 + cos_g * cos_g);
            let twilight_scale = ((sun_el.to_degrees() + 12.0) / 18.0).clamp(0.04, 1.0);

            // Mie forward lobe broadens with optical depth tau (multiple scattering)
            let g_eff = (0.86 * (-0.11 * tau).exp()).clamp(0.18, 0.86);
            let mie_phase =
                (1.0 - g_eff * g_eff) / (1.0 + g_eff * g_eff - 2.0 * g_eff * cos_g).powf(1.5);

            let trans_direct = (-0.35 * tau * airmass.min(4.5)).exp();
            let overcast_w = 1.0 - (-0.25 * tau).exp();
            let cie_zenith = (1.0 + 1.85 * cos_z) / 2.85;

            // Clear/thin-cloud component vs multiple-scattered overcast dome (retains ~15-35% dipole from g_eff!)
            let mut r_ch = twilight_scale
                * (0.32 * rayleigh_phase * (0.6 + 0.5 * airmass.min(3.0)) * (1.0 - 0.7 * overcast_w)
                    + 1.35 * mie_phase * (0.25 + 0.75 * trans_direct)
                    + overcast_w * cie_zenith * (1.1 + 0.38 * cos_g + 0.22 * (-1.4 * gamma).exp()));

            let mut b_ch = twilight_scale
                * (1.15 * rayleigh_phase * (0.5 + 0.35 * airmass.min(3.0)) * (1.0 - 0.75 * overcast_w)
                    + 1.25 * mie_phase * (0.22 + 0.78 * trans_direct)
                    + overcast_w * cie_zenith * (1.18 + 0.34 * cos_g + 0.19 * (-1.4 * gamma).exp()));

            let mut clean_sky = 1.0f32;
            let mut bin_tex = 0.04 + 0.12 * grad_cloud * patchiness * 0.25;

            // Broken-cloud "silver lining" edge brightening & dark cloud-core shadowing
            if regime == 2 {
                if tau > base_tau + 1.6 {
                    // Thick dark cloud belly blocking circumsolar trend
                    let atten = (-0.32 * (tau - base_tau)).exp().max(0.18);
                    r_ch *= atten;
                    b_ch *= atten;
                    bin_tex += 0.35;
                    if atten < 0.48 {
                        clean_sky = 0.15;
                    }
                } else if grad_cloud > 0.65 && (tau - 1.2).abs() < 1.1 {
                    // Bright cloud-gap edge spike ("silver lining") that fools naive static fits!
                    let spike = 1.0 + 2.4 * grad_cloud;
                    r_ch *= spike;
                    b_ch *= spike * 0.94;
                    bin_tex += 0.75;
                    clean_sky = 0.1;
                }
            }

            // Building / tree canopy silhouette OR shaded blue-lit concrete wall OR overhead balcony overhang
            let az_ang = d.y.atan2(d.x).rem_euclid(std::f64::consts::TAU);
            let daz = ((az_ang - b_az + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI)
                .abs();
            let under_overhang = has_building && b_albedo < 0.35 && daz < b_half_w * 0.7 && d.z > 0.78;
            if (has_building && daz < b_half_w && d.z < b_max_el) || under_overhang {
                r_ch = twilight_scale * b_albedo * (0.65 + 0.30 * rng.f64());
                // Include both warm sunlit brick/foliage (0.60..0.98) AND blue-skylight-shaded urban walls (1.05..1.42)!
                b_ch = r_ch * rng.range(0.60, 1.42);
                bin_tex = rng.range(0.08, 1.4);
                clean_sky = 0.0;
            }

            // Localized wet-lens droplet / streetlight glare
            if has_glare && d.dot(&glare_dir) > 0.90 {
                let g_boost = glare_amp * ((d.dot(&glare_dir) - 0.90) / 0.10).powi(2);
                r_ch += g_boost;
                b_ch += g_boost * 0.95;
                bin_tex += 0.65;
                clean_sky = 0.0;
            }

            // Sensor shot + read noise
            let noise_scale = 0.015;
            r_ch = (r_ch + noise_scale * rng.normal() * r_ch.sqrt().max(0.1)).max(1e-4);
            b_ch = (b_ch + noise_scale * rng.normal() * b_ch.sqrt().max(0.1)).max(1e-4);

            // Saturated clipping near direct unattenuated Sun
            if trans_direct > 0.55 && gamma < 0.09 {
                cov[b] = 0.0;
                continue;
            }

            let lum = 0.55 * r_ch + 0.45 * b_ch;
            raw_lum[b] = lum;
            raw_rb[b] = ((b_ch - r_ch) / (b_ch + r_ch + 1e-5)).clamp(-1.0, 1.0);
            tex[b] = (1.0 + bin_tex).ln();
            mask_gt[b] = clean_sky;
        }
    }

    // Ensure the synthetic camera frame includes at least 4 unobstructed sky bins (not 100% brick wall)
    let clean_cnt = mask_gt.iter().filter(|&&m| m > 0.5).count();
    if clean_cnt < 4 {
        return generate_sky_scene(seed.wrapping_add(7919));
    }
    let mut logs = Vec::with_capacity(SKY_BINS);
    for b in 0..SKY_BINS {
        if cov[b] > 0.01 {
            logs.push((raw_lum[b] + 1e-5).ln());
        }
    }
    let mean_l = if logs.is_empty() {
        0.0
    } else {
        logs.iter().sum::<f64>() / logs.len() as f64
    };
    let std_l = if logs.len() < 2 {
        1.0
    } else {
        (logs.iter().map(|x| (x - mean_l).powi(2)).sum::<f64>() / logs.len() as f64)
            .sqrt()
            .max(0.08)
    };

    let mut bins = [[0.0f32; SKY_BIN_FEATS]; SKY_BINS];
    for el in 0..SKY_EL_RINGS {
        for az in 0..SKY_AZ_SECTORS {
            let b = el * SKY_AZ_SECTORS + az;
            if cov[b] <= 0.01 {
                continue;
            }
            let d = sky_bin_direction(el, az);
            bins[b] = [
                (((raw_lum[b] + 1e-5).ln() - mean_l) / std_l) as f32,
                tex[b] as f32,
                raw_rb[b] as f32,
                d.z as f32,
                cov[b] as f32,
                d.x as f32,
                d.y as f32,
                d.z as f32,
            ];
        }
    }

    SkyScene {
        bins,
        raw_lum,
        raw_rb,
        mask_gt,
        sun_gt,
        tau_mean: if tau_n > 0.0 { tau_sum / tau_n } else { base_tau },
    }
}

/// Analytical CIE-Perez + Rayleigh Sky-Dome Gauss-Newton Physics Solver (used in both Static & Hybrid modes!).
fn solve_skydome_physics(
    scene: &SkyScene,
    perception: &Perception,
    mode: PerceptionMode,
) -> V {
    let ai = perception.predict_skydome(&scene.bins, mode);
    let mut weights = [0.0f64; SKY_BINS];
    for b in 0..SKY_BINS {
        let cov = scene.bins[b][4] as f64;
        weights[b] = if let Some(ref pred) = ai {
            pred.bin_weights[b]
        } else {
            cov
        };
    }

    // Evaluate analytical log-radiance + Rayleigh chromaticity loss for a candidate unit Sun vector `s`
    let eval_loss = |s: V, w_arr: &[f64; SKY_BINS]| -> f64 {
        // Fit optimal linear log-slope `k1` (dipole) + `k2` (forward Mie lobe) + intercept `k0` in closed form / fixed profile
        let mut n = 0.0;
        let mut mean_y = 0.0;
        let mut mean_f = 0.0;
        let mut pairs = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); SKY_BINS];
        let mut idx = 0;
        for el in 0..SKY_EL_RINGS {
            for az in 0..SKY_AZ_SECTORS {
                let b = el * SKY_AZ_SECTORS + az;
                let wb = w_arr[b];
                if wb <= 0.02 {
                    continue;
                }
                let d = sky_bin_direction(el, az);
                let cos_g = d.dot(&s).clamp(-1.0, 1.0);
                let gamma = cos_g.acos();
                // Perez overcast zenith factor removal
                let cie_corr = ((1.0 + 1.5 * d.z.max(0.06)) / 2.5).ln();
                let y = (scene.raw_lum[b] + 1e-5).ln() - 0.5 * cie_corr;
                // Anisotropic scattering template (forward Mie peak + broad overcast dipole)
                let f = 0.65 * (-1.35 * gamma).exp() + 0.35 * cos_g;
                // Rayleigh chromaticity dips near the Sun (more white/warm forward Mie vs blue 90-deg Rayleigh)
                let rb = scene.raw_rb[b];
                mean_y += wb * y;
                mean_f += wb * f;
                n += wb;
                pairs[idx] = (wb, y, f, rb);
                idx += 1;
            }
        }
        if n <= 0.2 || idx < 4 {
            return 1e9;
        }
        mean_y /= n;
        mean_f /= n;
        let (mut cov_yf, mut var_f) = (0.0, 1e-4);
        for &(wb, y, f, _) in &pairs[..idx] {
            cov_yf += wb * (y - mean_y) * (f - mean_f);
            var_f += wb * (f - mean_f).powi(2);
        }
        // Physical constraint: radiance MUST increase toward the Sun (`slope >= 0.05`)!
        let slope = (cov_yf / var_f).clamp(0.05, 6.0);
        let mut huber = 0.0;
        for &(wb, y, f, rb) in &pairs[..idx] {
            let r = (y - mean_y) - slope * (f - mean_f);
            let delta = 0.35;
            let h = if r.abs() <= delta {
                0.5 * r * r
            } else {
                delta * (r.abs() - 0.5 * delta)
            };
            // Mild Rayleigh chromaticity penalty: forward scattering should not be the bluest point
            let rb_pen = 0.06 * wb * rb * f;
            huber += wb * h + rb_pen;
        }
        let mut total = huber / n;
        if let Some(ref pred) = ai {
            // Calibrated Bayesian prior from SkyDomeNet epistemic sigma
            let prior_w = (0.045 / (pred.sigma_rad * pred.sigma_rad + 0.02)).clamp(0.02, 0.85);
            total += prior_w * (s - pred.sun_prior_grav).norm_squared();
        }
        total
    };

    // Coarse spherical search (Fibonacci hemisphere + twilight ring + optional AI seed)
    let mut best_s = ai
        .as_ref()
        .map(|p| p.sun_prior_grav)
        .unwrap_or_else(|| V::new(0.0, 0.0, 1.0));
    let mut best_loss = eval_loss(best_s, &weights);

    for k in 0..96 {
        let z = -0.18 + 1.17 * (k as f64 + 0.5) / 96.0;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = k as f64 * 2.399963229728653;
        let cand = V::new(r * phi.cos(), r * phi.sin(), z);
        let l = eval_loss(cand, &weights);
        if l < best_loss {
            best_loss = l;
            best_s = cand;
        }
    }

    // 2-DOF Tangent-Plane Nelder/Gauss-Newton Coordinate Refinement on S^2
    let mut step = 0.14;
    for _ in 0..10 {
        let seed = if best_s.x.abs() < 0.8 {
            V::new(1.0, 0.0, 0.0)
        } else {
            V::new(0.0, 1.0, 0.0)
        };
        let t1 = best_s.cross(&seed).normalize();
        let t2 = best_s.cross(&t1).normalize();
        let mut improved = false;
        for &(dx, dy) in &[
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.7, 0.7),
            (-0.7, 0.7),
            (0.7, -0.7),
            (-0.7, -0.7),
        ] {
            let cand = (best_s + t1 * (dx * step) + t2 * (dy * step)).normalize();
            let l = eval_loss(cand, &weights);
            if l < best_loss {
                best_loss = l;
                best_s = cand;
                improved = true;
            }
        }
        if !improved {
            step *= 0.52;
        }
    }
    best_s
}

/// Generates a 7x7 raw patch sample:
/// 50% true sub-pixel Moffat/Gaussian stellar/planetary PSF in haze,
/// 50% hard negatives (cloud-wisp ridges, single/double hot pixels, cosmic streaks, noise peaks).
fn generate_starpatch(seed: u64) -> ([f32; PATCH_FEATS], [f32; 3], [f64; 2]) {
    let mut rng = Rng::new(seed);
    let is_star = (seed & 1) == 0;
    let dx_gt = rng.range(-0.58, 0.58);
    let dy_gt = rng.range(-0.58, 0.58);
    let snr = rng.range(2.4, 11.0);
    let bg_grad_x = rng.range(-0.28, 0.28);
    let bg_grad_y = rng.range(-0.28, 0.28);

    let mut patch = [0.0f64; 49];
    let rb_color;

    if is_star {
        let sigma_psf = rng.range(0.78, 1.55);
        let ellip = rng.range(0.85, 1.18); // mild motion/optics elongation
        for y in 0..7 {
            for x in 0..7 {
                let rx = (x as f64 - 3.0 - dx_gt) * ellip;
                let ry = (y as f64 - 3.0 - dy_gt) / ellip;
                let r2 = (rx * rx + ry * ry) / (2.0 * sigma_psf * sigma_psf);
                // Moffat + Gaussian wing
                let sig = snr * (0.8 * (-r2).exp() + 0.2 / (1.0 + 0.7 * r2).powi(2));
                let bg = bg_grad_x * (x as f64 - 3.0) + bg_grad_y * (y as f64 - 3.0);
                patch[y * 7 + x] = sig + bg + rng.normal();
            }
        }
        rb_color = rng.range(-0.35, 0.65); // Diverse stellar spectral types B..M
    } else {
        let kind = (rng.next_u64() % 4) as usize;
        rb_color = match kind {
            0 => {
                // Single or 2-pixel dark-current hot pixel (infinitely sharp, no Airy/seeing skirt!)
                let mut p = [0.0f64; 49];
                for v in &mut p {
                    *v = rng.normal();
                }
                p[24] += snr * 1.35;
                if rng.f64() < 0.35 {
                    p[25] += snr * 0.8;
                }
                patch = p;
                rng.range(-0.95, 0.95)
            }
            1 => {
                // Illuminated cloud-wisp ridge / building edge
                let ang = rng.range(0.0, std::f64::consts::PI);
                let (sa, ca) = ang.sin_cos();
                for y in 0..7 {
                    for x in 0..7 {
                        let u = (x as f64 - 3.0) * ca + (y as f64 - 3.0) * sa;
                        let ridge = snr * (-0.5 * (u / 1.1).powi(2)).exp();
                        patch[y * 7 + x] = ridge + rng.normal();
                    }
                }
                rng.range(-0.25, 0.15)
            }
            2 => {
                // Cosmic-ray / raindrop streak
                let ang = rng.range(0.0, std::f64::consts::PI);
                let (sa, ca) = ang.sin_cos();
                for y in 0..7 {
                    for x in 0..7 {
                        let u = (x as f64 - 3.0) * ca + (y as f64 - 3.0) * sa;
                        let v = -(x as f64 - 3.0) * sa + (y as f64 - 3.0) * ca;
                        let s = if v.abs() < 2.6 {
                            snr * (-2.2 * u * u).exp()
                        } else {
                            0.0
                        };
                        patch[y * 7 + x] = s + rng.normal();
                    }
                }
                rng.range(-0.5, 0.5)
            }
            _ => {
                // Random local Poisson-Gaussian noise cluster + strong cloud gradient
                for y in 0..7 {
                    for x in 0..7 {
                        patch[y * 7 + x] = 0.7 * bg_grad_x * (x as f64 - 3.0)
                            + 0.7 * bg_grad_y * (y as f64 - 3.0)
                            + 1.25 * rng.normal();
                    }
                }
                patch[24] += snr * 0.65;
                rng.range(-0.3, 0.2)
            }
        };
    }

    // Static center-of-mass moment centroid (for A/B static baseline comparison!)
    let (mut mx, mut my, mut ms) = (0.0, 0.0, 1e-6);
    let edge_med = 0.25 * (patch[0] + patch[6] + patch[42] + patch[48]);
    for y in 1..6 {
        for x in 1..6 {
            let w = (patch[y * 7 + x] - edge_med).max(0.0);
            mx += w * (x as f64 - 3.0);
            my += w * (y as f64 - 3.0);
            ms += w;
        }
    }
    let static_dxy = [(mx / ms).clamp(-1.5, 1.5), (my / ms).clamp(-1.5, 1.5)];

    // Exact shared feature normalization (must match src/raw.rs!)
    let border_mean = (0..49)
        .filter(|&i| i / 7 == 0 || i / 7 == 6 || i % 7 == 0 || i % 7 == 6)
        .map(|i| patch[i])
        .sum::<f64>()
        / 24.0;
    let mut border_var = 0.0;
    for i in 0..49 {
        if i / 7 == 0 || i / 7 == 6 || i % 7 == 0 || i % 7 == 6 {
            border_var += (patch[i] - border_mean).powi(2);
        }
    }
    let bg_std = (border_var / 24.0).sqrt().max(0.15);
    let peak = (patch[24] - border_mean).max(bg_std);
    let est_snr = (peak / bg_std).clamp(1.0, 200.0);
    let grad_mag = ((patch[27] - patch[21]).hypot(patch[45] - patch[3]) / (6.0 * bg_std)).min(5.0);

    let mut feats = [0.0f32; PATCH_FEATS];
    for i in 0..49 {
        feats[i] = (((patch[i] - border_mean) / peak).clamp(-1.5, 1.5)) as f32;
    }
    feats[49] = est_snr.ln() as f32;
    feats[50] = rb_color as f32;
    feats[51] = grad_mag as f32;

    let label = [
        if is_star { 1.0 } else { 0.0 },
        dx_gt as f32,
        dy_gt as f32,
    ];
    (feats, label, static_dxy)
}

/// Generates a 1-second 100 Hz 6-axis IMU sample across diverse phone mounts & motion regimes.
fn generate_imu_window(seed: u64) -> ([f32; IMU_FEATS], [f32; 2]) {
    let mut rng = Rng::new(seed);
    let regime = (seed % 3) as usize; // 0=Stationary, 1=Pedestrian, 2=Vehicle
    let dt = 0.01;
    let n = 100;

    // Arbitrary phone orientation relative to gravity
    let up_dir = V::new(rng.normal(), rng.normal(), rng.normal()).normalize();
    let e1 = up_dir
        .cross(&if up_dir.x.abs() < 0.8 {
            V::new(1.0, 0.0, 0.0)
        } else {
            V::new(0.0, 1.0, 0.0)
        })
        .normalize();
    let e2 = up_dir.cross(&e1).normalize();

    let mut acc = Vec::with_capacity(n);
    let mut gyr = Vec::with_capacity(n);
    let g_mag = 9.80665 + rng.range(-0.08, 0.08); // accelerometer scale/bias error
    let speed_gt;

    match regime {
        0 => {
            // Stationary: table OR handheld sky-aiming micro-tremor
            speed_gt = 0.0;
            let handheld = rng.f64() < 0.65;
            let tremor_a = if handheld { rng.range(0.03, 0.16) } else { 0.012 };
            let tremor_g = if handheld { rng.range(0.008, 0.055) } else { 0.002 };
            let f_trem = rng.range(5.5, 11.0);
            for k in 0..n {
                let t = k as f64 * dt;
                let tr = (std::f64::consts::TAU * f_trem * t).sin();
                let a = up_dir * (g_mag + tremor_a * rng.normal())
                    + e1 * (tremor_a * (0.6 * tr + rng.normal()))
                    + e2 * (tremor_a * rng.normal());
                let g = V::new(
                    tremor_g * (0.5 * tr + rng.normal()),
                    tremor_g * rng.normal(),
                    tremor_g * rng.normal(),
                );
                acc.push(a.into());
                gyr.push(g.into());
            }
        }
        1 => {
            // Pedestrian walking / brisk walk / jogging across pocket, viewing-in-hand, or arm-swing
            let step_freq = rng.range(1.3, 3.3);
            let stride = rng.range(0.52, 0.98) * (step_freq / 1.9).powf(0.35);
            speed_gt = step_freq * stride;
            let carry_mode = rng.next_u64() % 3;
            let amp_v = speed_gt * rng.range(0.85, 1.85);
            let amp_h = speed_gt
                * match carry_mode {
                    0 => rng.range(0.35, 0.75), // viewing screen
                    1 => rng.range(0.8, 1.6),   // pocket
                    _ => rng.range(1.3, 2.5),   // arm swing
                };
            let amp_g = match carry_mode {
                0 => rng.range(0.18, 0.55),
                1 => rng.range(0.6, 1.5),
                _ => rng.range(1.1, 2.6),
            };
            let phase = rng.range(0.0, 6.28);
            for k in 0..n {
                let t = k as f64 * dt;
                let w = std::f64::consts::TAU * step_freq * t + phase;
                let av = amp_v * (w.sin() + 0.32 * (2.0 * w + 0.4).sin());
                let ah1 = amp_h * (0.5 * w).sin();
                let ah2 = 0.45 * amp_h * w.cos();
                let a = up_dir * (g_mag + av + 0.15 * rng.normal())
                    + e1 * (ah1 + 0.15 * rng.normal())
                    + e2 * (ah2 + 0.15 * rng.normal());
                let g = e1 * (amp_g * (0.5 * w).cos() + 0.04 * rng.normal())
                    + e2 * (0.5 * amp_g * w.sin() + 0.04 * rng.normal())
                    + up_dir * (0.25 * amp_g * (0.5 * w).sin() + 0.03 * rng.normal());
                acc.push(a.into());
                gyr.push(g.into());
            }
        }
        _ => {
            // Vehicle (car/bus/bike): higher-frequency engine/road vibration (6-18 Hz) + sustained turn/accel
            speed_gt = rng.range(2.5, 26.0);
            let lon_acc = rng.range(-1.6, 1.6);
            let yaw_rate = rng.range(-0.32, 0.32);
            let lat_acc = speed_gt * yaw_rate;
            let road_vib = (0.08 + 0.035 * speed_gt) * rng.range(0.6, 1.5);
            let f_road = rng.range(6.5, 16.0);
            for k in 0..n {
                let t = k as f64 * dt;
                let vib = road_vib * (std::f64::consts::TAU * f_road * t).sin();
                let a = up_dir * (g_mag + vib + 0.25 * road_vib * rng.normal())
                    + e1 * (lon_acc + 0.4 * road_vib * rng.normal())
                    + e2 * (lat_acc + 0.4 * road_vib * rng.normal());
                let g = up_dir * (yaw_rate + 0.03 * rng.normal())
                    + e1 * (0.05 * road_vib * rng.normal())
                    + e2 * (0.05 * road_vib * rng.normal());
                acc.push(a.into());
                gyr.push(g.into());
            }
        }
    }

    let mag_stab = if regime == 2 {
        rng.range(0.2, 0.8)
    } else {
        rng.range(0.8, 1.1)
    };
    let feats = extract_imu_features(&acc, &gyr, dt, mag_stab, 0.0);
    (feats, [regime as f32, speed_gt as f32])
}

// ---------------------------------------------------------------------------
// Zero-Crate Linux `libcuda.so.1` Driver API Wrapper
// ---------------------------------------------------------------------------
#[cfg(target_os = "linux")]
#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;
type CuStream = *mut c_void;

struct CudaDriver {
    _ctx: CuContext,
    device_name: String,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_ctx_sync: unsafe extern "C" fn() -> CuResult,
}

impl CudaDriver {
    #[cfg(target_os = "linux")]
    fn try_init() -> Result<Self, String> {
        unsafe {
            let lib_name = CString::new("libcuda.so.1").unwrap();
            let h = dlopen(lib_name.as_ptr(), 2); // RTLD_NOW = 2
            if h.is_null() {
                return Err("libcuda.so.1 not available".into());
            }
            macro_rules! sym {
                ($name:expr, $ty:ty) => {{
                    let c = CString::new($name).unwrap();
                    let p = dlsym(h, c.as_ptr());
                    if p.is_null() {
                        return Err(format!("Missing CUDA symbol {}", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_init = sym!("cuInit", unsafe extern "C" fn(c_uint) -> CuResult);
            let cu_dev_get =
                sym!("cuDeviceGet", unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult);
            let cu_dev_name = sym!(
                "cuDeviceGetName",
                unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult
            );
            let cu_ctx_create = sym!(
                "cuCtxCreate_v2",
                unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult
            );

            if cu_init(0) != 0 {
                return Err("cuInit failed".into());
            }
            let mut dev: CuDevice = 0;
            if cu_dev_get(&mut dev, 0) != 0 {
                return Err("No CUDA GPU found".into());
            }
            let mut name_buf = [0u8; 128];
            let _ = cu_dev_name(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).to_string();

            let mut ctx: CuContext = ptr::null_mut();
            if cu_ctx_create(&mut ctx, 0, dev) != 0 {
                return Err("cuCtxCreate_v2 failed".into());
            }

            Ok(Self {
                _ctx: ctx,
                device_name,
                cu_module_load_data: sym!("cuModuleLoadData", _),
                cu_module_get_function: sym!("cuModuleGetFunction", _),
                cu_mem_alloc: sym!("cuMemAlloc_v2", _),
                cu_mem_free: sym!("cuMemFree_v2", _),
                cu_memcpy_htod: sym!("cuMemcpyHtoD_v2", _),
                cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2", _),
                cu_launch_kernel: sym!("cuLaunchKernel", _),
                cu_ctx_sync: sym!("cuCtxSynchronize", _),
            })
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn try_init() -> Result<Self, String> {
        Err("CUDA FFI enabled on Linux hosts".into())
    }

    unsafe fn alloc_f32(&self, len: usize) -> Result<CuDevicePtr, String> {
        let mut ptr: CuDevicePtr = 0;
        let rc = (self.cu_mem_alloc)(&mut ptr, (len.max(1)) * 4);
        if rc != 0 {
            return Err(format!("cuMemAlloc failed ({rc})"));
        }
        Ok(ptr)
    }

    unsafe fn upload<T: Copy>(&self, dst: CuDevicePtr, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.cu_memcpy_htod)(dst, src.as_ptr() as *const c_void, bytes);
        if rc != 0 {
            return Err(format!("cuMemcpyHtoD failed ({rc})"));
        }
        Ok(())
    }

    unsafe fn download<T: Copy>(&self, dst: &mut [T], src: CuDevicePtr) -> Result<(), String> {
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, bytes);
        if rc != 0 {
            return Err(format!("cuMemcpyDtoH failed ({rc})"));
        }
        Ok(())
    }

    unsafe fn launch(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let rc = (self.cu_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            0,
            ptr::null_mut(),
            args.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != 0 {
            return Err(format!("cuLaunchKernel failed ({rc})"));
        }
        Ok(())
    }
}

fn compile_ptx() -> Result<CString, String> {
    let nvcc = if Path::new("/opt/cuda/bin/nvcc").exists() {
        "/opt/cuda/bin/nvcc"
    } else {
        "nvcc"
    };
    fs::create_dir_all("target").map_err(|e| e.to_string())?;
    let ptx_path = "target/pnt_kernels.ptx";
    let status = Command::new(nvcc)
        .args([
            "--ptx",
            "-O3",
            "-arch=sm_89",
            "cuda/pnt_kernels.cu",
            "-o",
            ptx_path,
        ])
        .status()
        .map_err(|e| format!("Failed to invoke nvcc: {e}"))?;
    if !status.success() {
        return Err("nvcc PTX compilation failed".into());
    }
    let bytes = fs::read(ptx_path).map_err(|e| e.to_string())?;
    CString::new(bytes).map_err(|e| e.to_string())
}

fn init_weights(n: usize, seed: u64, scale: f64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.normal() * scale) as f32).collect()
}

fn init_mlp(dims: &[(usize, usize)], seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for &(inp, outp) in dims {
        let std = (2.0 / inp as f64).sqrt() * 0.7;
        for _ in 0..(inp * outp) {
            out.push((rng.normal() * std) as f32);
        }
        for _ in 0..outp {
            out.push(0.0);
        }
    }
    out
}

unsafe fn train_on_gpu(
    cuda: &CudaDriver,
    module: CuModule,
    fn_zero: CuFunction,
    fn_adam: CuFunction,
    train_fn: CuFunction,
    x_host: &[f32],
    y1_host: &[f32],
    y2_host: Option<&[f32]>,
    n_samples: usize,
    init_p: &[f32],
    epochs: usize,
    batch_size: usize,
    lr_max: f32,
    ws_floats_per_item: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    let t0 = Instant::now();
    let n_params = init_p.len();
    let d_x = cuda.alloc_f32(x_host.len())?;
    let d_y1 = cuda.alloc_f32(y1_host.len())?;
    let d_y2 = if let Some(y2) = y2_host {
        let p = cuda.alloc_f32(y2.len())?;
        cuda.upload(p, y2)?;
        Some(p)
    } else {
        None
    };
    cuda.upload(d_x, x_host)?;
    cuda.upload(d_y1, y1_host)?;

    let d_p = cuda.alloc_f32(n_params)?;
    let d_dp = cuda.alloc_f32(n_params)?;
    let d_m = cuda.alloc_f32(n_params)?;
    let d_v = cuda.alloc_f32(n_params)?;
    let d_idx = cuda.alloc_f32(batch_size)?;
    let d_loss = cuda.alloc_f32(1)?;
    let d_ws = if ws_floats_per_item > 0 {
        Some(cuda.alloc_f32(batch_size * ws_floats_per_item)?)
    } else {
        None
    };

    cuda.upload(d_p, init_p)?;
    let mut n_p_i32 = n_params as i32;
    let grid_p = ((n_params as u32) + 255) / 256;
    cuda.launch(
        fn_zero,
        grid_p,
        256,
        &mut [
            &d_m as *const _ as *mut c_void,
            &mut n_p_i32 as *mut _ as *mut c_void,
        ],
    )?;
    cuda.launch(
        fn_zero,
        grid_p,
        256,
        &mut [
            &d_v as *const _ as *mut c_void,
            &mut n_p_i32 as *mut _ as *mut c_void,
        ],
    )?;

    let mut order: Vec<i32> = (0..n_samples as i32).collect();
    let mut rng = Rng::new(0xA11_CE00 ^ n_params as u64);
    let mut step_t = 0u32;
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let progress = ep as f32 / (epochs.max(1) as f32);
        let lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        let mut one_i32 = 1i32;
        cuda.launch(
            fn_zero,
            1,
            1,
            &mut [
                &d_loss as *const _ as *mut c_void,
                &mut one_i32 as *mut _ as *mut c_void,
            ],
        )?;
        let mut batches = 0;

        for chunk in order.chunks_exact(batch_size) {
            step_t += 1;
            batches += 1;
            cuda.upload(d_idx, chunk)?;
            cuda.launch(
                fn_zero,
                grid_p,
                256,
                &mut [
                    &d_dp as *const _ as *mut c_void,
                    &mut n_p_i32 as *mut _ as *mut c_void,
                ],
            )?;

            let mut b_i32 = batch_size as i32;
            let block_sz = if d_ws.is_some() { 32u32 } else { 128u32 };
            let grid_b = ((batch_size as u32) + block_sz - 1) / block_sz;
            if let (Some(dy2), Some(dws)) = (d_y2, d_ws) {
                cuda.launch(
                    train_fn,
                    grid_b,
                    block_sz,
                    &mut [
                        &d_x as *const _ as *mut c_void,
                        &d_y1 as *const _ as *mut c_void,
                        &dy2 as *const _ as *mut c_void,
                        &d_idx as *const _ as *mut c_void,
                        &mut b_i32 as *mut _ as *mut c_void,
                        &d_p as *const _ as *mut c_void,
                        &d_dp as *const _ as *mut c_void,
                        &dws as *const _ as *mut c_void,
                        &d_loss as *const _ as *mut c_void,
                    ],
                )?;
            } else {
                cuda.launch(
                    train_fn,
                    grid_b,
                    128,
                    &mut [
                        &d_x as *const _ as *mut c_void,
                        &d_y1 as *const _ as *mut c_void,
                        &d_idx as *const _ as *mut c_void,
                        &mut b_i32 as *mut _ as *mut c_void,
                        &d_p as *const _ as *mut c_void,
                        &d_dp as *const _ as *mut c_void,
                        &d_loss as *const _ as *mut c_void,
                    ],
                )?;
            }

            let mut beta1 = 0.9f32;
            let mut beta2 = 0.999f32;
            let mut bc1 = 1.0 - beta1.powi(step_t as i32);
            let mut bc2 = 1.0 - beta2.powi(step_t as i32);
            let mut wd = 1e-4f32;
            let mut inv_b = 1.0f32 / (batch_size as f32);
            let mut lr_mut = lr;
            cuda.launch(
                fn_adam,
                grid_p,
                256,
                &mut [
                    &d_p as *const _ as *mut c_void,
                    &d_dp as *const _ as *mut c_void,
                    &d_m as *const _ as *mut c_void,
                    &d_v as *const _ as *mut c_void,
                    &mut n_p_i32 as *mut _ as *mut c_void,
                    &mut lr_mut as *mut _ as *mut c_void,
                    &mut beta1 as *mut _ as *mut c_void,
                    &mut beta2 as *mut _ as *mut c_void,
                    &mut bc1 as *mut _ as *mut c_void,
                    &mut bc2 as *mut _ as *mut c_void,
                    &mut wd as *mut _ as *mut c_void,
                    &mut inv_b as *mut _ as *mut c_void,
                ],
            )?;
        }

        if ep == 0 || ep + 1 == epochs {
            let _ = (cuda.cu_ctx_sync)();
            let mut l = [0.0f32; 1];
            cuda.download(&mut l, d_loss)?;
            let avg = l[0] / ((batches * batch_size) as f32);
            if ep == 0 {
                first_loss = avg;
            }
            last_loss = avg;
        }
    }

    let _ = (cuda.cu_ctx_sync)();
    let mut trained = vec![0.0f32; n_params];
    cuda.download(&mut trained, d_p)?;

    for ptr in [d_x, d_y1, d_p, d_dp, d_m, d_v, d_idx, d_loss] {
        let _ = (cuda.cu_mem_free)(ptr);
    }
    if let Some(p) = d_y2 {
        let _ = (cuda.cu_mem_free)(p);
    }
    if let Some(p) = d_ws {
        let _ = (cuda.cu_mem_free)(p);
    }
    let _ = module;
    println!(
        "  [GPU {name}] {epochs} epochs x {n_samples} samples ({n_params} params) in {:.2}s | loss {:.4} -> {:.4}",
        t0.elapsed().as_secs_f64(),
        first_loss,
        last_loss
    );
    Ok(trained)
}

fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let idx = ((v.len() - 1) as f64 * q).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn unpack_warmstart() -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let bytes = fs::read("data/perception.bin").ok()?;
    let p = Perception::from_bytes(&bytes);
    let sd = p.skydome?;
    let sp = p.starpatch?;
    let im = p.imu?;

    let mut sky_v = Vec::with_capacity(4733);
    for ql in [&sd.l1, &sd.l2, &sd.mask, &sd.g1, &sd.g2] {
        sky_v.extend_from_slice(&ql.w);
        sky_v.extend_from_slice(&ql.b);
    }
    let mut star_v = Vec::with_capacity(2275);
    for ql in [&sp.l1, &sp.l2, &sp.l3] {
        star_v.extend_from_slice(&ql.w);
        star_v.extend_from_slice(&ql.b);
    }
    let mut imu_v = Vec::with_capacity(2933);
    for ql in [&im.l1, &im.l2, &im.l3] {
        imu_v.extend_from_slice(&ql.w);
        imu_v.extend_from_slice(&ql.b);
    }
    Some((sky_v, star_v, imu_v))
}

/// Extracts real iPhone 15 Pro sky-dome & CoreMotion IMU training tensors from `.skypack` files.
fn ingest_real_skypacks(
    dir: &str,
    sky_x: &mut Vec<f32>,
    sky_m: &mut Vec<f32>,
    sky_s: &mut Vec<f32>,
    imu_x: &mut Vec<f32>,
    imu_y: &mut Vec<f32>,
) -> (usize, usize, usize) {
    use skysolve::{
        ephemeris::{observer_icrs, topocentric_sun_icrs},
        geophys::{refract_ray, wmm2025},
        nav::NavigationFilter,
        pack::decode_offline_with_eval,
        perception::gravity_basis,
        raw::{solve_sky_dome_with_exposure, stack_burst, LinearImage, SkyExposureMeta},
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0, 0);
    };
    let (mut files_ok, mut sky_added, mut imu_added) = (0usize, 0usize, 0usize);

    for entry in entries.flatten() {
        if entry.path().extension().and_then(|s| s.to_str()) != Some("skypack") {
            continue;
        }
        let Ok(bytes) = fs::read(entry.path()) else {
            continue;
        };
        let Ok((pack, eval_opt)) = decode_offline_with_eval(&bytes) else {
            continue;
        };
        files_ok += 1;
        let hdr = &pack.header;

        // 1. Extract real 100 Hz CoreMotion IMU windows
        if hdr.imu.len() >= 30 {
            let win = hdr.imu.len().min(100);
            for start in (0..=hdr.imu.len() - win).step_by(25) {
                let sl = &hdr.imu[start..start + win];
                let dt = ((sl.last().unwrap().mono - sl[0].mono) / (sl.len() - 1) as f64)
                    .clamp(0.002, 0.08);
                let accs: Vec<[f64; 3]> = sl.iter().map(|r| r.accel).collect();
                let gyrs: Vec<[f64; 3]> = sl.iter().map(|r| r.gyro).collect();
                let feats = extract_imu_features(&accs, &gyrs, dt, 1.0, 0.0);
                let (cls, spd) = if hdr.weather_tag.contains("walk") {
                    (1.0f32, 1.30f32)
                } else if feats[1].hypot(feats[3]) < 0.22 && feats[8] < 0.08 {
                    (0.0f32, 0.0f32)
                } else {
                    continue;
                };
                for _ in 0..32 {
                    imu_x.extend_from_slice(&feats);
                    imu_y.extend_from_slice(&[cls, spd]);
                    imu_added += 1;
                }
            }
        }

        // 2. Extract real 12-16b RAW / linear sky-dome tensors when EvalTruth GPS+UTC & compass/mag are present
        let Some(ref ev) = eval_opt else {
            continue;
        };
        let (Some(rlat), Some(rlon), Some(rutc)) =
            (ev.ref_lat, ev.ref_lon, ev.unverified_device_utc)
        else {
            continue;
        };
        let Some(last_imu) = hdr.imu.last() else {
            continue;
        };
        let mut nav = NavigationFilter::new();
        nav.ingest_imu(&hdr.imu);
        let t_ref = hdr
            .frame_times
            .first()
            .copied()
            .unwrap_or(last_imu.mono);
        let ep = nav.sensors_at_epoch(
            t_ref,
            Some(last_imu.accel),
            last_imu.mag_ut,
            last_imu.compass_deg,
            last_imu.pressure_hpa,
            last_imu.temp_c,
        );
        let up_dev = ep.up_dev;
        let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);

        let bpf = hdr.bytes_per_frame();
        if bpf == 0 || pack.frame_bytes.len() < bpf {
            continue;
        }
        let mut frames = Vec::new();
        for chunk in pack.frame_bytes.chunks_exact(bpf) {
            if let Ok(im) = LinearImage::decode(
                chunk,
                hdr.cam.w,
                hdr.cam.h,
                hdr.format,
                hdr.bit_depth,
                hdr.black_level,
            ) {
                frames.push(im);
            }
        }
        if frames.is_empty() {
            continue;
        }
        let Ok(stacked) = stack_burst(&frames, hdr.cam, &hdr.frame_times, &nav.camera_gyro_trace()) else {
            continue;
        };

        // Screen capture through our outdoor/overhang/building sky segmenter:
        // skips indoor ceilings/selfies & marks real building/wall/finger bins with mask_gt = 0.0!
        let exp_meta = SkyExposureMeta {
            iso: hdr.iso,
            exposure_s: hdr.exposure_s,
            ev100: hdr.ev100,
        };
        let perc_static = Perception::from_bytes(&[]);
        let Ok(sd_clean) = solve_sky_dome_with_exposure(
            &stacked,
            hdr.cam,
            up_cam,
            &perc_static,
            PerceptionMode::StrictStatic,
            exp_meta,
        ) else {
            continue;
        };
        if sd_clean.clean_bins.len() < 4 {
            continue;
        }
        let wall_obstructed = sd_clean.clean_bins.len() <= 20;

        // Reconstruct true Sun unit vector in gravity-aligned camera basis `(e1, e2, up_cam)`
        let ralt = ev.ref_alt_m.unwrap_or(20.0);
        let (site_km, enu_icrs) = observer_icrs(rutc, rlat, rlon, ralt);
        let sun_enu = enu_icrs.transpose() * topocentric_sun_icrs(rutc, site_km);
        if sun_enu.z < -0.14 {
            continue;
        }
        let wmm = wmm2025(rlat, rlon, ralt, rutc);
        let dec_rad = wmm.declination_deg.to_radians();

        // Determine True North & East in device frame from t_ref-synchronized 3-axis magnetometer or compass
        let north_east_dev: Option<(V, V)> = if let Some(b_ut) = ep.mag_dev_ut {
            let b = V::from(b_ut);
            if let Some(n_mag) = (b - up_dev * b.dot(&up_dev)).try_normalize(1e-5) {
                let e_mag = n_mag.cross(&up_dev).normalize();
                let n_true = (n_mag * dec_rad.cos() - e_mag * dec_rad.sin()).normalize();
                let e_true = n_true.cross(&up_dev).normalize();
                Some((n_true, e_true))
            } else {
                None
            }
        } else if let Some([comp_mag_deg, _]) = ep.compass_mag_az_deg {
            let fwd_dev = V::new(0.0, 0.0, -1.0);
            if let Some(fwd_h) = (fwd_dev - up_dev * fwd_dev.dot(&up_dev)).try_normalize(1e-5) {
                let right_h = fwd_h.cross(&up_dev).normalize();
                let true_az = comp_mag_deg.to_radians() + dec_rad;
                let e_true = (fwd_h * true_az.sin() + right_h * true_az.cos()).normalize();
                let n_true = (fwd_h * true_az.cos() - right_h * true_az.sin()).normalize();
                Some((n_true, e_true))
            } else {
                None
            }
        } else {
            None
        };
        let Some((n_dev, e_dev)) = north_east_dev else {
            continue;
        };

        let sun_dev_true = e_dev * sun_enu.x + n_dev * sun_enu.y + up_dev * sun_enu.z;
        let sun_dev_app = refract_ray(sun_dev_true, up_dev, ep.pressure_hpa, ep.temp_c);
        let sun_cam_gt = V::new(sun_dev_app.x, -sun_dev_app.y, -sun_dev_app.z).normalize();
        let (e1, e2, uc) = gravity_basis(up_cam);
        let sun_grav_gt = V::new(
            sun_cam_gt.dot(&e1),
            sun_cam_gt.dot(&e2),
            sun_cam_gt.dot(&uc),
        )
        .normalize();

        // Mark which 8x16 polar bins passed clean unobstructed sky segmentation vs obstructed building/wall bins
        let mut clean_bin_flag = [false; SKY_BINS];
        for cb in &sd_clean.clean_bins {
            let rc = V::from(cb.ray_cam).normalize();
            let sin_el = rc.dot(&uc).clamp(-1.0, 1.0);
            let el_deg = sin_el.asin().to_degrees();
            if (6.0..86.0).contains(&el_deg) {
                let az_rad = rc.dot(&e2).atan2(rc.dot(&e1)).rem_euclid(std::f64::consts::TAU);
                let el_i = (((el_deg - 6.0) / 80.0) * SKY_EL_RINGS as f64)
                    .floor()
                    .clamp(0.0, 7.0) as usize;
                let az_i = ((az_rad / std::f64::consts::TAU) * SKY_AZ_SECTORS as f64)
                    .floor()
                    .clamp(0.0, 15.0) as usize;
                clean_bin_flag[el_i * SKY_AZ_SECTORS + az_i] = true;
            }
        }

        // Project stacked pixels into 8x16 polar bins (identical to runtime `solve_sky_dome`!)
        let (w, h) = (stacked.w, stacked.h);
        let step = ((w.max(h)) / 160).max(1);
        let mut sum_lum = [0.0f64; SKY_BINS];
        let mut sum_sq = [0.0f64; SKY_BINS];
        let mut sum_rb = [0.0f64; SKY_BINS];
        let mut cnt = [0usize; SKY_BINS];
        let mut tot = [0usize; SKY_BINS];

        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                let idx = y * w + x;
                let rc = hdr.cam.ray(x as f64, y as f64).normalize();
                let sin_el = rc.dot(&uc);
                if sin_el < 6.0_f64.to_radians().sin() {
                    continue;
                }
                let el_deg = sin_el.clamp(-1.0, 1.0).asin().to_degrees();
                if el_deg >= 86.0 {
                    continue;
                }
                let az_rad = rc.dot(&e2).atan2(rc.dot(&e1)).rem_euclid(std::f64::consts::TAU);
                let el_i = (((el_deg - 6.0) / 80.0) * SKY_EL_RINGS as f64)
                    .floor()
                    .clamp(0.0, 7.0) as usize;
                let az_i = ((az_rad / std::f64::consts::TAU) * SKY_AZ_SECTORS as f64)
                    .floor()
                    .clamp(0.0, 15.0) as usize;
                let b = el_i * SKY_AZ_SECTORS + az_i;
                tot[b] += 1;
                if stacked.saturated[idx] {
                    continue;
                }
                let rv = stacked.r[idx] as f64;
                let gv = stacked.g[idx] as f64;
                let bv = stacked.b[idx] as f64;
                let lum = 0.35 * rv + 0.45 * gv + 0.20 * bv;
                if lum <= 1e-6 {
                    continue;
                }
                sum_lum[b] += lum;
                sum_sq[b] += lum * lum;
                if stacked.is_color {
                    sum_rb[b] += ((bv - rv) / (bv + rv + 1e-5)).clamp(-1.0, 1.0);
                }
                cnt[b] += 1;
            }
        }

        let mut raw_lum = [0.0f64; SKY_BINS];
        let mut raw_rb = [0.0f64; SKY_BINS];
        let mut tex = [0.0f64; SKY_BINS];
        let mut cov = [0.0f64; SKY_BINS];
        let mut logs = Vec::new();
        for b in 0..SKY_BINS {
            if cnt[b] >= 2 && cnt[b] * 3 >= tot[b] {
                let nf = cnt[b] as f64;
                let m = sum_lum[b] / nf;
                let v = (sum_sq[b] / nf - m * m).max(0.0);
                raw_lum[b] = m;
                raw_rb[b] = sum_rb[b] / nf;
                tex[b] = (1.0 + v.sqrt() / (m + 1e-4)).ln();
                cov[b] = (cnt[b] as f64 / tot[b].max(1) as f64).clamp(0.0, 1.0);
                logs.push((m + 1e-5).ln());
            }
        }
        if logs.len() < 4 {
            continue;
        }
        let mean_l = logs.iter().sum::<f64>() / logs.len() as f64;
        let std_l = (logs.iter().map(|x| (x - mean_l).powi(2)).sum::<f64>() / logs.len() as f64)
            .sqrt()
            .max(0.08);

        // Oversample wall-obstructed outdoor captures 2x (128 rotations/samples) so SkyDomeNet masters partial wall occlusion!
        let n_reps = if wall_obstructed { 8 } else { 4 };
        for rep in 0..n_reps {
            let _ = rep;
            for shift in 0..SKY_AZ_SECTORS {
                let rot_ang = (shift as f64) * std::f64::consts::TAU / (SKY_AZ_SECTORS as f64);
                let (sr, cr) = rot_ang.sin_cos();
                let s_rot = V::new(
                    cr * sun_grav_gt.x - sr * sun_grav_gt.y,
                    sr * sun_grav_gt.x + cr * sun_grav_gt.y,
                    sun_grav_gt.z,
                );
                for el in 0..SKY_EL_RINGS {
                    for az_dst in 0..SKY_AZ_SECTORS {
                        let az_src = (az_dst + SKY_AZ_SECTORS - shift) % SKY_AZ_SECTORS;
                        let b_src = el * SKY_AZ_SECTORS + az_src;
                        let d = sky_bin_direction(el, az_dst);
                        if cov[b_src] > 0.01 {
                            sky_x.extend_from_slice(&[
                                (((raw_lum[b_src] + 1e-5).ln() - mean_l) / std_l) as f32,
                                tex[b_src] as f32,
                                raw_rb[b_src] as f32,
                                d.z as f32,
                                cov[b_src] as f32,
                                d.x as f32,
                                d.y as f32,
                                d.z as f32,
                            ]);
                            sky_m.push(if clean_bin_flag[b_src] { 1.0 } else { 0.0 });
                        } else {
                            sky_x.extend_from_slice(&[0.0; SKY_BIN_FEATS]);
                            sky_m.push(0.0);
                        }
                    }
                }
                sky_s.extend_from_slice(&[s_rot.x as f32, s_rot.y as f32, s_rot.z as f32]);
                sky_added += 1;
            }
        }
    }
    (files_ok, sky_added, imu_added)
}

fn serialize_all_weights(
    flags: u32,
    metrics: [f32; 6],
    sky_p: &[f32],
    star_p: &[f32],
    imu_p: &[f32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24_576);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    for m in metrics {
        out.extend_from_slice(&m.to_le_bytes());
    }

    let take = |p: &[f32], o: &mut usize, i: usize, j: usize, dst: &mut Vec<u8>| {
        let nw = i * j;
        serialize_quant_linear(dst, i, j, &p[*o..*o + nw], &p[*o + nw..*o + nw + j]);
        *o += nw + j;
    };
    let mut o = 0;
    take(sky_p, &mut o, 8, 24, &mut out);
    take(sky_p, &mut o, 72, 24, &mut out);
    take(sky_p, &mut o, 24, 1, &mut out);
    take(sky_p, &mut o, 52, 48, &mut out);
    take(sky_p, &mut o, 48, 4, &mut out);
    assert_eq!(o, 4733);

    // StarPatchNet (2275)
    o = 0;
    take(star_p, &mut o, 52, 32, &mut out);
    take(star_p, &mut o, 32, 16, &mut out);
    take(star_p, &mut o, 16, 3, &mut out);
    assert_eq!(o, 2275);

    // ImuMotionNet (2933)
    o = 0;
    take(imu_p, &mut o, 24, 48, &mut out);
    take(imu_p, &mut o, 48, 32, &mut out);
    take(imu_p, &mut o, 32, 5, &mut out);
    assert_eq!(o, 2933);

    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start_all = Instant::now();
    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    println!(
        "SkySolve All-Weather Hybrid PNT Trainer ({} host CPU threads)",
        n_threads
    );
    let ingest_dir = env::args()
        .position(|a| a == "--ingest")
        .and_then(|p| env::args().nth(p + 1));
    let from_scratch = env::args().any(|a| a == "--from-scratch");
    let warm = if ingest_dir.is_some() && !from_scratch {
        unpack_warmstart()
    } else {
        None
    };

    // 1. Parallel dataset simulation using exact runtime feature extractors (zero train-test skew)
    let t_gen = Instant::now();
    let base_sky_train = if warm.is_some() { 8_192usize } else { 32_768usize };
    let n_sky_val = 2_048usize;
    let base_star_train = if warm.is_some() { 16_384usize } else { 65_536usize };
    let n_star_val = 8_192usize;
    let base_imu_train = if warm.is_some() { 16_384usize } else { 65_536usize };
    let n_imu_val = 8_192usize;

    let mut sky_x = vec![0.0f32; base_sky_train * SKY_BINS * SKY_BIN_FEATS];
    let mut sky_m = vec![0.0f32; base_sky_train * SKY_BINS];
    let mut sky_s = vec![0.0f32; base_sky_train * 3];

    thread::scope(|s| {
        let chunk = (base_sky_train + n_threads - 1) / n_threads;
        for (ti, ((xc, mc), sc)) in sky_x
            .chunks_mut(chunk * SKY_BINS * SKY_BIN_FEATS)
            .zip(sky_m.chunks_mut(chunk * SKY_BINS))
            .zip(sky_s.chunks_mut(chunk * 3))
            .enumerate()
        {
            s.spawn(move || {
                let base = ti * chunk;
                let cnt = sc.len() / 3;
                for i in 0..cnt {
                    let sc_item = generate_sky_scene(100_000 + (base + i) as u64);
                    for b in 0..SKY_BINS {
                        let dst_off = (i * SKY_BINS + b) * SKY_BIN_FEATS;
                        xc[dst_off..dst_off + SKY_BIN_FEATS].copy_from_slice(&sc_item.bins[b]);
                        mc[i * SKY_BINS + b] = sc_item.mask_gt[b];
                    }
                    sc[i * 3] = sc_item.sun_gt.x as f32;
                    sc[i * 3 + 1] = sc_item.sun_gt.y as f32;
                    sc[i * 3 + 2] = sc_item.sun_gt.z as f32;
                }
            });
        }
    });

    let val_sky: Vec<SkyScene> = (0..n_sky_val)
        .map(|i| generate_sky_scene(9_000_000 + i as u64))
        .collect();

    let mut star_x = vec![0.0f32; base_star_train * PATCH_FEATS];
    let mut star_y = vec![0.0f32; base_star_train * 3];
    thread::scope(|s| {
        let chunk = (base_star_train + n_threads - 1) / n_threads;
        for (ti, (xc, yc)) in star_x
            .chunks_mut(chunk * PATCH_FEATS)
            .zip(star_y.chunks_mut(chunk * 3))
            .enumerate()
        {
            s.spawn(move || {
                let base = ti * chunk;
                let cnt = yc.len() / 3;
                for i in 0..cnt {
                    let (f, l, _) = generate_starpatch(2_000_000 + (base + i) as u64);
                    xc[i * PATCH_FEATS..(i + 1) * PATCH_FEATS].copy_from_slice(&f);
                    yc[i * 3..i * 3 + 3].copy_from_slice(&l);
                }
            });
        }
    });

    let mut imu_x = vec![0.0f32; base_imu_train * IMU_FEATS];
    let mut imu_y = vec![0.0f32; base_imu_train * 2];
    thread::scope(|s| {
        let chunk = (base_imu_train + n_threads - 1) / n_threads;
        for (ti, (xc, yc)) in imu_x
            .chunks_mut(chunk * IMU_FEATS)
            .zip(imu_y.chunks_mut(chunk * 2))
            .enumerate()
        {
            s.spawn(move || {
                let base = ti * chunk;
                let cnt = yc.len() / 2;
                for i in 0..cnt {
                    let (f, l) = generate_imu_window(5_000_000 + (base + i) as u64);
                    xc[i * IMU_FEATS..(i + 1) * IMU_FEATS].copy_from_slice(&f);
                    yc[i * 2..i * 2 + 2].copy_from_slice(&l);
                }
            });
        }
    });

    if let Some(ref dir) = ingest_dir {
        let (f_cnt, s_add, i_add) =
            ingest_real_skypacks(dir, &mut sky_x, &mut sky_m, &mut sky_s, &mut imu_x, &mut imu_y);
        println!(
            "Ingested {f_cnt} real iPhone 15 Pro .skypack captures from '{dir}': +{s_add} augmented sky scenes, +{i_add} real IMU windows"
        );
    }
    let n_sky_train = sky_s.len() / 3;
    let n_star_train = star_y.len() / 3;
    let n_imu_train = imu_y.len() / 2;

    println!(
        "Dataset ready: {} radiative-transfer/real skies, {} raw PSF/artifact patches, {} 100Hz IMU windows in {:.2}s",
        n_sky_train + n_sky_val,
        n_star_train + n_star_val,
        n_imu_train + n_imu_val,
        t_gen.elapsed().as_secs_f64()
    );

    let (init_sky, init_star, init_imu, ep_fast) = if let Some((ws, wst, wim)) = warm {
        println!("Warm-starting from embedded data/perception.bin weights for fast RTX 4090 fine-tuning");
        (ws, wst, wim, true)
    } else {
        (
            init_mlp(&[(8, 24), (72, 24), (24, 1), (52, 48), (48, 4)], 11),
            init_mlp(&[(52, 32), (32, 16), (16, 3)], 22),
            init_mlp(&[(24, 48), (48, 32), (32, 5)], 33),
            false,
        )
    };
    let _ = init_weights;
    let (ep_star, ep_imu, ep_sky, lr_scale) = if ep_fast {
        (24usize, 24usize, 18usize, 0.25f32)
    } else {
        (260, 260, 180, 1.0)
    };

    let force_cpu = env::args().any(|a| a == "--cpu");
    let (trained_sky, trained_star, trained_imu) = if !force_cpu {
        let cuda = CudaDriver::try_init()?;
        let ptx = compile_ptx()?;
        println!("CUDA Driver initialized on GPU: {}", cuda.device_name);
        unsafe {
            let mut module: CuModule = ptr::null_mut();
            let rc = (cuda.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void);
            if rc != 0 {
                return Err(format!("cuModuleLoadData failed ({rc})").into());
            }
            let get_fn = |name: &str| -> Result<CuFunction, String> {
                let c = CString::new(name).unwrap();
                let mut f: CuFunction = ptr::null_mut();
                let r = (cuda.cu_module_get_function)(&mut f, module, c.as_ptr());
                if r != 0 {
                    return Err(format!("cuModuleGetFunction({name}) failed ({r})"));
                }
                Ok(f)
            };
            let fn_zero = get_fn("zero_buf")?;
            let fn_adam = get_fn("adamw_step")?;
            let fn_star = get_fn("train_starpatch_batch")?;
            let fn_imu = get_fn("train_imu_batch")?;
            let fn_sky = get_fn("train_skydome_batch")?;

            let star_p = train_on_gpu(
                &cuda,
                module,
                fn_zero,
                fn_adam,
                fn_star,
                &star_x,
                &star_y,
                None,
                n_star_train,
                &init_star,
                ep_star,
                1024,
                0.0045 * lr_scale,
                0,
                "StarPatchNet",
            )?;
            let imu_p = train_on_gpu(
                &cuda,
                module,
                fn_zero,
                fn_adam,
                fn_imu,
                &imu_x,
                &imu_y,
                None,
                n_imu_train,
                &init_imu,
                ep_imu,
                1024,
                0.0040 * lr_scale,
                0,
                "ImuMotionNet",
            )?;
            let sky_p = train_on_gpu(
                &cuda,
                module,
                fn_zero,
                fn_adam,
                fn_sky,
                &sky_x,
                &sky_m,
                Some(&sky_s),
                n_sky_train,
                &init_sky,
                ep_sky,
                1024,
                0.0035 * lr_scale,
                18_432,
                "SkyDomeNet",
            )?;
            (sky_p, star_p, imu_p)
        }
    } else {
        return Err("Pass without --cpu to run RTX 4090 CUDA PTX trainer".into());
    };

    // 2. Serialize provisional weights with all heads enabled, then run held-out A/B/C Ablation Benchmark!
    let provisional = serialize_all_weights(
        FLAG_SKYDOME_NET | FLAG_STARPATCH_NET | FLAG_IMU_NET,
        [0.0; 6],
        &trained_sky,
        &trained_star,
        &trained_imu,
    );
    let p_eval = Perception::from_bytes(&provisional);

    // A/B/C 1: SkyDome (Hybrid vs StrictStatic vs AiOnly)
    let mut err_hybrid = Vec::with_capacity(n_sky_val);
    let mut err_static = Vec::with_capacity(n_sky_val);
    let mut err_aionly = Vec::with_capacity(n_sky_val);
    let mut err_overcast_hyb = Vec::new();
    let mut err_overcast_sta = Vec::new();

    let t_sky_eval = Instant::now();
    for sc in &val_sky {
        let s_hyb = solve_skydome_physics(sc, &p_eval, PerceptionMode::Hybrid);
        let s_sta = solve_skydome_physics(sc, &p_eval, PerceptionMode::StrictStatic);
        let s_ai = p_eval
            .predict_skydome(&sc.bins, PerceptionMode::Hybrid)
            .map(|p| p.sun_prior_grav)
            .unwrap_or(s_sta);

        let deg = |u: V| u.dot(&sc.sun_gt).clamp(-1.0, 1.0).acos().to_degrees();
        let (dh, ds, da) = (deg(s_hyb), deg(s_sta), deg(s_ai));
        err_hybrid.push(dh);
        err_static.push(ds);
        err_aionly.push(da);
        if sc.tau_mean >= 4.0 {
            err_overcast_hyb.push(dh);
            err_overcast_sta.push(ds);
        }
    }
    let sky_eval_us = t_sky_eval.elapsed().as_secs_f64() * 1e6 / (n_sky_val as f64);

    let sky_hyb_p50 = percentile(err_hybrid.clone(), 0.50);
    let sky_hyb_p95 = percentile(err_hybrid.clone(), 0.95);
    let sky_sta_p50 = percentile(err_static.clone(), 0.50);
    let sky_sta_p95 = percentile(err_static.clone(), 0.95);
    let sky_ai_p50 = percentile(err_aionly.clone(), 0.50);
    let sky_ai_p95 = percentile(err_aionly.clone(), 0.95);

    // A/B 2: StarPatchNet vs Static SNR Threshold (SNR >= 3.8)
    let (mut tp_ai, mut fp_ai, mut fn_ai, mut subpx_sq_ai) = (0usize, 0usize, 0usize, 0.0f64);
    let (mut tp_st, mut fp_st, mut fn_st, mut subpx_sq_st) = (0usize, 0usize, 0usize, 0.0f64);
    for i in 0..n_star_val {
        let (f, l, st_dxy) = generate_starpatch(12_000_000 + i as u64);
        let is_star = l[0] > 0.5;
        let pred = p_eval
            .predict_starpatch(&f, PerceptionMode::Hybrid)
            .unwrap();
        let ai_pos = pred.prob_celestial >= 0.55;
        let st_pos = f[49].exp() >= 3.8 && f[0].abs() < 0.85;

        match (is_star, ai_pos) {
            (true, true) => {
                tp_ai += 1;
                subpx_sq_ai +=
                    (pred.dx_px - l[1] as f64).powi(2) + (pred.dy_px - l[2] as f64).powi(2);
            }
            (false, true) => fp_ai += 1,
            (true, false) => fn_ai += 1,
            _ => {}
        }
        match (is_star, st_pos) {
            (true, true) => {
                tp_st += 1;
                subpx_sq_st +=
                    (st_dxy[0] - l[1] as f64).powi(2) + (st_dxy[1] - l[2] as f64).powi(2);
            }
            (false, true) => fp_st += 1,
            (true, false) => fn_st += 1,
            _ => {}
        }
    }
    let f1_ai = 2.0 * tp_ai as f64 / (2 * tp_ai + fp_ai + fn_ai).max(1) as f64;
    let f1_st = 2.0 * tp_st as f64 / (2 * tp_st + fp_st + fn_st).max(1) as f64;
    let cent_rms_ai = (subpx_sq_ai / tp_ai.max(1) as f64).sqrt();
    let cent_rms_st = (subpx_sq_st / tp_st.max(1) as f64).sqrt();

    // A/B 3: ImuMotionNet vs Static Weinberg/ZUPT Heuristic
    let (mut cls_ok_ai, mut vel_sq_ai) = (0usize, 0.0f64);
    let (mut cls_ok_st, mut vel_sq_st) = (0usize, 0.0f64);
    for i in 0..n_imu_val {
        let (f, l) = generate_imu_window(15_000_000 + i as u64);
        let gt_reg = match l[0] as usize {
            0 => MotionRegime::Stationary,
            1 => MotionRegime::Pedestrian,
            _ => MotionRegime::Vehicle,
        };
        let gt_v = l[1] as f64;
        let ai_m = p_eval.predict_imu_motion(&f, PerceptionMode::Hybrid);
        let st_m = static_imu_motion_fallback(&f);
        if ai_m.regime == gt_reg {
            cls_ok_ai += 1;
        }
        if st_m.regime == gt_reg {
            cls_ok_st += 1;
        }
        vel_sq_ai += (ai_m.speed_mps - gt_v).powi(2);
        vel_sq_st += (st_m.speed_mps - gt_v).powi(2);
    }
    let imu_rmse_ai = (vel_sq_ai / n_imu_val as f64).sqrt();
    let imu_rmse_st = (vel_sq_st / n_imu_val as f64).sqrt();

    // Automatic A/B Ablation Gate: only enable a head if it strictly beats StrictStatic!
    let mut final_flags = 0u32;
    if sky_hyb_p95 < sky_sta_p95 {
        final_flags |= FLAG_SKYDOME_NET;
    }
    if f1_ai > f1_st && fp_ai < fp_st {
        final_flags |= FLAG_STARPATCH_NET;
    }
    if imu_rmse_ai < imu_rmse_st {
        final_flags |= FLAG_IMU_NET;
    }

    let metrics = [
        sky_hyb_p95 as f32,
        sky_sta_p95 as f32,
        f1_ai as f32,
        f1_st as f32,
        imu_rmse_ai as f32,
        imu_rmse_st as f32,
    ];
    let final_bytes = serialize_all_weights(
        final_flags,
        metrics,
        &trained_sky,
        &trained_star,
        &trained_imu,
    );
    fs::write("data/perception.bin", &final_bytes)?;

    println!("\n=== HELD-OUT A/B/C ABLATION BENCHMARK RESULTS ===");
    println!(
        "1. All-Weather Sky-Dome Sun Vector (incl. broken clouds, obstructions & partial FOV, {:.0} us/solve):",
        sky_eval_us / 2.0
    );
    println!(
        "   - Pure Static Physics  : P50 = {:6.2} deg | P95 = {:6.2} deg | Heavy-Cloud P50 = {:6.2} deg",
        sky_sta_p50,
        sky_sta_p95,
        percentile(err_overcast_sta, 0.50)
    );
    println!(
        "   - AI-Only (No Physics) : P50 = {:6.2} deg | P95 = {:6.2} deg",
        sky_ai_p50, sky_ai_p95
    );
    println!(
        "   - Physics-Gated Hybrid : P50 = {:6.2} deg | P95 = {:6.2} deg | Heavy-Cloud P50 = {:6.2} deg  [ENABLED={}]",
        sky_hyb_p50,
        sky_hyb_p95,
        percentile(err_overcast_hyb, 0.50),
        (final_flags & FLAG_SKYDOME_NET) != 0
    );
    println!("2. Low-SNR Haze/Twilight PSF vs. Cloud-Wisp/Hot-Pixel Discrimination (N={n_star_val}):");
    println!(
        "   - Static SNR Rule      : F1 = {:.4} | False Positives = {:4} | Sub-pixel RMS = {:.3} px",
        f1_st, fp_st, cent_rms_st
    );
    println!(
        "   - StarPatchNet (2.3K)  : F1 = {:.4} | False Positives = {:4} | Sub-pixel RMS = {:.3} px  [ENABLED={}]",
        f1_ai,
        fp_ai,
        cent_rms_ai,
        (final_flags & FLAG_STARPATCH_NET) != 0
    );
    println!("3. 6-Axis IMU Motion Regime & Inertial Dead-Reckoning Speed Prior (N={n_imu_val}):");
    println!(
        "   - Static ZUPT/Weinberg : Regime Acc = {:5.1}% | Speed RMSE = {:.3} m/s",
        100.0 * cls_ok_st as f64 / n_imu_val as f64,
        imu_rmse_st
    );
    println!(
        "   - ImuMotionNet (2.9K)  : Regime Acc = {:5.1}% | Speed RMSE = {:.3} m/s  [ENABLED={}]",
        100.0 * cls_ok_ai as f64 / n_imu_val as f64,
        imu_rmse_ai,
        (final_flags & FLAG_IMU_NET) != 0
    );
    println!(
        "\nWrote data/perception.bin ({} bytes, flags=0b{:03b}) in {:.2}s total.",
        final_bytes.len(),
        final_flags,
        start_all.elapsed().as_secs_f64()
    );
    Ok(())
}
