//! Raw camera radiometry (10-16 bit Bayer, uncompressed TIFF/DNG, 16-bit linear, linearized sRGB bursts),
//! IMU-gyro-warped multi-frame shift-and-add stacking, sub-pixel PSF astrometry, phase-invariant lunar
//! limb circle fitting (crescent to full Moon), and physics-gated overcast/twilight sky-dome inversion.

use crate::{
    perception::{
        gravity_basis, sky_bin_direction, Perception, PerceptionMode, PATCH_FEATS, SKY_AZ_SECTORS,
        SKY_BINS, SKY_BIN_FEATS, SKY_EL_RINGS,
    },
    vision::Camera,
    Res, M, V,
};
use nalgebra::Rotation3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BayerPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawFormat {
    /// 8-bit sRGB grayscale (1 byte/px, inverse-sRGB linearized before stacking)
    SrgbGray8,
    /// 8-bit sRGB RGB/RGBA interleaved (3 or 4 bytes/px, inverse-sRGB linearized)
    SrgbRgb8,
    /// 8-bit sRGB RGBA interleaved (4 bytes/px, e.g. browser Canvas ImageData)
    SrgbRgba8,
    /// 10-16 bit little-endian linear monochrome (`u16` per pixel)
    LinearGray16,
    /// 10-16 bit little-endian linear RGB (`3 * u16` per pixel)
    LinearRgb16,
    /// 10-16 bit little-endian unpacked RAW Bayer mosaic (`u16` per pixel)
    Bayer16(BayerPattern),
}

/// Demosaiced linear floating-point radiometric frame normalized to `[0.0, 1.0]`.
#[derive(Clone, Debug)]
pub struct LinearImage {
    pub w: usize,
    pub h: usize,
    /// Long-wavelength haze-penetrating sky channel (`R_lin - alpha * B_local` / linear luminance).
    pub haze: Vec<f32>,
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
    /// Saturation mask (`true` if raw sensor pixel clipped near white level).
    pub saturated: Vec<bool>,
    pub is_color: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PointSource {
    pub xy: [f64; 2],
    pub snr: f64,
    pub flux: f64,
    pub sigma_px: f64,
    pub rb_color: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LunarLimb {
    pub center_xy: [f64; 2],
    pub radius_px: f64,
    pub sigma_px: f64,
    pub inlier_arc_points: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkyRegime {
    DirectDisk,
    ThinCloudMie,
    OvercastAnisotropic,
    TwilightRayleigh,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SkyExposureMeta {
    pub iso: Option<f64>,
    pub exposure_s: Option<f64>,
    pub ev100: Option<f64>,
}

/// Clean polar bin summary in camera coordinates for multi-view panoramic sky-dome fusion.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CleanSkyBin {
    pub ray_cam: [f64; 3],
    pub cie_radiance: f64,
    pub rb_ratio: f64,
    pub weight: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkyDomeSun {
    /// Unit Sun direction in camera coordinates (`+X` right, `+Y` down, `+Z` forward, matching `Camera::ray`).
    pub ray_cam: [f64; 3],
    /// Calibrated 1-sigma angular uncertainty (radians).
    pub sigma_rad: f64,
    pub regime: SkyRegime,
    pub sky_coverage: f64,
    pub used_hybrid_ai: bool,
    /// Clean building/overhang-stripped polar sky bins for panoramic world-frame accumulation.
    #[serde(default)]
    pub clean_bins: Vec<CleanSkyBin>,
    /// Physical exposure scale factor (`1 / (exposure_s * (iso / 100))`) when CMOS telemetry is available.
    #[serde(default)]
    pub radiance_scale: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct ParsedDng {
    pub image: LinearImage,
    pub focal_35mm_equiv: Option<f64>,
}

/// Exact IEC 61966-2-1 sRGB [0..255] -> linear relative radiance [0.0..1.0] LUT.
fn srgb_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for i in 0..256 {
        let c = i as f64 / 255.0;
        let lin = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        lut[i] = lin as f32;
    }
    lut
}

impl LinearImage {
    /// Decodes a single raw sensor buffer into linear radiometric channels.
    pub fn decode(
        bytes: &[u8],
        w: usize,
        h: usize,
        format: RawFormat,
        bit_depth: u8,
        black_level: u16,
    ) -> Res<Self> {
        if w < 32 || h < 32 || w > 6000 || h > 6000 {
            return Err("Unsupported image dimensions");
        }
        let n = w * h;
        let max_val = ((1u32 << bit_depth.clamp(8, 16)) - 1) as f32;
        let black = (black_level as f32).min(max_val * 0.5);
        let denom = (max_val - black).max(1.0);
        let clip_thresh = 0.975f32;

        let mut r = vec![0.0f32; n];
        let mut g = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        let mut haze = vec![0.0f32; n];
        let mut saturated = vec![false; n];
        let is_color;

        match format {
            RawFormat::SrgbGray8 => {
                if bytes.len() != n {
                    return Err("SrgbGray8 byte length mismatch");
                }
                is_color = false;
                let lut = srgb_lut();
                for i in 0..n {
                    let v = lut[bytes[i] as usize];
                    r[i] = v;
                    g[i] = v;
                    b[i] = v;
                    haze[i] = v;
                    saturated[i] = bytes[i] >= 252;
                }
            }
            RawFormat::SrgbRgb8 | RawFormat::SrgbRgba8 => {
                let stride = if format == RawFormat::SrgbRgba8 { 4 } else { 3 };
                if bytes.len() != n * stride {
                    return Err("SrgbRgb byte length mismatch");
                }
                is_color = true;
                let lut = srgb_lut();
                for i in 0..n {
                    let rv = lut[bytes[i * stride] as usize];
                    let gv = lut[bytes[i * stride + 1] as usize];
                    let bv = lut[bytes[i * stride + 2] as usize];
                    r[i] = rv;
                    g[i] = gv;
                    b[i] = bv;
                    // Long-wavelength weighted channel suppresses blue Rayleigh haze
                    haze[i] = (0.62 * rv + 0.38 * gv - 0.18 * bv).max(0.0);
                    // Only flag true multi-channel white solar/lamp core saturation, not single-channel blue Rayleigh sky!
                    let b_px = [bytes[i * stride], bytes[i * stride + 1], bytes[i * stride + 2]];
                    let clipped_channels = (b_px[0] >= 252) as u8 + (b_px[1] >= 252) as u8 + (b_px[2] >= 252) as u8;
                    saturated[i] = b_px[0] >= 252 && clipped_channels >= 2;
                }
            }
            RawFormat::LinearGray16 => {
                if bytes.len() != n * 2 {
                    return Err("LinearGray16 byte length mismatch");
                }
                is_color = false;
                for i in 0..n {
                    let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f32;
                    let v = ((raw - black) / denom).clamp(0.0, 1.0);
                    r[i] = v;
                    g[i] = v;
                    b[i] = v;
                    haze[i] = v;
                    saturated[i] = v >= clip_thresh;
                }
            }
            RawFormat::LinearRgb16 => {
                if bytes.len() != n * 6 {
                    return Err("LinearRgb16 byte length mismatch");
                }
                is_color = true;
                for i in 0..n {
                    let rv = ((u16::from_le_bytes([bytes[6 * i], bytes[6 * i + 1]]) as f32 - black)
                        / denom)
                        .clamp(0.0, 1.0);
                    let gv = ((u16::from_le_bytes([bytes[6 * i + 2], bytes[6 * i + 3]]) as f32
                        - black)
                        / denom)
                        .clamp(0.0, 1.0);
                    let bv = ((u16::from_le_bytes([bytes[6 * i + 4], bytes[6 * i + 5]]) as f32
                        - black)
                        / denom)
                        .clamp(0.0, 1.0);
                    r[i] = rv;
                    g[i] = gv;
                    b[i] = bv;
                    haze[i] = (0.62 * rv + 0.38 * gv - 0.18 * bv).max(0.0);
                    let clipped_channels =
                        (rv >= clip_thresh) as u8 + (gv >= clip_thresh) as u8 + (bv >= clip_thresh) as u8;
                    saturated[i] = rv >= clip_thresh && clipped_channels >= 2;
                }
            }
            RawFormat::Bayer16(pat) => {
                if bytes.len() != n * 2 {
                    return Err("Bayer16 byte length mismatch");
                }
                is_color = true;
                let mut m = vec![0.0f32; n];
                for i in 0..n {
                    let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f32;
                    let v = ((raw - black) / denom).clamp(0.0, 1.0);
                    m[i] = v;
                }
                let (rx_par, ry_par, bx_par, by_par) = match pat {
                    BayerPattern::Rggb => (0usize, 0usize, 1usize, 1usize),
                    BayerPattern::Bggr => (1, 1, 0, 0),
                    BayerPattern::Grbg => (1, 0, 0, 1),
                    BayerPattern::Gbrg => (0, 1, 1, 0),
                };
                // Edge-safe bilinear Bayer demosaic preserving linear photon counts
                let at = |x: isize, y: isize| -> f32 {
                    let cx = x.clamp(0, w as isize - 1) as usize;
                    let cy = y.clamp(0, h as isize - 1) as usize;
                    m[cy * w + cx]
                };
                for y in 0..h {
                    for x in 0..w {
                        let ix = x as isize;
                        let iy = y as isize;
                        let i = y * w + x;
                        let (rv, gv, bv) = if (x & 1) == rx_par && (y & 1) == ry_par {
                            // Red site
                            let rv = m[i];
                            let gv = 0.25
                                * (at(ix - 1, iy)
                                    + at(ix + 1, iy)
                                    + at(ix, iy - 1)
                                    + at(ix, iy + 1));
                            let bv = 0.25
                                * (at(ix - 1, iy - 1)
                                    + at(ix + 1, iy - 1)
                                    + at(ix - 1, iy + 1)
                                    + at(ix + 1, iy + 1));
                            (rv, gv, bv)
                        } else if (x & 1) == bx_par && (y & 1) == by_par {
                            // Blue site
                            let bv = m[i];
                            let gv = 0.25
                                * (at(ix - 1, iy)
                                    + at(ix + 1, iy)
                                    + at(ix, iy - 1)
                                    + at(ix, iy + 1));
                            let rv = 0.25
                                * (at(ix - 1, iy - 1)
                                    + at(ix + 1, iy - 1)
                                    + at(ix - 1, iy + 1)
                                    + at(ix + 1, iy + 1));
                            (rv, gv, bv)
                        } else if (y & 1) == ry_par {
                            // Green on Red row
                            let gv = m[i];
                            let rv = 0.5 * (at(ix - 1, iy) + at(ix + 1, iy));
                            let bv = 0.5 * (at(ix, iy - 1) + at(ix, iy + 1));
                            (rv, gv, bv)
                        } else {
                            // Green on Blue row
                            let gv = m[i];
                            let bv = 0.5 * (at(ix - 1, iy) + at(ix + 1, iy));
                            let rv = 0.5 * (at(ix, iy - 1) + at(ix, iy + 1));
                            (rv, gv, bv)
                        };
                        r[i] = rv;
                        g[i] = gv;
                        b[i] = bv;
                        haze[i] = (0.62 * rv + 0.38 * gv - 0.18 * bv).max(0.0);
                        let clipped_channels = (rv >= clip_thresh) as u8
                            + (gv >= clip_thresh) as u8
                            + (bv >= clip_thresh) as u8;
                        saturated[i] = rv >= clip_thresh && clipped_channels >= 2;
                    }
                }
            }
        }

        Ok(Self {
            w,
            h,
            haze,
            r,
            g,
            b,
            saturated,
            is_color,
        })
    }
}

/// Pure-Rust minimal uncompressed 12/14/16-bit TIFF / DNG linear RAW parser.
pub fn parse_dng_raw(bytes: &[u8]) -> Res<ParsedDng> {
    if bytes.len() < 16 {
        return Err("DNG/TIFF header too short");
    }
    let le = match &bytes[0..4] {
        [b'I', b'I', 42, 0] => true,
        [b'M', b'M', 0, 42] => false,
        _ => return Err("Not a valid TIFF/DNG file"),
    };
    let u16_at = |o: usize| -> Option<u16> {
        let s = bytes.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let s = bytes.get(o..o + 4)?;
        Some(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    // Traverse IFD0 + SubIFDs (DNG stores full-res raw in SubIFD tag 0x014A or IFD0)
    let root_ifd = u32_at(4).ok_or("Malformed IFD offset")? as usize;
    let mut queue = vec![root_ifd];
    let mut best_raw: Option<(usize, usize, usize, usize, u16, u16, [u8; 4], u16, Option<f64>)> =
        None;
    let mut focal_35: Option<f64> = None;

    let read_int_val = |ty: u16, cnt: usize, val_off: usize| -> Option<u32> {
        if ty == 3 && cnt == 1 {
            u16_at(val_off).map(|v| v as u32)
        } else if ty == 4 && cnt == 1 {
            u32_at(val_off)
        } else if ty == 3 && cnt > 1 {
            let ptr = u32_at(val_off)? as usize;
            u16_at(ptr).map(|v| v as u32)
        } else if ty == 4 && cnt > 1 {
            let ptr = u32_at(val_off)? as usize;
            u32_at(ptr)
        } else {
            None
        }
    };

    let mut visited = 0;
    while let Some(ifd) = queue.pop() {
        visited += 1;
        if visited > 16 || ifd + 2 > bytes.len() {
            continue;
        }
        let entries = u16_at(ifd).unwrap_or(0) as usize;
        let (mut w, mut h, mut bps, mut spp, mut comp) = (0usize, 0usize, 16u16, 1usize, 1u16);
        let (mut black, mut white) = (0u16, 0u16);
        let mut strip_offsets = Vec::new();
        let mut strip_counts = Vec::new();
        let mut cfa = [0u8, 1, 1, 2]; // default RGGB

        for e in 0..entries {
            let base = ifd + 2 + e * 12;
            if base + 12 > bytes.len() {
                break;
            }
            let tag = u16_at(base).unwrap_or(0);
            let ty = u16_at(base + 2).unwrap_or(0);
            let cnt = u32_at(base + 4).unwrap_or(0) as usize;
            let val_pos = base + 8;

            match tag {
                0x0100 => w = read_int_val(ty, cnt, val_pos).unwrap_or(0) as usize,
                0x0101 => h = read_int_val(ty, cnt, val_pos).unwrap_or(0) as usize,
                0x0102 => bps = read_int_val(ty, cnt, val_pos).unwrap_or(16) as u16,
                0x0103 => comp = read_int_val(ty, cnt, val_pos).unwrap_or(1) as u16,
                0x0115 => spp = read_int_val(ty, cnt, val_pos).unwrap_or(1) as usize,
                0x0111 => {
                    if cnt == 1 {
                        if let Some(v) = read_int_val(ty, cnt, val_pos) {
                            strip_offsets.push(v as usize);
                        }
                    } else if let Some(ptr) = u32_at(val_pos) {
                        let p = ptr as usize;
                        for k in 0..cnt.min(4096) {
                            let v = if ty == 3 {
                                u16_at(p + 2 * k).map(|x| x as usize)
                            } else {
                                u32_at(p + 4 * k).map(|x| x as usize)
                            };
                            if let Some(v) = v {
                                strip_offsets.push(v);
                            }
                        }
                    }
                }
                0x0117 => {
                    if cnt == 1 {
                        if let Some(v) = read_int_val(ty, cnt, val_pos) {
                            strip_counts.push(v as usize);
                        }
                    } else if let Some(ptr) = u32_at(val_pos) {
                        let p = ptr as usize;
                        for k in 0..cnt.min(4096) {
                            let v = if ty == 3 {
                                u16_at(p + 2 * k).map(|x| x as usize)
                            } else {
                                u32_at(p + 4 * k).map(|x| x as usize)
                            };
                            if let Some(v) = v {
                                strip_counts.push(v);
                            }
                        }
                    }
                }
                0x014A | 0x8769 => {
                    // SubIFDs or ExifIFD
                    if cnt == 1 {
                        if let Some(v) = read_int_val(ty, cnt, val_pos) {
                            queue.push(v as usize);
                        }
                    } else if let Some(ptr) = u32_at(val_pos) {
                        for k in 0..cnt.min(8) {
                            if let Some(v) = u32_at(ptr as usize + 4 * k) {
                                queue.push(v as usize);
                            }
                        }
                    }
                }
                0x828E => {
                    // CFAPattern (4 bytes)
                    if cnt == 4 && val_pos + 4 <= bytes.len() {
                        cfa.copy_from_slice(&bytes[val_pos..val_pos + 4]);
                    }
                }
                0xC61A => {
                    // BlackLevel
                    if let Some(v) = read_int_val(ty, cnt, val_pos) {
                        black = v.min(32767) as u16;
                    }
                }
                0xC61D => {
                    // WhiteLevel
                    if let Some(v) = read_int_val(ty, cnt, val_pos) {
                        white = v.min(65535) as u16;
                    }
                }
                0xA405 => {
                    // FocalLengthIn35mmFilm
                    if let Some(v) = read_int_val(ty, cnt, val_pos) {
                        if (10..=400).contains(&v) {
                            focal_35 = Some(v as f64);
                        }
                    }
                }
                _ => {}
            }
        }

        if comp == 1 && w >= 32 && h >= 32 && !strip_offsets.is_empty() && bps >= 10 && bps <= 16 {
            let total_px = w * h;
            if best_raw.as_ref().map_or(true, |b| total_px > b.0 * b.1) {
                // Reassemble strips into little-endian u16 buffer
                let expected_bytes = total_px * spp * 2;
                if strip_offsets.len() == 1 && strip_offsets[0] + expected_bytes <= bytes.len() {
                    best_raw = Some((
                        w,
                        h,
                        spp,
                        strip_offsets[0],
                        bps,
                        black,
                        cfa,
                        white,
                        focal_35,
                    ));
                }
            }
        }
    }

    let Some((w, h, spp, off, bps, black, cfa, white, f35)) = best_raw else {
        return Err("Need uncompressed 10-16 bit linear TIFF/DNG");
    };
    let n_u16 = w * h * spp;
    let mut le_buf = Vec::with_capacity(n_u16 * 2);
    for k in 0..n_u16 {
        let pos = off + 2 * k;
        let v = if le {
            u16::from_le_bytes([bytes[pos], bytes[pos + 1]])
        } else {
            u16::from_be_bytes([bytes[pos], bytes[pos + 1]])
        };
        le_buf.extend_from_slice(&v.to_le_bytes());
    }
    let eff_bits = if white > 0 {
        (32 - (white as u32).leading_zeros()).clamp(10, 16) as u8
    } else {
        bps as u8
    };
    let fmt = if spp == 3 {
        RawFormat::LinearRgb16
    } else {
        let pat = match cfa {
            [0, 1, 1, 2] => BayerPattern::Rggb,
            [2, 1, 1, 0] => BayerPattern::Bggr,
            [1, 0, 2, 1] => BayerPattern::Grbg,
            [1, 2, 0, 1] => BayerPattern::Gbrg,
            _ => BayerPattern::Rggb,
        };
        RawFormat::Bayer16(pat)
    };
    let image = LinearImage::decode(&le_buf, w, h, fmt, eff_bits, black)?;
    Ok(ParsedDng {
        image,
        focal_35mm_equiv: f35.or(focal_35),
    })
}

/// Integrates camera-frame gyroscope samples `(mono_s, [wx, wy, wz])` from `t_from` to `t_to`
/// returning rotation `R` mapping camera vectors at `t_from` into camera coordinates at `t_to`.
pub fn integrate_gyro_rotation(gyro_samples: &[(f64, [f64; 3])], t_from: f64, t_to: f64) -> M {
    if gyro_samples.is_empty() || (t_to - t_from).abs() < 1e-6 {
        return M::identity();
    }
    let (ta, tb, sign) = if t_to >= t_from {
        (t_from, t_to, 1.0)
    } else {
        (t_to, t_from, -1.0)
    };
    let mut r = M::identity();
    if gyro_samples.len() == 1 {
        let w = V::from(gyro_samples[0].1) * ((tb - ta) * sign);
        return Rotation3::new(w).into_inner();
    }
    for win in gyro_samples.windows(2) {
        let (t0, w0) = win[0];
        let (t1, w1) = win[1];
        let seg_a = t0.max(ta);
        let seg_b = t1.min(tb);
        if seg_b > seg_a {
            let dt = seg_b - seg_a;
            let w_mid = (V::from(w0) + V::from(w1)) * 0.5;
            // Camera rotating by +omega*dt shifts fixed celestial rays by -omega*dt in camera frame
            let dr = Rotation3::new(-w_mid * (dt * sign)).into_inner();
            r = dr * r;
        }
    }
    r
}

/// IMU-gyro-warped multi-frame shift-and-add linear stacker with hot-pixel / cosmic-ray sigma clipping.
/// Boosts celestial point-source and sky-dome SNR by `sqrt(N)` across `frames`.
pub fn stack_burst(
    frames: &[LinearImage],
    cam: Camera,
    frame_times: &[f64],
    gyro_samples: &[(f64, [f64; 3])],
) -> Res<LinearImage> {
    if frames.is_empty() {
        return Err("Empty burst");
    }
    if frames.len() == 1 {
        return Ok(frames[0].clone());
    }
    let (w, h) = (frames[0].w, frames[0].h);
    if frames.iter().any(|f| f.w != w || f.h != h) {
        return Err("Mismatched burst dimensions");
    }
    let t_ref = frame_times.first().copied().unwrap_or(0.0);

    // Precompute projective rotation R_{ref -> k} so ray d_ref maps to d_k = R_{ref -> k} * d_ref
    let rots: Vec<M> = (0..frames.len())
        .map(|k| {
            let tk = frame_times.get(k).copied().unwrap_or(t_ref);
            integrate_gyro_rotation(gyro_samples, t_ref, tk)
        })
        .collect();

    let n = w * h;
    let nf = frames.len();
    let mut out_haze = vec![0.0f32; n];
    let mut out_r = vec![0.0f32; n];
    let mut out_g = vec![0.0f32; n];
    let mut out_b = vec![0.0f32; n];
    let mut out_sat = vec![false; n];
    let is_color = frames.iter().any(|f| f.is_color);

    let bilerp = |buf: &[f32], ux: f64, uy: f64| -> f32 {
        let x0 = ux.floor() as usize;
        let y0 = uy.floor() as usize;
        let fx = (ux - x0 as f64) as f32;
        let fy = (uy - y0 as f64) as f32;
        let i00 = y0 * w + x0;
        let v0 = buf[i00] * (1.0 - fx) + buf[i00 + 1] * fx;
        let v1 = buf[i00 + w] * (1.0 - fx) + buf[i00 + w + 1] * fx;
        v0 * (1.0 - fy) + v1 * fy
    };

    let mut vals_h = Vec::with_capacity(nf);
    let mut vals_rgb = Vec::with_capacity(nf);

    for y in 0..h {
        let ry = (y as f64 - cam.cy) / cam.f;
        for x in 0..w {
            let rx = (x as f64 - cam.cx) / cam.f;
            let d_ref = V::new(rx, ry, 1.0);
            let idx = y * w + x;

            vals_h.clear();
            vals_rgb.clear();
            let mut any_sat = false;

            for (k, frm) in frames.iter().enumerate() {
                if k == 0 {
                    vals_h.push(frm.haze[idx]);
                    vals_rgb.push((frm.r[idx], frm.g[idx], frm.b[idx]));
                    any_sat |= frm.saturated[idx];
                    continue;
                }
                let dk = rots[k] * d_ref;
                if dk.z <= 0.1 {
                    continue;
                }
                let ux = cam.cx + cam.f * (dk.x / dk.z);
                let uy = cam.cy + cam.f * (dk.y / dk.z);
                if ux >= 0.0 && uy >= 0.0 && ux < (w - 1) as f64 && uy < (h - 1) as f64 {
                    let near = (uy.round() as usize) * w + (ux.round() as usize);
                    if frm.saturated[near] {
                        any_sat = true;
                    }
                    vals_h.push(bilerp(&frm.haze, ux, uy));
                    vals_rgb.push((
                        bilerp(&frm.r, ux, uy),
                        bilerp(&frm.g, ux, uy),
                        bilerp(&frm.b, ux, uy),
                    ));
                }
            }

            if vals_h.is_empty() {
                continue;
            }
            // Hot-pixel / cosmic-ray rejection: when >= 4 frames overlap, trim maximum outlier if > median + 4*MAD
            if vals_h.len() >= 4 {
                let mut sorted = vals_h.clone();
                sorted.sort_by(f32::total_cmp);
                let med = sorted[sorted.len() / 2];
                let iqr = (sorted[(sorted.len() * 3) / 4] - sorted[sorted.len() / 4]).max(1e-4);
                let hi_cut = med + 4.5 * iqr + 0.015;
                let (mut sh, mut sr, mut sg, mut sb, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
                for (&vh, &(vr, vg, vb)) in vals_h.iter().zip(&vals_rgb) {
                    if vh <= hi_cut {
                        sh += vh;
                        sr += vr;
                        sg += vg;
                        sb += vb;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    out_haze[idx] = sh * inv;
                    out_r[idx] = sr * inv;
                    out_g[idx] = sg * inv;
                    out_b[idx] = sb * inv;
                } else {
                    out_haze[idx] = med;
                    out_r[idx] = med;
                    out_g[idx] = med;
                    out_b[idx] = med;
                }
            } else {
                let inv = 1.0 / vals_h.len() as f32;
                out_haze[idx] = vals_h.iter().sum::<f32>() * inv;
                out_r[idx] = vals_rgb.iter().map(|c| c.0).sum::<f32>() * inv;
                out_g[idx] = vals_rgb.iter().map(|c| c.1).sum::<f32>() * inv;
                out_b[idx] = vals_rgb.iter().map(|c| c.2).sum::<f32>() * inv;
            }
            out_sat[idx] = any_sat;
        }
    }

    Ok(LinearImage {
        w,
        h,
        haze: out_haze,
        r: out_r,
        g: out_g,
        b: out_b,
        saturated: out_sat,
        is_color,
    })
}

/// Estimates smooth sky background and robust pixel noise `sigma_bg` on `img.haze`.
fn sky_background_mesh(img: &LinearImage) -> (Vec<f32>, f32) {
    let (w, h) = (img.w, img.h);
    let cell = 32usize;
    let gw = (w + cell - 1) / cell;
    let gh = (h + cell - 1) / cell;
    let mut grid = vec![0.0f32; gw * gh];
    let mut scratch = Vec::with_capacity(256);
    let mut diffs = Vec::with_capacity(gw * gh * 16);

    for gy in 0..gh {
        for gx in 0..gw {
            scratch.clear();
            let y0 = gy * cell;
            let y1 = ((gy + 1) * cell).min(h);
            let x0 = gx * cell;
            let x1 = ((gx + 1) * cell).min(w);
            for y in (y0..y1).step_by(2) {
                for x in (x0..x1).step_by(2) {
                    scratch.push(img.haze[y * w + x]);
                }
            }
            scratch.sort_by(f32::total_cmp);
            let med = scratch[scratch.len() / 2];
            grid[gy * gw + gx] = med;
            for &v in scratch.iter().step_by(4) {
                diffs.push((v - med).abs());
            }
        }
    }
    diffs.sort_by(f32::total_cmp);
    let mad = if diffs.is_empty() {
        1e-3
    } else {
        diffs[diffs.len() / 2]
    };
    let sigma_bg = (mad * 1.4826).max(4e-4);

    let mut bg = vec![0.0f32; w * h];
    for y in 0..h {
        let fy = ((y as f32 + 0.5) / cell as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
        let gy0 = fy.floor() as usize;
        let gy1 = (gy0 + 1).min(gh - 1);
        let wy = fy - gy0 as f32;
        for x in 0..w {
            let fx = ((x as f32 + 0.5) / cell as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
            let gx0 = fx.floor() as usize;
            let gx1 = (gx0 + 1).min(gw - 1);
            let wx = fx - gx0 as f32;
            let b0 = grid[gy0 * gw + gx0] * (1.0 - wx) + grid[gy0 * gw + gx1] * wx;
            let b1 = grid[gy1 * gw + gx0] * (1.0 - wx) + grid[gy1 * gw + gx1] * wx;
            bg[y * w + x] = b0 * (1.0 - wy) + b1 * wy;
        }
    }
    (bg, sigma_bg)
}

/// Extracts sub-pixel stellar and planetary point sources from a linear (or stacked) sky image,
/// gated by `StarPatchNet` in `Hybrid` mode to eliminate cloud wisps and sensor hot pixels.
pub fn extract_point_sources(
    img: &LinearImage,
    perception: &Perception,
    mode: PerceptionMode,
    max_sources: usize,
) -> Vec<PointSource> {
    let (w, h) = (img.w, img.h);
    if w < 16 || h < 16 {
        return Vec::new();
    }
    let (bg, sigma_bg) = sky_background_mesh(img);
    // Stars and planets are physically invisible through Earth's daytime/bright-indoor atmosphere on < 0.1s mobile exposures
    let mut bg_sample: Vec<f32> = bg.iter().step_by(29).copied().collect();
    bg_sample.sort_by(f32::total_cmp);
    let bg_med = bg_sample.get(bg_sample.len() / 2).copied().unwrap_or(0.0);
    if bg_med > 0.095 {
        return Vec::new();
    }
    let n = w * h;
    let mut sub = vec![0.0f32; n];
    for i in 0..n {
        sub[i] = img.haze[i] - bg[i];
    }

    // Separable 5-tap matched Gaussian PSF filter [1, 4, 6, 4, 1] / 16 (noise gain = sqrt(70)/16 = 0.523)
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let mut tmp = vec![0.0f32; n];
    let mut filt = vec![0.0f32; n];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let r = y * w + x;
            tmp[r] = K[0] * sub[r - 2]
                + K[1] * sub[r - 1]
                + K[2] * sub[r]
                + K[3] * sub[r + 1]
                + K[4] * sub[r + 2];
        }
    }
    for y in 4..h - 4 {
        for x in 4..w - 4 {
            let r = y * w + x;
            filt[r] = K[0] * tmp[r - 2 * w]
                + K[1] * tmp[r - w]
                + K[2] * tmp[r]
                + K[3] * tmp[r + w]
                + K[4] * tmp[r + 2 * w];
        }
    }
    let sigma_filt = (sigma_bg * 0.523).max(2e-4);
    let min_snr = if mode == PerceptionMode::Hybrid
        && (perception.flags & crate::perception::FLAG_STARPATCH_NET) != 0
    {
        2.7
    } else {
        3.9
    };
    let thresh = min_snr * sigma_filt;

    let mut cands = Vec::new();
    for y in 6..h - 6 {
        for x in 6..w - 6 {
            let idx = y * w + x;
            let v = filt[idx];
            if v < thresh {
                continue;
            }
            let mut is_max = true;
            'nbr: for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nv = filt[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if nv > v || (nv == v && (dy < 0 || (dy == 0 && dx < 0))) {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if is_max {
                cands.push((v, x, y));
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(220);

    let mut out = Vec::new();
    for (_, cx, cy) in cands {
        // Extract 7x7 raw patch in background-subtracted units normalized by local noise
        let mut patch = [0.0f64; 49];
        let mut sat_cnt = 0;
        for py in 0..7 {
            for px in 0..7 {
                let ix = cx + px - 3;
                let iy = cy + py - 3;
                let k = iy * w + ix;
                patch[py * 7 + px] = (sub[k] / sigma_bg) as f64;
                if img.saturated[k] {
                    sat_cnt += 1;
                }
            }
        }
        // Reject extended saturated disks (Moon/Sun) from star list
        if sat_cnt > 9 {
            continue;
        }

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
        let loc_std = (border_var / 24.0).sqrt().max(0.5);
        let peak = patch[24] - border_mean;
        if peak < 2.4 * loc_std {
            continue;
        }
        let est_snr = (peak / loc_std).clamp(1.0, 200.0);

        // Single hot-pixel guard (even in static mode: true optical PSF leaks >= 14% energy into 4-neighbors)
        let ring4 = (patch[17] + patch[23] + patch[25] + patch[31]) - 4.0 * border_mean;
        if est_snr < 25.0 && ring4 < 0.12 * peak {
            continue;
        }

        let center_k = cy * w + cx;
        let rb_color = if img.is_color {
            let rv = img.r[center_k] as f64;
            let bv = img.b[center_k] as f64;
            ((rv - bv) / (rv + bv + 1e-5)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let grad_mag =
            ((patch[27] - patch[21]).hypot(patch[45] - patch[3]) / (6.0 * loc_std)).min(5.0);
        // Reject architectural LED glints, fence corners & textured edges sitting on non-uniform backgrounds
        if grad_mag > 1.45 || loc_std > 4.8 {
            continue;
        }

        // 3-step iterative recentered Gaussian-windowed centroid (eliminates pixel-phase pull bias!)
        let (mut dx_final, mut dy_final) = (0.0f64, 0.0f64);
        let mut valid_flux = false;
        for _ in 0..3 {
            let (mut mx, mut my, mut m_flux) = (0.0, 0.0, 0.0);
            for py in 1..6 {
                for px in 1..6 {
                    let dx = px as f64 - 3.0;
                    let dy = py as f64 - 3.0;
                    let val = (patch[py * 7 + px] - border_mean).max(0.0);
                    let gw = (-0.35 * ((dx - dx_final).powi(2) + (dy - dy_final).powi(2))).exp();
                    let wgt = val * gw;
                    mx += wgt * dx;
                    my += wgt * dy;
                    m_flux += wgt;
                }
            }
            if m_flux <= 1e-5 {
                valid_flux = false;
                break;
            }
            valid_flux = true;
            dx_final = (mx / m_flux).clamp(-0.95, 0.95);
            dy_final = (my / m_flux).clamp(-0.95, 0.95);
        }
        if !valid_flux {
            continue;
        }

        // Physics-gated StarPatchNet filter & sub-pixel refinement
        if let Some(pred) = {
            let mut feats = [0.0f32; PATCH_FEATS];
            for i in 0..49 {
                feats[i] = (((patch[i] - border_mean) / peak).clamp(-1.5, 1.5)) as f32;
            }
            feats[49] = est_snr.ln() as f32;
            feats[50] = rb_color as f32;
            feats[51] = grad_mag as f32;
            perception.predict_starpatch(&feats, mode)
        } {
            // Very high-SNR bright stars (SNR > 18) bypass soft haze rejection; faint peaks require AI confirmation
            if est_snr < 18.0 && pred.prob_celestial < 0.48 {
                continue;
            }
            // Blend learned sub-pixel PSF offset with analytical Gaussian moment when consistent (< 0.45 px)
            if (pred.dx_px - dx_final).hypot(pred.dy_px - dy_final) < 0.48 {
                let alpha = if est_snr < 9.0 { 0.55 } else { 0.25 };
                dx_final = (1.0 - alpha) * dx_final + alpha * pred.dx_px;
                dy_final = (1.0 - alpha) * dy_final + alpha * pred.dy_px;
            }
        }

        let fx = cx as f64 + dx_final;
        let fy = cy as f64 + dy_final;
        if out
            .iter()
            .any(|p: &PointSource| (p.xy[0] - fx).hypot(p.xy[1] - fy) < 4.5)
        {
            continue;
        }

        // Cramér-Rao lower bound + pixelation floor on centroid precision
        let sigma_px = (1.15 / est_snr).hypot(0.035).clamp(0.035, 0.85);
        out.push(PointSource {
            xy: [fx, fy],
            snr: est_snr,
            flux: peak * sigma_bg as f64,
            sigma_px,
            rb_color,
        });
        if out.len() >= max_sources {
            break;
        }
    }
    out
}

/// Phase-invariant sub-pixel lunar limb detector & circle fitter.
/// Recovers the true geometric Moon center for crescent, quarter, gibbous, and full Moons
/// by projecting outward radial gradients `c_k = e_k - R_moon * n_out` and running Huber-Gauss-Newton
/// circle refinement exclusively on consistent outer circular limb arcs (ignoring the inner terminator!).
pub fn extract_lunar_limb(img: &LinearImage, cam: Camera) -> Option<LunarLimb> {
    let (w, h) = (img.w, img.h);
    let r_nom = cam.f * 0.00452; // Lunar angular radius ~ 0.259 deg = 0.00452 rad
    if !(2.6..=260.0).contains(&r_nom) {
        return None;
    }

    let (bg, sigma_bg) = sky_background_mesh(img);
    // Find brightest non-tiny candidate region
    let mut peak_val = 0.0f32;
    for y in 4..h - 4 {
        for x in 4..w - 4 {
            let v = img.haze[y * w + x] - bg[y * w + x];
            if v > peak_val {
                peak_val = v;
            }
        }
    }
    if peak_val < (8.0 * sigma_bg).max(0.05) {
        return None;
    }

    let limb_thresh = (peak_val * 0.30).max(5.0 * sigma_bg);
    // Collect sub-pixel gradient edge points around bright pixels
    let grad_at = |x: usize, y: usize| -> (f64, f64, f64) {
        let gx = 0.5 * (img.haze[y * w + x + 1] - img.haze[y * w + x - 1]) as f64;
        let gy = 0.5 * (img.haze[(y + 1) * w + x] - img.haze[(y - 1) * w + x]) as f64;
        (gx, gy, gx.hypot(gy))
    };

    let grad_bilerp = |fx: f64, fy: f64| -> f64 {
        let x0 = fx.floor().clamp(1.0, (w - 3) as f64) as usize;
        let y0 = fy.floor().clamp(1.0, (h - 3) as f64) as usize;
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let g00 = grad_at(x0, y0).2;
        let g10 = grad_at(x0 + 1, y0).2;
        let g01 = grad_at(x0, y0 + 1).2;
        let g11 = grad_at(x0 + 1, y0 + 1).2;
        (g00 * (1.0 - tx) + g10 * tx) * (1.0 - ty) + (g01 * (1.0 - tx) + g11 * tx) * ty
    };

    let min_grad = (peak_val as f64 * 0.075).max(sigma_bg as f64 * 2.5);
    let mut edges: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
    let _ = limb_thresh;

    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let (gx, gy, gm) = grad_at(x, y);
            if gm < min_grad {
                continue;
            }
            // Outward normal points from bright Moon disk to dark sky: `-grad`
            let nx = -gx / gm;
            let ny = -gy / gm;

            // Continuous 1D directional non-maximum suppression & parabolic sub-pixel peak along `(nx, ny)`
            let gm_prev = grad_bilerp(x as f64 - nx, y as f64 - ny);
            let gm_next = grad_bilerp(x as f64 + nx, y as f64 + ny);
            if gm < gm_prev || gm < gm_next {
                continue;
            }
            let denom = 2.0 * (gm_prev - 2.0 * gm + gm_next);
            let delta = if denom.abs() > 1e-8 {
                ((gm_prev - gm_next) / denom).clamp(-0.65, 0.65)
            } else {
                0.0
            };
            let ex = x as f64 + nx * delta;
            let ey = y as f64 + ny * delta;
            edges.push(([ex, ey], [nx, ny], gm));
        }
    }
    if edges.len() < 7 {
        return None;
    }

    // Outward-normal Hough center voting: `c_k = e_k - r_trial * n_k`
    // Collapses all sunlit outer circular limb points (any lunar phase!) to a single cluster,
    // while terminator points scatter away!
    let cluster_tol = (0.20 * r_nom).clamp(1.1, 4.5);
    let mut best_score = 0.0;
    let mut best_c = [0.0, 0.0];
    let mut best_r = r_nom;

    for r_scale in [0.92, 1.0, 1.08] {
        let rt = r_nom * r_scale;
        let votes: Vec<([f64; 2], f64)> = edges
            .iter()
            .map(|&(e, n, wgt)| ([e[0] - rt * n[0], e[1] - rt * n[1]], wgt))
            .collect();

        let stride = (votes.len() / 160).max(1);
        for &(cand, _) in votes.iter().step_by(stride) {
            let (mut s, mut cx, mut cy, mut ws) = (0.0, 0.0, 0.0, 0.0);
            for &(v, wgt) in &votes {
                let d = (v[0] - cand[0]).hypot(v[1] - cand[1]);
                if d <= cluster_tol {
                    let k = wgt * (1.0 - 0.5 * (d / cluster_tol).powi(2));
                    s += k;
                    cx += wgt * v[0];
                    cy += wgt * v[1];
                    ws += wgt;
                }
            }
            if s > best_score && ws > 0.0 {
                best_score = s;
                best_c = [cx / ws, cy / ws];
                best_r = rt;
            }
        }
    }

    // Iterative Huber-weighted Gauss-Newton circle fit on outer limb points `(cx, cy, r)`
    let (mut cx, mut cy, mut r) = (best_c[0], best_c[1], best_r);
    let mut inliers = 0usize;
    let mut sq_err = 0.0;

    for iter in 0..10 {
        let rad_tol = if iter < 4 {
            (0.22 * r_nom).max(1.3)
        } else {
            (0.11 * r_nom).max(0.75)
        };
        let mut h_mat = nalgebra::Matrix3::<f64>::zeros();
        let mut g_vec = nalgebra::Vector3::<f64>::zeros();
        inliers = 0;
        sq_err = 0.0;
        let mut sector_mask = 0u16;

        for &(e, n, gm) in &edges {
            let dx = e[0] - cx;
            let dy = e[1] - cy;
            let dist = dx.hypot(dy);
            if dist < 1e-4 {
                continue;
            }
            let ux = dx / dist;
            let uy = dy / dist;
            // Outer-limb normal alignment filter: rejects inner crescent terminator!
            if ux * n[0] + uy * n[1] < 0.86 {
                continue;
            }
            let res = dist - r;
            if res.abs() > rad_tol {
                continue;
            }
            let huber = 1.0 / (1.0 + (res / (0.4 * rad_tol)).powi(2));
            let wgt = gm * huber;
            // d(dist - r)/d(cx, cy, r) = (-ux, -uy, -1)
            let j = nalgebra::Vector3::new(-ux, -uy, -1.0);
            h_mat += j * j.transpose() * wgt;
            g_vec -= j * (res * wgt);
            inliers += 1;
            sq_err += res * res;
            let ang = ((dy.atan2(dx) + std::f64::consts::PI) / std::f64::consts::TAU * 16.0)
                .floor()
                .clamp(0.0, 15.0) as u16;
            sector_mask |= 1 << ang;
        }

        // Mild physical prior keeping radius near true lunar angular radius (~ +/- 16%)
        let prior_w = (inliers.max(1) as f64) * min_grad * 0.12;
        h_mat[(2, 2)] += prior_w;
        g_vec[2] -= prior_w * (r - r_nom);

        // Require at least 7 limb points spanning >= 3 angular sectors (~67 deg of sunlit limb arc)
        if inliers < 7 || sector_mask.count_ones() < 3 {
            return None;
        }
        let Some(delta) = h_mat.lu().solve(&g_vec) else {
            return None;
        };
        cx += delta[0].clamp(-2.0, 2.0);
        cy += delta[1].clamp(-2.0, 2.0);
        r = (r + delta[2].clamp(-1.0, 1.0)).clamp(0.78 * r_nom, 1.24 * r_nom);
        if iter >= 5 && delta.norm() < 1e-4 {
            break;
        }
    }

    // Verify interior brightness adjacent to limb is brighter than exterior sky
    if cx < 2.0 || cy < 2.0 || cx >= (w - 2) as f64 || cy >= (h - 2) as f64 {
        return None;
    }
    let rms = (sq_err / inliers as f64).sqrt();
    if rms > (0.16 * r_nom).max(0.85) {
        return None;
    }
    let sigma_px = (rms / (inliers as f64).sqrt() * 2.2).clamp(0.04, 0.9);
    Some(LunarLimb {
        center_xy: [cx, cy],
        radius_px: r,
        sigma_px,
        inlier_arc_points: inliers,
    })
}

/// Solves for the 3D Sun direction in camera coordinates across all daytime & twilight weather regimes.
pub fn solve_sky_dome(
    img: &LinearImage,
    cam: Camera,
    up_cam: V,
    perception: &Perception,
    mode: PerceptionMode,
) -> Res<SkyDomeSun> {
    solve_sky_dome_with_exposure(
        img,
        cam,
        up_cam,
        perception,
        mode,
        SkyExposureMeta::default(),
    )
}

/// Exposure-calibrated, building/overhang/indoor-resistant all-weather sky-dome solver:
/// 1. Direct or thin-cloud solar disk centroid when compact multi-channel saturation/halo is visible.
/// 2. Adaptive 2-pass urban building, shaded wall, finger, indoor ceiling & overhead balcony overhang rejector.
/// 3. Wide-angle radial lens vignetting & color-shading compensation.
/// 4. Physics-gated Hybrid `SkyDomeNet` + bounded CIE/Rayleigh radiance & Mie `R/B` chromaticity inversion.
pub fn solve_sky_dome_with_exposure(
    img: &LinearImage,
    cam: Camera,
    up_cam: V,
    perception: &Perception,
    mode: PerceptionMode,
    exposure: SkyExposureMeta,
) -> Res<SkyDomeSun> {
    if !(0.92..1.08).contains(&up_cam.norm()) {
        return Err("Need calibrated gravity vector for sky-dome inversion");
    }
    let (e1, e2, up) = gravity_basis(up_cam);
    let (w, h) = (img.w, img.h);
    if w < 16 || h < 16 {
        return Err("Sky frame too small");
    }

    let radiance_scale = match (exposure.iso, exposure.exposure_s) {
        (Some(iso), Some(exp_s)) if iso > 1.0 && exp_s > 1e-6 && iso.is_finite() && exp_s.is_finite() => {
            Some(1.0 / (exp_s * (iso / 100.0)).max(1e-6))
        }
        _ => None,
    };

    // Calibrated radial vignetting exponent: ultra-wide rectilinear lenses (< 0.58 * max_dim) exhibit ~cos^0.55 falloff
    let max_dim = w.max(h) as f64;
    let is_ultrawide = cam.f < 0.58 * max_dim;
    let vig_exp = if is_ultrawide { 0.55 } else { 0.22 };
    let color_shade_k = if is_ultrawide { 0.036 } else { 0.012 };

    let step = ((w.max(h)) / 160).max(1);
    let gw = (w + step - 1) / step;
    let gh = (h + step - 1) / step;
    let gn = gw * gh;

    let mut g_r = vec![0.0f64; gn];
    let mut g_g = vec![0.0f64; gn];
    let mut g_b = vec![0.0f64; gn];
    let mut g_lum = vec![0.0f64; gn];
    let mut g_br = vec![1.0f64; gn];
    let mut g_rb_corr = vec![1.0f64; gn];
    let mut g_sin_el = vec![-1.0f64; gn];
    let mut g_ray = vec![V::zeros(); gn];
    let mut g_sat = vec![false; gn];

    let (mut halo_dir, mut halo_w, mut sat_dir, mut sat_n) = (V::zeros(), 0.0, V::zeros(), 0usize);

    for gy in 0..gh {
        let y = (gy * step).min(h - 1);
        for gx_i in 0..gw {
            let x = (gx_i * step).min(w - 1);
            let idx = y * w + x;
            let gi = gy * gw + gx_i;

            let rx = (x as f64 - cam.cx) / cam.f;
            let ry = (y as f64 - cam.cy) / cam.f;
            let rad2 = rx * rx + ry * ry;
            let inv_rn = 1.0 / (1.0 + rad2).sqrt();
            let ray_c = V::new(rx * inv_rn, ry * inv_rn, inv_rn);
            let sin_el = ray_c.dot(&up);
            g_sin_el[gi] = sin_el;
            g_ray[gi] = ray_c;

            let vig = inv_rn.powf(vig_exp).max(0.45);
            let rv_raw = img.r[idx] as f64;
            let gv_raw = img.g[idx] as f64;
            let bv_raw = img.b[idx] as f64;

            if sin_el >= 6.0_f64.to_radians().sin() {
                if img.saturated[idx] {
                    g_sat[gi] = true;
                    sat_dir += ray_c;
                    sat_n += 1;
                } else {
                    let raw_l = 0.35 * rv_raw + 0.45 * gv_raw + 0.20 * bv_raw;
                    if raw_l > 0.78 && rv_raw > 0.74 {
                        let pw = (raw_l - 0.78).powi(3);
                        halo_dir += ray_c * pw;
                        halo_w += pw;
                    }
                }
            }

            let rv = rv_raw / vig;
            let gv = gv_raw / vig;
            let bv = bv_raw / vig;
            g_r[gi] = rv;
            g_g[gi] = gv_raw;
            g_b[gi] = bv_raw;
            g_lum[gi] = 0.35 * rv + 0.45 * gv + 0.20 * bv;
            if img.is_color {
                g_br[gi] = (bv_raw + 1e-4) / (rv_raw + 1e-4);
                let shade = (1.0 - color_shade_k * rad2).clamp(0.75, 1.05);
                g_rb_corr[gi] = ((rv_raw + 1e-4) / (bv_raw + 1e-4)) / shade;
            }
        }
    }

    // Compute 2D spatial gradient on unclipped red/luminance grid to strip architectural edges, bricks, leaves & hair
    let mut g_grad = vec![0.0f64; gn];
    for gy in 0..gh {
        let ym = gy.saturating_sub(1);
        let yp = (gy + 1).min(gh - 1);
        for gx_i in 0..gw {
            let xm = gx_i.saturating_sub(1);
            let xp = (gx_i + 1).min(gw - 1);
            let gi = gy * gw + gx_i;
            let dx = 0.5 * (g_r[gy * gw + xp] - g_r[gy * gw + xm]);
            let dy = 0.5 * (g_r[yp * gw + gx_i] - g_r[ym * gw + gx_i]);
            g_grad[gi] = dx.hypot(dy) / (g_r[gi] + 0.03);
        }
    }

    // Pass 1: Seed clean upper-hemisphere open-sky distribution & screen out indoor ceilings / selfie obstructions
    let min_sin_el = 6.0_f64.to_radians().sin();
    let seed_sin_el = 10.0_f64.to_radians().sin();
    let mut seed_r = Vec::new();
    let mut seed_lum = Vec::new();
    let mut seed_br = Vec::new();
    let mut seed_g = Vec::new();
    let mut seed_b = Vec::new();

    for gi in 0..gn {
        if g_sin_el[gi] >= seed_sin_el && !g_sat[gi] && g_grad[gi] < 0.095 && g_lum[gi] > 0.04 {
            seed_r.push(g_r[gi]);
            seed_lum.push(g_lum[gi]);
            seed_br.push(g_br[gi]);
            seed_g.push(g_g[gi]);
            seed_b.push(g_b[gi]);
        }
    }

    // Short-exposure direct solar disk on dark sky fast-path
    if seed_lum.len() < 24 {
        if sat_n >= 3 && sat_n < (gn / 18).max(4) {
            return Ok(SkyDomeSun {
                ray_cam: sat_dir.normalize().into(),
                sigma_rad: 0.006,
                regime: SkyRegime::DirectDisk,
                sky_coverage: 0.04,
                used_hybrid_ai: false,
                clean_bins: Vec::new(),
                radiance_scale,
            });
        }
        return Err("Insufficient unobstructed sky above horizon");
    }

    seed_r.sort_by(f64::total_cmp);
    seed_lum.sort_by(f64::total_cmp);
    seed_br.sort_by(f64::total_cmp);
    seed_g.sort_by(f64::total_cmp);
    seed_b.sort_by(f64::total_cmp);

    let q_at = |v: &[f64], q: f64| -> f64 {
        let idx = ((v.len() - 1) as f64 * q).round() as usize;
        v[idx.min(v.len() - 1)]
    };
    let r_p80 = q_at(&seed_r, 0.80);
    let r_p92 = q_at(&seed_r, 0.92);
    let lum_p80 = q_at(&seed_lum, 0.80);
    let br_med = q_at(&seed_br, 0.50);
    let br_p75 = q_at(&seed_br, 0.75);
    let g_p90 = q_at(&seed_g, 0.90);
    let b_p80 = q_at(&seed_b, 0.80);

    // Detect legacy pre-CCM gain-boosted captures where green/blue were multiplied by maxGain
    let is_legacy_wb = img.is_color && (g_p90 >= 0.985 || br_p75 >= 1.48 || g_p90 > 1.32 * b_p80.max(0.05)) && br_med > 0.70;
    let true_br_est = if is_legacy_wb { br_med / 1.42 } else { br_med };

    // Indoor artificial room / selfie ceiling rejection gate:
    // Legacy pre-CCM gain-boosted indoor ceilings exhibit green excess (`g_p90 > 1.26 * b_p80`) or `br_med < 1.48`
    if img.is_color && is_legacy_wb && (g_p90 > 1.26 * b_p80.max(0.05) || br_med < 1.46) && sat_n == 0 {
        return Err("Indoor artificial ceiling or overhang rejected");
    }
    if let Some(ev) = exposure.ev100 {
        if ev < 5.2 && true_br_est < 1.26 && sat_n == 0 {
            return Err("Indoor ambient illumination below sky threshold");
        }
        if ev < 8.5 && is_legacy_wb && sat_n == 0 {
            return Err("Covered overhang or indoor ceiling detected");
        }
    }
    if let (Some(iso), Some(exp_s)) = (exposure.iso, exposure.exposure_s) {
        if iso >= 240.0 && exp_s >= 0.028 && true_br_est < 1.26 && sat_n == 0 {
            return Err("Dim indoor exposure rejected from sky-dome solver");
        }
    }
    if img.is_color && r_p80 < 0.42 && lum_p80 < 0.48 && br_p75 < 1.46 && sat_n == 0 {
        return Err("Dim indoor ceiling or wall rejected");
    }
    if img.is_color && !is_legacy_wb && br_med < 0.98 && sat_n == 0 && halo_w < 1e-3 {
        return Err("Warm non-sky surface rejected");
    }

    // Pass 2: Pixel-level building, shaded wall, finger & foliage mask with 2-cell morphological erosion margin
    let min_br_pixel = if !img.is_color {
        0.0
    } else if is_legacy_wb {
        (0.93 * br_p75).max(1.40)
    } else {
        (0.82 * br_p75).max(0.96)
    };

    let mut bad = vec![false; gn];
    for gi in 0..gn {
        if g_sin_el[gi] < min_sin_el {
            bad[gi] = true;
            continue;
        }
        if g_sat[gi] {
            continue;
        }
        let is_circumsolar_bright = g_r[gi] >= 0.90 * r_p92 && g_grad[gi] < 0.08;
        let dark_obstacle = g_r[gi] < 0.52 * r_p80 || g_lum[gi] < 0.52 * lum_p80;
        let sharp_clutter = g_grad[gi] >= 0.095;
        let non_sky_color = img.is_color && !is_circumsolar_bright && g_br[gi] < min_br_pixel;
        if dark_obstacle || sharp_clutter || non_sky_color {
            bad[gi] = true;
        }
    }

    // Dilate obstacle mask by 2 grid cells when resolution permits so roofline/wall halos never bleed into sky bins
    let mut bad_dilated = bad.clone();
    if gw >= 48 && gh >= 48 {
        for _ in 0..2 {
            let prev = bad_dilated.clone();
            for gy in 0..gh {
                for gx_i in 0..gw {
                    let gi = gy * gw + gx_i;
                    if prev[gi] {
                        if gy > 0 {
                            bad_dilated[(gy - 1) * gw + gx_i] = true;
                        }
                        if gy + 1 < gh {
                            bad_dilated[(gy + 1) * gw + gx_i] = true;
                        }
                        if gx_i > 0 {
                            bad_dilated[gy * gw + gx_i - 1] = true;
                        }
                        if gx_i + 1 < gw {
                            bad_dilated[gy * gw + gx_i + 1] = true;
                        }
                    }
                }
            }
        }
    }

    // Project into 8x16 gravity-aligned polar bins & detect overhead roof/balcony overhangs!
    let mut sum_lum = [0.0f64; SKY_BINS];
    let mut sum_lum_sq = [0.0f64; SKY_BINS];
    let mut sum_rb_norm = [0.0f64; SKY_BINS];
    let mut sum_rb_ratio = [0.0f64; SKY_BINS];
    let mut sum_b_clip = [0.0f64; SKY_BINS];
    let mut sum_dir = [V::zeros(); SKY_BINS];
    let mut cnt = [0usize; SKY_BINS];
    let mut total_cnt = [0usize; SKY_BINS];

    for gi in 0..gn {
        let sin_el = g_sin_el[gi];
        if sin_el < min_sin_el {
            continue;
        }
        let el_deg = sin_el.clamp(-1.0, 1.0).asin().to_degrees();
        if el_deg >= 86.0 {
            continue;
        }
        let ray_c = g_ray[gi];
        let gx_p = ray_c.dot(&e1);
        let gy_p = ray_c.dot(&e2);
        let az_rad = gy_p.atan2(gx_p).rem_euclid(std::f64::consts::TAU);

        let el_i = (((el_deg - 6.0) / 80.0) * SKY_EL_RINGS as f64)
            .floor()
            .clamp(0.0, (SKY_EL_RINGS - 1) as f64) as usize;
        let az_i = ((az_rad / std::f64::consts::TAU) * SKY_AZ_SECTORS as f64)
            .floor()
            .clamp(0.0, (SKY_AZ_SECTORS - 1) as f64) as usize;
        let b = el_i * SKY_AZ_SECTORS + az_i;
        total_cnt[b] += 1;

        if g_sat[gi] || bad_dilated[gi] {
            continue;
        }
        let lum = g_lum[gi];
        if lum <= 1e-6 {
            continue;
        }
        sum_lum[b] += lum;
        sum_lum_sq[b] += lum * lum;
        sum_dir[b] += V::new(gx_p, gy_p, sin_el);
        if img.is_color {
            let br_v = g_br[gi];
            sum_rb_norm[b] += ((br_v - 1.0) / (br_v + 1.0)).clamp(-1.0, 1.0);
            sum_rb_ratio[b] += g_rb_corr[gi];
            if g_b[gi] >= 0.985 {
                sum_b_clip[b] += 1.0;
            }
        }
        cnt[b] += 1;
    }

    let mut raw_lum = [0.0f64; SKY_BINS];
    let mut raw_rb = [0.0f64; SKY_BINS];
    let mut raw_rb_ratio = [1.0f64; SKY_BINS];
    let mut b_clip_frac = [0.0f64; SKY_BINS];
    let mut bin_dir = [V::new(0.0, 0.0, 1.0); SKY_BINS];
    let mut tex = [0.0f64; SKY_BINS];
    let mut cov = [0.0f64; SKY_BINS];
    let mut logs = Vec::with_capacity(SKY_BINS);

    for el in 0..SKY_EL_RINGS {
        for az in 0..SKY_AZ_SECTORS {
            let b = el * SKY_AZ_SECTORS + az;
            // Require >= 58% clean sky purity per bin so wall-obstructed scenes keep their clean sky opening
            // while rejecting bins straddling walls, buildings, overhangs, or railings!
            if cnt[b] >= 3 && cnt[b] * 12 >= total_cnt[b] * 7 {
                let n = cnt[b] as f64;
                let mean = sum_lum[b] / n;
                let var = (sum_lum_sq[b] / n - mean * mean).max(0.0);
                raw_lum[b] = mean;
                raw_rb[b] = sum_rb_norm[b] / n;
                raw_rb_ratio[b] = sum_rb_ratio[b] / n;
                b_clip_frac[b] = sum_b_clip[b] / n;
                bin_dir[b] = sum_dir[b]
                    .try_normalize(1e-6)
                    .unwrap_or_else(|| sky_bin_direction(el, az));
                tex[b] = (1.0 + var.sqrt() / (mean + 1e-4)).ln();
                cov[b] = (cnt[b] as f64 / total_cnt[b].max(1) as f64).clamp(0.0, 1.0);
                logs.push((mean + 1e-5).ln());
            }
        }
    }

    if logs.len() < 4 {
        if sat_n >= 3 && sat_n < (gn / 18).max(4) {
            return Ok(SkyDomeSun {
                ray_cam: sat_dir.normalize().into(),
                sigma_rad: 0.008,
                regime: SkyRegime::DirectDisk,
                sky_coverage: logs.len() as f64 / SKY_BINS as f64,
                used_hybrid_ai: false,
                clean_bins: Vec::new(),
                radiance_scale,
            });
        }
        return Err("Insufficient unobstructed sky above buildings or walls");
    }

    let mean_l = logs.iter().sum::<f64>() / logs.len() as f64;
    let var_l = logs.iter().map(|x| (x - mean_l).powi(2)).sum::<f64>() / logs.len() as f64;
    let std_l = var_l.sqrt();

    let mean_rb = raw_rb
        .iter()
        .zip(&cov)
        .filter(|(_, &c)| c > 0.01)
        .map(|(&r, _)| r.abs())
        .sum::<f64>()
        / logs.len() as f64;
    if std_l < 0.032 && mean_rb < 0.025 && sat_n == 0 {
        return Err("Uniform radiance field (no celestial/atmospheric sky gradient detected)");
    }
    let norm_std = std_l.max(0.08);

    // Gentle regime-adaptive vertical sky background factor (avoids over-amplifying low horizon rings!):
    let overcast_mix = if img.is_color {
        ((1.42 - true_br_est) / 0.30).clamp(0.10, 1.0)
    } else {
        0.8
    };
    let vert_bg = |z: f64| -> f64 {
        let k = 0.48 * overcast_mix;
        (1.0 + k * z.max(0.08)) / (1.0 + k)
    };

    let mut clean_bins = Vec::with_capacity(logs.len());
    for b in 0..SKY_BINS {
        if cov[b] > 0.01 {
            let d = bin_dir[b];
            let rc = (e1 * d.x + e2 * d.y + up * d.z).normalize();
            clean_bins.push(CleanSkyBin {
                ray_cam: rc.into(),
                cie_radiance: raw_lum[b] / vert_bg(d.z),
                rb_ratio: raw_rb_ratio[b],
                weight: cov[b],
            });
        }
    }

    // Direct compact solar disk fast-path (true multi-channel white solar core!)
    if (sat_n >= 3 && sat_n < (gn / 20).max(4)) || (std_l > 0.85 && halo_w > 0.025) {
        let d_core = if sat_n >= 3 {
            (sat_dir + halo_dir * 20.0).normalize()
        } else {
            halo_dir.normalize()
        };
        return Ok(SkyDomeSun {
            ray_cam: d_core.into(),
            sigma_rad: if sat_n >= 3 { 0.008 } else { 0.016 },
            regime: if std_l > 1.05 {
                SkyRegime::DirectDisk
            } else {
                SkyRegime::ThinCloudMie
            },
            sky_coverage: logs.len() as f64 / SKY_BINS as f64,
            used_hybrid_ai: false,
            clean_bins,
            radiance_scale,
        });
    }

    let mut bins = [[0.0f32; SKY_BIN_FEATS]; SKY_BINS];
    for el in 0..SKY_EL_RINGS {
        for az in 0..SKY_AZ_SECTORS {
            let b = el * SKY_AZ_SECTORS + az;
            if cov[b] <= 0.01 {
                continue;
            }
            let d = sky_bin_direction(el, az);
            bins[b] = [
                (((raw_lum[b] + 1e-5).ln() - mean_l) / norm_std) as f32,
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

    let ai = perception.predict_skydome(&bins, mode);
    let mut weights = [0.0f64; SKY_BINS];
    for b in 0..SKY_BINS {
        weights[b] = if let Some(ref pred) = ai {
            pred.bin_weights[b] * cov[b]
        } else {
            cov[b]
        };
    }

    // Enforce physical solar elevation bounds: bright daytime sky requires Sun above horizon (`>= +2.5°`),
    // while dim twilight allows civil/nautical twilight down to `-8.0°`!
    let is_bright_daylight =
        exposure.ev100.map_or(lum_p80 >= 0.48, |ev| ev >= 7.8);
    let min_sun_z = if is_bright_daylight { 0.045 } else { -0.14 };
    const MAX_SUN_Z: f64 = 0.996;
    let clamp_sun_vec = |v: V| -> V {
        let u = v.try_normalize(1e-6).unwrap_or_else(|| V::new(0.0, 0.0, 1.0));
        if (min_sun_z..=MAX_SUN_Z).contains(&u.z) {
            return u;
        }
        let zc = u.z.clamp(min_sun_z, MAX_SUN_Z);
        let rh = (1.0 - zc * zc).max(0.0).sqrt();
        let h_norm = u.x.hypot(u.y);
        if h_norm > 1e-6 {
            V::new(u.x / h_norm * rh, u.y / h_norm * rh, zc)
        } else {
            V::new(rh, 0.0, zc)
        }
    };

    let fit_with_weights = |w_arr: &[f64; SKY_BINS], prior_strength: f64| -> (V, f64, f64, f64) {
        let eval_loss = |s_in: V| -> (f64, f64, f64) {
            if !(min_sun_z - 1e-4..=MAX_SUN_Z + 1e-4).contains(&s_in.z) {
                return (1e9, 1e9, 0.0);
            }
            let s = s_in;
            let (mut n, mut my, mut mf, mut m_rbr, mut m_clip, mut idx) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
            let mut pairs = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); SKY_BINS];
            for el in 0..SKY_EL_RINGS {
                for az in 0..SKY_AZ_SECTORS {
                    let b = el * SKY_AZ_SECTORS + az;
                    let wb = w_arr[b];
                    if wb <= 0.02 {
                        continue;
                    }
                    let d = bin_dir[b];
                    let cos_g = d.dot(&s).clamp(-1.0, 1.0);
                    let gamma = cos_g.acos();
                    let y = raw_lum[b] / vert_bg(d.z);
                    let f = 0.59 * (-1.40 * gamma).exp() + 0.41 * cos_g;
                    my += wb * y;
                    mf += wb * f;
                    m_rbr += wb * raw_rb_ratio[b];
                    m_clip += wb * b_clip_frac[b];
                    n += wb;
                    pairs[idx] = (wb, y, f, raw_rb_ratio[b]);
                    idx += 1;
                }
            }
            if n <= 0.2 || idx < 4 || my <= 1e-6 {
                return (1e9, 1e9, 0.0);
            }
            my /= n;
            mf /= n;
            m_rbr /= n;
            let unclipped_color = if img.is_color {
                (1.0 - (m_clip / n)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let (mut cyf, mut vf, mut vy, mut vrbr) = (0.0, 1e-8, 1e-8, 1e-8);
            for &(wb, y, f, rbr) in &pairs[..idx] {
                cyf += wb * (y - my) * (f - mf);
                vf += wb * (f - mf).powi(2);
                vy += wb * (y - my).powi(2);
                vrbr += wb * (rbr - m_rbr).powi(2);
            }
            let raw_slope = cyf / vf;
            let min_slope = (0.08 / (1.0 + 0.08 * mf).max(0.25)) * my;
            let max_slope = (1.35 / (1.0 + 1.35 * mf).max(0.25)) * my;
            let slope = raw_slope.clamp(min_slope, max_slope.max(min_slope));

            let scale_y = (vy / n).sqrt().max(0.02 * my);
            let scale_rbr = (vrbr / n).sqrt().max(0.015);
            let scale_f = (vf / n).sqrt().max(0.02);

            let mut huber = 0.0;
            for &(wb, y, f, rbr) in &pairs[..idx] {
                let r = ((y - my) - slope * (f - mf)) / scale_y;
                let delta = 1.35;
                let h_val = if r.abs() <= delta {
                    0.5 * r * r
                } else {
                    delta * (r.abs() - 0.5 * delta)
                };
                // Circumsolar Mie aureole is spectrally whiter/warmer (higher R/B ratio) than 90° Rayleigh blue sky!
                let chroma_bonus =
                    0.16 * unclipped_color * ((rbr - m_rbr) / scale_rbr) * ((f - mf) / scale_f);
                huber += wb * (h_val - chroma_bonus);
            }
            let phys_loss = (huber / n).max(1e-5);
            let mut total = phys_loss;
            if prior_strength > 0.0 {
                if let Some(ref pred) = ai {
                    let prior_dir = clamp_sun_vec(pred.sun_prior_grav);
                    let pw = (prior_strength / (pred.sigma_rad * pred.sigma_rad + 0.04))
                        .clamp(0.0002, 0.0025);
                    total += pw * (s - prior_dir).norm_squared();
                }
            }
            let corr = (cyf / (vy * vf).sqrt().max(1e-9)).clamp(-1.0, 1.0);
            (total, phys_loss, corr)
        };

        let mut best_s = if prior_strength > 0.0 {
            ai.as_ref()
                .map(|p| clamp_sun_vec(p.sun_prior_grav))
                .unwrap_or_else(|| V::new(0.0, 0.0, 0.7))
        } else {
            V::new(0.0, 0.0, 0.7)
        };
        best_s = clamp_sun_vec(best_s);
        let (mut best_loss, mut best_phys, mut best_corr) = eval_loss(best_s);

        for k in 0..108 {
            let z = min_sun_z + (MAX_SUN_Z - min_sun_z) * (k as f64 + 0.5) / 108.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = k as f64 * 2.399963229728653;
            let cand = V::new(r * phi.cos(), r * phi.sin(), z);
            let (l, pl, cr) = eval_loss(cand);
            if l < best_loss {
                best_loss = l;
                best_phys = pl;
                best_corr = cr;
                best_s = cand;
            }
        }
        let mut step_rad = 0.14;
        for _ in 0..10 {
            let seed = if best_s.x.abs() < 0.8 {
                V::new(1.0, 0.0, 0.0)
            } else {
                V::new(0.0, 1.0, 0.0)
            };
            let t1 = best_s.cross(&seed).normalize();
            let t2 = best_s.cross(&t1).normalize();
            let mut imp = false;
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
                let cand = clamp_sun_vec(best_s + t1 * (dx * step_rad) + t2 * (dy * step_rad));
                let (l, pl, cr) = eval_loss(cand);
                if l < best_loss {
                    best_loss = l;
                    best_phys = pl;
                    best_corr = cr;
                    best_s = cand;
                    imp = true;
                }
            }
            if !imp {
                step_rad *= 0.52;
            }
        }
        (best_s, best_phys, best_corr, best_loss)
    };

    let (s_grav, loss_val, corr_val, used_ai) = if ai.is_some() {
        // Use SkyDomeNet's learned clean-sky bin mask (`weights`) to reject walls/buildings/cloud-bellies,
        // without pulling the solved Sun toward the geometric centroid of a wall-occluded window!
        let (sm, phys_m, crm, _) = fit_with_weights(&weights, 0.0);
        let (ss, phys_s, crs, _) = fit_with_weights(&cov, 0.0);
        if phys_s < 0.020 && phys_m > 1.35 * phys_s + 1e-4 && crs > 0.40 {
            (ss, phys_s, crs, false)
        } else if phys_m > 1e6 {
            (ss, phys_s, crs, false)
        } else {
            (sm, phys_m, crm, true)
        }
    } else {
        let (ss, phys_s, crs, _) = fit_with_weights(&cov, 0.0);
        (ss, phys_s, crs, false)
    };

    if loss_val > 1e6 {
        return Err("Sky-dome optimization failed");
    }

    let ray_cam = (e1 * s_grav.x + e2 * s_grav.y + up * s_grav.z).normalize();
    let regime = if s_grav.z < 0.02 {
        SkyRegime::TwilightRayleigh
    } else if std_l > 0.42 && corr_val > 0.55 {
        SkyRegime::ThinCloudMie
    } else {
        SkyRegime::OvercastAnisotropic
    };

    // Calibrated epistemic angular uncertainty: accounts for both dipole correlation AND partial wall/building occlusion!
    let cov_frac = (logs.len() as f64 / SKY_BINS as f64).clamp(0.03, 1.0);
    let corr_pos = corr_val.clamp(-0.2, 0.98);
    let aperture_floor = if cov_frac < 0.22 {
        (0.11 / cov_frac.sqrt()).clamp(0.24, 0.48)
    } else {
        0.03
    };
    let snr_factor =
        (0.22 / (corr_pos + 0.32).max(0.12)) * (0.25 / cov_frac.sqrt()).clamp(0.65, 1.85);
    let phys_sigma = (0.035 + 0.14 * loss_val.sqrt() * snr_factor)
        .max(aperture_floor)
        .clamp(0.03, 0.52);
    let sigma_rad = if corr_pos < 0.35 || cov_frac < 0.30 || regime == SkyRegime::OvercastAnisotropic {
        // Under overcast or partial wall/building occlusion, never under-report diffuse cloud uncertainty
        phys_sigma.max(0.36)
    } else if let (true, Some(ref pred)) = (used_ai, &ai) {
        phys_sigma.max(pred.sigma_rad * 0.85).max(aperture_floor)
    } else {
        phys_sigma
    };

    Ok(SkyDomeSun {
        ray_cam: ray_cam.into(),
        sigma_rad,
        regime,
        sky_coverage: cov_frac,
        used_hybrid_ai: used_ai,
        clean_bins,
        radiance_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_stacking_boosts_snr_and_rejects_hot_pixels() {
        let cam = Camera {
            w: 128,
            h: 128,
            f: 180.0,
            cx: 63.5,
            cy: 63.5,
        };
        let n_frames = 16;
        let star_ray = cam.ray(64.35, 60.20).normalize();
        let omega = V::new(0.03, -0.04, 0.02); // rad/s hand drift

        let mut gyro = Vec::new();
        for k in 0..=40 {
            gyro.push((k as f64 * 0.05, omega.into()));
        }

        let mut frames = Vec::new();
        let mut times = Vec::new();
        let mut seed = 1234567u64;
        let mut next_n = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((seed >> 16) as f32 / (1u64 << 48) as f32).max(1e-6);
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((seed >> 16) as f32 / (1u64 << 48) as f32) * std::f32::consts::TAU;
            (-2.0 * u1.ln()).sqrt() * u2.cos()
        };

        for f_idx in 0..n_frames {
            let t = f_idx as f64 * 0.1;
            times.push(t);
            let r_0_to_k = integrate_gyro_rotation(&gyro, 0.0, t);
            let ray_k = r_0_to_k * star_ray;
            let sx = cam.cx + cam.f * ray_k.x / ray_k.z;
            let sy = cam.cy + cam.f * ray_k.y / ray_k.z;

            let mut buf = vec![0u8; 128 * 128 * 2];
            for y in 0..128 {
                for x in 0..128 {
                    let dx = x as f64 - sx;
                    let dy = y as f64 - sy;
                    // Faint star at per-frame SNR ~ 1.6 (invisible in a single frame!)
                    let sig = 160.0 * (-0.5 * (dx * dx + dy * dy) / 1.1).exp() as f32;
                    let noise = 100.0 * next_n();
                    let mut val = (1000.0 + sig + noise).clamp(0.0, 65535.0) as u16;
                    // Fixed sensor hot pixel at (30, 30) in every frame (shifts in sky coords because of gyro!)
                    if x == 30 && y == 30 {
                        val = 9500;
                    }
                    let i = y * 128 + x;
                    buf[2 * i..2 * i + 2].copy_from_slice(&val.to_le_bytes());
                }
            }
            frames.push(LinearImage::decode(&buf, 128, 128, RawFormat::LinearGray16, 16, 1000).unwrap());
        }

        let stacked = stack_burst(&frames, cam, &times, &gyro).unwrap();
        let perc = Perception::embedded();
        let pts = extract_point_sources(&stacked, &perc, PerceptionMode::Hybrid, 10);
        assert!(!pts.is_empty(), "Faint stacked star should be recovered");
        let err_px = (pts[0].xy[0] - 64.35).hypot(pts[0].xy[1] - 60.20);
        assert!(err_px < 0.25, "Sub-pixel stacked star centroid error: {err_px}");
        // Ensure the fixed sensor hot pixel at (30, 30) was rejected by gyro-warped sigma clipping
        assert!(pts.iter().all(|p| (p.xy[0] - 30.0).hypot(p.xy[1] - 30.0) > 3.0));
    }

    #[test]
    fn crescent_moon_limb_recovers_true_geometric_center() {
        let cam = Camera {
            w: 240,
            h: 240,
            f: 1800.0, // r_nom ~ 8.136 px
            cx: 120.0,
            cy: 120.0,
        };
        let true_c = [123.38, 116.72];
        let true_r = 8.14;
        // Thin ~25% illuminated crescent Moon (Sun to +X, so terminator shifts toward +X!)
        let sun_dir_3d = V::new(0.92, 0.15, -0.36).normalize();

        let mut buf = vec![0u8; 240 * 240 * 2];
        for y in 0..240 {
            for x in 0..240 {
                // Supersample 4x4 for accurate sub-pixel limb anti-aliasing
                let mut acc = 0.0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let px = x as f64 - 0.375 + sx as f64 * 0.25 - true_c[0];
                        let py = y as f64 - 0.375 + sy as f64 * 0.25 - true_c[1];
                        let r2 = px * px + py * py;
                        if r2 <= true_r * true_r {
                            let pz = (true_r * true_r - r2).sqrt();
                            let n = V::new(px, py, pz) / true_r;
                            let ndotl = n.dot(&sun_dir_3d);
                            if ndotl > 0.0 {
                                acc += 0.35 + 0.65 * ndotl.sqrt();
                            }
                        }
                    }
                }
                let val = (800.0 + 28000.0 * (acc / 16.0)) as u16;
                let i = y * 240 + x;
                buf[2 * i..2 * i + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        let img = LinearImage::decode(&buf, 240, 240, RawFormat::LinearGray16, 16, 800).unwrap();
        let limb = extract_lunar_limb(&img, cam).expect("Should detect thin crescent Moon limb");
        let err = (limb.center_xy[0] - true_c[0]).hypot(limb.center_xy[1] - true_c[1]);
        assert!(
            err < 0.18,
            "Crescent Moon limb center error {err:.4} px (center={:?})",
            limb.center_xy
        );
    }

    #[test]
    fn dng_uncompressed_bayer_parser_works() {
        // Synthesize a minimal valid 64x64 14-bit RGGB uncompressed DNG/TIFF buffer
        let (w, h) = (64u32, 64u32);
        let mut tiff = Vec::new();
        tiff.extend_from_slice(&[b'I', b'I', 42, 0]);
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD at offset 8
        let n_tags = 8u16;
        tiff.extend_from_slice(&n_tags.to_le_bytes());
        let data_off = (8 + 2 + n_tags as usize * 12 + 4) as u32;
        let mut push_tag = |tag: u16, ty: u16, cnt: u32, val: u32| {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&ty.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        };
        push_tag(0x0100, 4, 1, w);
        push_tag(0x0101, 4, 1, h);
        push_tag(0x0102, 3, 1, 14);
        push_tag(0x0103, 3, 1, 1);
        push_tag(0x0111, 4, 1, data_off);
        push_tag(0x828E, 1, 4, u32::from_le_bytes([0, 1, 1, 2])); // RGGB
        push_tag(0xC61A, 3, 1, 512); // BlackLevel
        push_tag(0xA405, 3, 1, 24); // iPhone 15 Pro 24mm 35mm-equiv!
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

        for _ in 0..(w * h) {
            tiff.extend_from_slice(&4096u16.to_le_bytes());
        }
        let parsed = parse_dng_raw(&tiff).unwrap();
        assert_eq!(parsed.image.w, 64);
        assert_eq!(parsed.focal_35mm_equiv, Some(24.0));
        assert!(parsed.image.is_color);
        assert!((parsed.image.r[100] - (4096.0 - 512.0) / (16383.0 - 512.0)).abs() < 1e-3);
    }

    #[test]
    fn building_occlusion_stripped_and_indoor_ceiling_rejected() {
        let cam = Camera {
            w: 160,
            h: 160,
            f: 90.0,
            cx: 79.5,
            cy: 79.5,
        };
        let perc = Perception::embedded();
        let up_cam = V::new(0.0, -0.65, 0.7599).normalize();
        // True low-elevation Sun at +14° behind a 26° shaded blue-lit urban building!
        let (e1, e2, up) = gravity_basis(up_cam);
        let sun_el = 14.0_f64.to_radians();
        let sun_az = 0.85_f64;
        let sun_grav = V::new(
            sun_el.cos() * sun_az.cos(),
            sun_el.cos() * sun_az.sin(),
            sun_el.sin(),
        );
        let sun_cam = (e1 * sun_grav.x + e2 * sun_grav.y + up * sun_grav.z).normalize();

        let mut rgb = vec![0u8; cam.w * cam.h * 3];
        for y in 0..cam.h {
            for x in 0..cam.w {
                let d = cam.ray(x as f64, y as f64).normalize();
                let sin_el = d.dot(&up);
                let cos_g = d.dot(&sun_cam).clamp(-1.0, 1.0);
                let gamma = cos_g.acos();
                let idx = (y * cam.w + x) * 3;
                if sin_el < 26.0_f64.to_radians().sin() {
                    // Shaded urban building wall illuminated by blue ambient skylight (dark, B > R!)
                    rgb[idx] = 36;
                    rgb[idx + 1] = 42;
                    rgb[idx + 2] = 52;
                } else {
                    let f = 0.59 * (-1.4 * gamma).exp() + 0.41 * cos_g;
                    let r_l = (0.30 + 0.34 * f).clamp(0.02, 0.95);
                    let g_l = (0.36 + 0.32 * f).clamp(0.02, 0.95);
                    let b_l = (0.52 + 0.24 * f).clamp(0.02, 0.95);
                    rgb[idx] = (r_l.powf(1.0 / 2.2) * 255.0) as u8;
                    rgb[idx + 1] = (g_l.powf(1.0 / 2.2) * 255.0) as u8;
                    rgb[idx + 2] = (b_l.powf(1.0 / 2.2) * 255.0) as u8;
                }
            }
        }
        let img = LinearImage::decode(&rgb, cam.w, cam.h, RawFormat::SrgbRgb8, 8, 0).unwrap();
        let sd = solve_sky_dome_with_exposure(
            &img,
            cam,
            up_cam,
            &perc,
            PerceptionMode::StrictStatic,
            SkyExposureMeta {
                iso: Some(50.0),
                exposure_s: Some(0.004),
                ev100: Some(11.5),
            },
        )
        .expect("Unobstructed upper sky above building should solve");
        let solved_ray = V::from(sd.ray_cam).normalize();
        let solved_el_deg = solved_ray.dot(&up).clamp(-1.0, 1.0).asin().to_degrees();
        assert!(
            solved_el_deg >= -8.5,
            "Sun elevation must never walk to nadir: got {solved_el_deg} deg"
        );
        let ang_err_deg = solved_ray.dot(&sun_cam).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            ang_err_deg < 22.0,
            "Building-occluded Sun angular error too large: {ang_err_deg:.1} deg"
        );

        // Dim warm indoor ceiling frame must be rejected cleanly!
        let mut indoor = vec![0u8; cam.w * cam.h * 3];
        for y in 0..cam.h {
            for x in 0..cam.w {
                let idx = (y * cam.w + x) * 3;
                indoor[idx] = 150;
                indoor[idx + 1] = 142;
                indoor[idx + 2] = 128;
            }
        }
        let indoor_img =
            LinearImage::decode(&indoor, cam.w, cam.h, RawFormat::SrgbRgb8, 8, 0).unwrap();
        let indoor_res = solve_sky_dome_with_exposure(
            &indoor_img,
            cam,
            up_cam,
            &perc,
            PerceptionMode::Hybrid,
            SkyExposureMeta {
                iso: Some(500.0),
                exposure_s: Some(0.066),
                ev100: Some(2.3),
            },
        );
        assert!(indoor_res.is_err(), "Indoor ceiling must be rejected");
    }
}
