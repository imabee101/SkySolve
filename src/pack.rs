//! `.skypack` (`SKYPACK1`) compact binary field-capture format for iPhone 15 Pro & CLI replay.
//! Strictly isolates any optional evaluation ground-truth (`EVALTRTH`) in a trailing footer
//! that live solver calls cannot inspect.

use crate::{raw::RawFormat, vision::Camera, Res};
use serde::{Deserialize, Serialize};

pub const PACK_MAGIC: &[u8; 8] = b"SKYPACK1";
pub const EVAL_MAGIC: &[u8; 8] = b"EVALTRTH";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImuRecord {
    pub mono: f64,
    pub accel: [f64; 3],
    pub gyro: [f64; 3],
    /// Optional 3-axis magnetometer in microTesla (`uT`), camera/body frame.
    pub mag_ut: Option<[f64; 3]>,
    /// Optional iOS `webkitCompassHeading` (deg clockwise from magnetic/true North) + accuracy (deg).
    pub compass_deg: Option<[f64; 2]>,
    pub pressure_hpa: Option<f64>,
    pub temp_c: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkyPackHeader {
    pub device: String,
    pub lens_preset: String,
    pub weather_tag: String,
    pub cam: Camera,
    pub format: RawFormat,
    pub bit_depth: u8,
    pub black_level: u16,
    pub frame_times: Vec<f64>,
    pub imu: Vec<ImuRecord>,
    /// Optional non-GPS device system chronometer UTC timestamp (seconds) at burst capture.
    #[serde(default)]
    pub capture_utc_s: Option<f64>,
    /// Optional CMOS sensor ISO sensitivity for physical radiance calibration.
    #[serde(default)]
    pub iso: Option<f64>,
    /// Optional per-frame CMOS integration time (seconds) for physical radiance calibration.
    #[serde(default)]
    pub exposure_s: Option<f64>,
    /// Optional calibrated physical exposure value (`EV100`) of the sky stream.
    #[serde(default)]
    pub ev100: Option<f64>,
}

/// Strictly isolated offline benchmark / RTX 4090 fine-tuning metadata.
/// Never decoded by `SkyPack::decode_live_sensors`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvalTruth {
    pub ref_lat: Option<f64>,
    pub ref_lon: Option<f64>,
    pub ref_alt_m: Option<f64>,
    pub unverified_device_utc: Option<f64>,
    pub notes: String,
}

#[derive(Clone, Debug)]
pub struct SkyPackSensorData {
    pub header: SkyPackHeader,
    pub frame_bytes: Vec<u8>,
}

impl SkyPackHeader {
    pub fn bytes_per_frame(&self) -> usize {
        let n = self.cam.w * self.cam.h;
        match self.format {
            RawFormat::SrgbGray8 => n,
            RawFormat::SrgbRgb8 => n * 3,
            RawFormat::SrgbRgba8 => n * 4,
            RawFormat::LinearGray16 | RawFormat::Bayer16(_) => n * 2,
            RawFormat::LinearRgb16 => n * 6,
        }
    }
}

pub fn encode_skypack(
    header: &SkyPackHeader,
    frame_bytes: &[u8],
    eval_truth: Option<&EvalTruth>,
) -> Res<Vec<u8>> {
    let expected = header.bytes_per_frame() * header.frame_times.len();
    if frame_bytes.len() != expected {
        return Err("Frame payload size does not match frame_times * bytes_per_frame");
    }
    let h_json = serde_json::to_vec(header).map_err(|_| "Failed to serialize SkyPackHeader")?;
    let mut out = Vec::with_capacity(24 + h_json.len() + frame_bytes.len() + 128);
    out.extend_from_slice(PACK_MAGIC);
    out.extend_from_slice(&(h_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&h_json);
    out.extend_from_slice(&(frame_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(frame_bytes);

    if let Some(eval) = eval_truth {
        let e_json = serde_json::to_vec(eval).map_err(|_| "Failed to serialize EvalTruth")?;
        out.extend_from_slice(EVAL_MAGIC);
        out.extend_from_slice(&(e_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&e_json);
    }
    Ok(out)
}

/// Decodes ONLY sensor headers & raw frames, deliberately stopping before any trailing `EVALTRTH`.
pub fn decode_live_sensors(bytes: &[u8]) -> Res<SkyPackSensorData> {
    if bytes.len() < 16 || &bytes[..8] != PACK_MAGIC {
        return Err("Invalid SKYPACK1 header");
    }
    let h_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if 16 + h_len > bytes.len() {
        return Err("Truncated SkyPackHeader");
    }
    let header: SkyPackHeader =
        serde_json::from_slice(&bytes[12..12 + h_len]).map_err(|_| "Malformed SkyPackHeader")?;
    let p_off = 12 + h_len;
    let p_len = u32::from_le_bytes(bytes[p_off..p_off + 4].try_into().unwrap()) as usize;
    if p_off + 4 + p_len > bytes.len() {
        return Err("Truncated SkyPack frame payload");
    }
    if p_len != header.bytes_per_frame() * header.frame_times.len() {
        return Err("Corrupted SkyPack payload size");
    }
    Ok(SkyPackSensorData {
        header,
        frame_bytes: bytes[p_off + 4..p_off + 4 + p_len].to_vec(),
    })
}

/// Offline benchmark / CLI helper that reads both sensor data and any optional `EvalTruth` footer.
pub fn decode_offline_with_eval(bytes: &[u8]) -> Res<(SkyPackSensorData, Option<EvalTruth>)> {
    let data = decode_live_sensors(bytes)?;
    let h_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let p_off = 12 + h_len;
    let p_len = u32::from_le_bytes(bytes[p_off..p_off + 4].try_into().unwrap()) as usize;
    let tail = &bytes[p_off + 4 + p_len..];
    if tail.len() >= 12 && &tail[..8] == EVAL_MAGIC {
        let e_len = u32::from_le_bytes(tail[8..12].try_into().unwrap()) as usize;
        if 12 + e_len <= tail.len() {
            let eval: EvalTruth =
                serde_json::from_slice(&tail[12..12 + e_len]).map_err(|_| "Bad EvalTruth")?;
            return Ok((data, Some(eval)));
        }
    }
    Ok((data, None))
}

/// Calibrated horizontal field of view (degrees) for iPhone 15 Pro optical lenses (4:3 sensor readout).
pub fn iphone15_pro_hfov_deg(preset: &str) -> Option<f64> {
    match preset {
        "iphone15pro_0.5x" | "0.5x" => Some(108.6), // 13mm f/2.2 Ultra-Wide (4:3 horizontal)
        "iphone15pro_1x" | "1x" => Some(68.8),      // 24mm f/1.78 Main Quad-Pixel (4:3 horizontal)
        "iphone15pro_2x" | "2x" => Some(37.6),      // 48mm center sensor crop
        "iphone15pro_3x" | "3x" => Some(26.4),      // 77mm f/2.8 Telephoto
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skypack_roundtrip_and_truth_isolation() {
        let hdr = SkyPackHeader {
            device: "iPhone 15 Pro".into(),
            lens_preset: "iphone15pro_1x".into(),
            weather_tag: "heavy_overcast".into(),
            cam: Camera {
                w: 64,
                h: 48,
                f: 46.8,
                cx: 31.5,
                cy: 23.5,
            },
            format: RawFormat::SrgbGray8,
            bit_depth: 8,
            black_level: 0,
            frame_times: vec![1.0, 1.05],
            imu: vec![ImuRecord {
                mono: 1.0,
                accel: [0.0, 0.0, 9.81],
                gyro: [0.0, 0.0, 0.0],
                mag_ut: Some([18.0, 22.0, -40.0]),
                compass_deg: Some([14.2, 5.0]),
                pressure_hpa: Some(1012.4),
                temp_c: None,
            }],
            capture_utc_s: Some(1770000000.0),
            iso: Some(64.0),
            exposure_s: Some(0.004),
            ev100: Some(11.2),
        };
        let payload = vec![42u8; 64 * 48 * 2];
        let truth = EvalTruth {
            ref_lat: Some(40.7128),
            ref_lon: Some(-74.0060),
            ref_alt_m: Some(12.0),
            unverified_device_utc: Some(1770000000.0),
            notes: "Overcast rooftop test".into(),
        };
        let bin = encode_skypack(&hdr, &payload, Some(&truth)).unwrap();
        let live = decode_live_sensors(&bin).unwrap();
        assert_eq!(live.frame_bytes.len(), payload.len());
        assert_eq!(live.header.weather_tag, "heavy_overcast");

        let (_, ev) = decode_offline_with_eval(&bin).unwrap();
        assert_eq!(ev.unwrap().ref_lat, Some(40.7128));
        assert_eq!(iphone15_pro_hfov_deg("iphone15pro_1x"), Some(68.8));
    }
}
