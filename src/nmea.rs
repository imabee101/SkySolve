//! Standard NMEA-0183 GNSS drop-in output ($GPGGA, $GPRMC, $GPZDA, $GPGST).
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GnssReport {
    pub utc: Option<f64>,
    pub time_std_s: Option<f64>,
    pub lat_deg: Option<f64>,
    pub lon_deg: Option<f64>,
    pub alt_m: f64,
    pub speed_mps: f64,
    pub course_deg: f64,
    pub lat_std_m: f64,
    pub lon_std_m: f64,
    pub alt_std_m: f64,
    pub sources_used: usize,
    pub valid_fix: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NmeaBlock {
    pub gga: String,
    pub rmc: String,
    pub zda: String,
    pub gst: String,
}

impl NmeaBlock {
    pub fn to_stream(&self) -> String {
        format!("{}\r\n{}\r\n{}\r\n{}\r\n", self.gga, self.rmc, self.zda, self.gst)
    }
}

fn wrap_sentence(body: &str) -> String {
    let sum = body.bytes().fold(0u8, |acc, b| acc ^ b);
    format!("${body}*{sum:02X}")
}

/// Howard Hinnant civil-from-days algorithm: converts Unix timestamp (s) to `(year, month, day, h, m, s_float)`.
pub fn unix_to_utc_parts(utc: f64) -> (i32, u32, u32, u32, u32, f64) {
    let total_s = utc.max(0.0);
    let days = (total_s / 86400.0).floor() as i64;
    let rem = (total_s - days as f64 * 86400.0).clamp(0.0, 86399.999);
    let h = (rem / 3600.0).floor() as u32;
    let m = ((rem - h as f64 * 3600.0) / 60.0).floor() as u32;
    let s = rem - h as f64 * 3600.0 - m as f64 * 60.0;

    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = (y + if mo <= 2 { 1 } else { 0 }) as i32;
    (yr, mo, d, h, m, s)
}

fn fmt_lat(lat: f64) -> (String, char) {
    let hemi = if lat >= 0.0 { 'N' } else { 'S' };
    let a = lat.abs().min(90.0);
    let deg = a.floor() as u32;
    let min = (a - deg as f64) * 60.0;
    (format!("{deg:02}{min:07.4}"), hemi)
}

fn fmt_lon(lon: f64) -> (String, char) {
    let hemi = if lon >= 0.0 { 'E' } else { 'W' };
    let a = lon.abs().min(180.0);
    let deg = a.floor() as u32;
    let min = (a - deg as f64) * 60.0;
    (format!("{deg:03}{min:07.4}"), hemi)
}

pub fn format_nmea(r: &GnssReport) -> NmeaBlock {
    let (time_field, ddmmyy, zda_body) = if let Some(t) = r.utc {
        let (yr, mo, d, h, m, s) = unix_to_utc_parts(t);
        let tf = format!("{h:02}{m:02}{s:05.2}");
        let df = format!("{d:02}{mo:02}{:02}", yr.rem_euclid(100));
        let zb = format!("GPZDA,{tf},{d:02},{mo:02},{yr:04},00,00");
        (tf, df, zb)
    } else {
        (
            String::new(),
            String::new(),
            "GPZDA,,,,,00,00".to_string(),
        )
    };

    let (lat_s, ns, lon_s, ew) = match (r.lat_deg, r.lon_deg) {
        (Some(la), Some(lo)) => {
            let (ls, n) = fmt_lat(la);
            let (los, e) = fmt_lon(lo);
            (ls, n.to_string(), los, e.to_string())
        }
        _ => (String::new(), String::new(), String::new(), String::new()),
    };

    let horiz_std = r.lat_std_m.hypot(r.lon_std_m);
    let hdop = (horiz_std / 3.5).clamp(0.6, 99.9);
    let qual = if !r.valid_fix || r.lat_deg.is_none() {
        0
    } else if horiz_std <= 50.0 {
        1 // Standard GPS-equivalent fix
    } else {
        6 // Estimated / dead-reckoning / coarse celestial mode
    };
    let sats = r.sources_used.clamp(0, 24);

    let gga_body = if r.lat_deg.is_some() {
        format!(
            "GPGGA,{time_field},{lat_s},{ns},{lon_s},{ew},{qual},{sats:02},{hdop:.1},{:.1},M,0.0,M,,",
            r.alt_m
        )
    } else {
        format!("GPGGA,{time_field},,,,,0,00,99.9,,M,,M,,")
    };

    let status = if r.valid_fix && r.lat_deg.is_some() && r.utc.is_some() {
        'A'
    } else {
        'V'
    };
    let knots = (r.speed_mps * 1.943844).max(0.0);
    let course = r.course_deg.rem_euclid(360.0);
    let mode_char = match qual {
        1 => 'A',
        6 => 'E',
        _ => 'N',
    };
    let rmc_body = if r.lat_deg.is_some() {
        format!(
            "GPRMC,{time_field},{status},{lat_s},{ns},{lon_s},{ew},{knots:.2},{course:.1},{ddmmyy},,,{mode_char}"
        )
    } else {
        format!("GPRMC,{time_field},V,,,,,,,{ddmmyy},,,N")
    };

    let rms_m = (r.lat_std_m.powi(2) + r.lon_std_m.powi(2) + r.alt_std_m.powi(2))
        .sqrt()
        .min(99999.0);
    let gst_body = format!(
        "GPGST,{time_field},{rms_m:.2},{:.2},{:.2},0.0,{:.2},{:.2},{:.2}",
        r.lat_std_m.max(r.lon_std_m),
        r.lat_std_m.min(r.lon_std_m),
        r.lat_std_m,
        r.lon_std_m,
        r.alt_std_m
    );

    NmeaBlock {
        gga: wrap_sentence(&gga_body),
        rmc: wrap_sentence(&rmc_body),
        zda: wrap_sentence(&zda_body),
        gst: wrap_sentence(&gst_body),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_checksum(s: &str) {
        assert!(s.starts_with('$'));
        let idx = s.rfind('*').unwrap();
        let calc = s[1..idx].bytes().fold(0u8, |a, b| a ^ b);
        let parsed = u8::from_str_radix(&s[idx + 1..], 16).unwrap();
        assert_eq!(calc, parsed, "Bad checksum on {s}");
    }

    #[test]
    fn formats_valid_nmea_sentences() {
        let rep = GnssReport {
            utc: Some(1_774_017_960.25), // 2026-03-20T14:46:00.25Z
            time_std_s: Some(0.4),
            lat_deg: Some(40.7128),
            lon_deg: Some(-74.0060),
            alt_m: 18.4,
            speed_mps: 1.35,
            course_deg: 275.2,
            lat_std_m: 8.5,
            lon_std_m: 9.2,
            alt_std_m: 4.0,
            sources_used: 11,
            valid_fix: true,
        };
        let blk = format_nmea(&rep);
        for line in [&blk.gga, &blk.rmc, &blk.zda, &blk.gst] {
            verify_checksum(line);
        }
        assert!(blk.gga.contains(",4042.7680,N,07400.3600,W,1,11,"));
        assert!(blk.rmc.contains(",A,4042.7680,N,07400.3600,W,"));
        assert!(blk.zda.contains("$GPZDA,144600.25,20,03,2026,00,00*"));
    }
}
