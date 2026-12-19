//! Embedded geophysical models: Official NOAA/BGS World Magnetic Model (WMM-2025, degree 12)
//! and barometric ISA hypsometric altitude + pressure-temperature astronomical refraction.
use crate::V;
use serde::{Deserialize, Serialize};

const WMM_EPOCH: f64 = 2025.0;
const WMM_RE_KM: f64 = 6371.2;
const WGS84_A_KM: f64 = 6378.137;
const WGS84_E2: f64 = 0.0066943799901413165;
const J2000_UNIX: f64 = 946728000.0;

/// Official NOAA/BGS WMM-2025 (11/13/2024) Gauss spherical harmonic coefficients (n, m, g, h, dg, dh).
const WMM2025: [(usize, usize, f64, f64, f64, f64); 90] = [
    (1, 0, -29351.8, 0.0, 12.0, 0.0),
    (1, 1, -1410.8, 4545.4, 9.7, -21.5),
    (2, 0, -2556.6, 0.0, -11.6, 0.0),
    (2, 1, 2951.1, -3133.6, -5.2, -27.7),
    (2, 2, 1649.3, -815.1, -8.0, -12.1),
    (3, 0, 1361.0, 0.0, -1.3, 0.0),
    (3, 1, -2404.1, -56.6, -4.2, 4.0),
    (3, 2, 1243.8, 237.5, 0.4, -0.3),
    (3, 3, 453.6, -549.5, -15.6, -4.1),
    (4, 0, 895.0, 0.0, -1.6, 0.0),
    (4, 1, 799.5, 278.6, -2.4, -1.1),
    (4, 2, 55.7, -133.9, -6.0, 4.1),
    (4, 3, -281.1, 212.0, 5.6, 1.6),
    (4, 4, 12.1, -375.6, -7.0, -4.4),
    (5, 0, -233.2, 0.0, 0.6, 0.0),
    (5, 1, 368.9, 45.4, 1.4, -0.5),
    (5, 2, 187.2, 220.2, 0.0, 2.2),
    (5, 3, -138.7, -122.9, 0.6, 0.4),
    (5, 4, -142.0, 43.0, 2.2, 1.7),
    (5, 5, 20.9, 106.1, 0.9, 1.9),
    (6, 0, 64.4, 0.0, -0.2, 0.0),
    (6, 1, 63.8, -18.4, -0.4, 0.3),
    (6, 2, 76.9, 16.8, 0.9, -1.6),
    (6, 3, -115.7, 48.8, 1.2, -0.4),
    (6, 4, -40.9, -59.8, -0.9, 0.9),
    (6, 5, 14.9, 10.9, 0.3, 0.7),
    (6, 6, -60.7, 72.7, 0.9, 0.9),
    (7, 0, 79.5, 0.0, -0.0, 0.0),
    (7, 1, -77.0, -48.9, -0.1, 0.6),
    (7, 2, -8.8, -14.4, -0.1, 0.5),
    (7, 3, 59.3, -1.0, 0.5, -0.8),
    (7, 4, 15.8, 23.4, -0.1, 0.0),
    (7, 5, 2.5, -7.4, -0.8, -1.0),
    (7, 6, -11.1, -25.1, -0.8, 0.6),
    (7, 7, 14.2, -2.3, 0.8, -0.2),
    (8, 0, 23.2, 0.0, -0.1, 0.0),
    (8, 1, 10.8, 7.1, 0.2, -0.2),
    (8, 2, -17.5, -12.6, 0.0, 0.5),
    (8, 3, 2.0, 11.4, 0.5, -0.4),
    (8, 4, -21.7, -9.7, -0.1, 0.4),
    (8, 5, 16.9, 12.7, 0.3, -0.5),
    (8, 6, 15.0, 0.7, 0.2, -0.6),
    (8, 7, -16.8, -5.2, -0.0, 0.3),
    (8, 8, 0.9, 3.9, 0.2, 0.2),
    (9, 0, 4.6, 0.0, -0.0, 0.0),
    (9, 1, 7.8, -24.8, -0.1, -0.3),
    (9, 2, 3.0, 12.2, 0.1, 0.3),
    (9, 3, -0.2, 8.3, 0.3, -0.3),
    (9, 4, -2.5, -3.3, -0.3, 0.3),
    (9, 5, -13.1, -5.2, 0.0, 0.2),
    (9, 6, 2.4, 7.2, 0.3, -0.1),
    (9, 7, 8.6, -0.6, -0.1, -0.2),
    (9, 8, -8.7, 0.8, 0.1, 0.4),
    (9, 9, -12.9, 10.0, -0.1, 0.1),
    (10, 0, -1.3, 0.0, 0.1, 0.0),
    (10, 1, -6.4, 3.3, 0.0, 0.0),
    (10, 2, 0.2, 0.0, 0.1, -0.0),
    (10, 3, 2.0, 2.4, 0.1, -0.2),
    (10, 4, -1.0, 5.3, -0.0, 0.1),
    (10, 5, -0.6, -9.1, -0.3, -0.1),
    (10, 6, -0.9, 0.4, 0.0, 0.1),
    (10, 7, 1.5, -4.2, -0.1, 0.0),
    (10, 8, 0.9, -3.8, -0.1, -0.1),
    (10, 9, -2.7, 0.9, -0.0, 0.2),
    (10, 10, -3.9, -9.1, -0.0, -0.0),
    (11, 0, 2.9, 0.0, 0.0, 0.0),
    (11, 1, -1.5, 0.0, -0.0, -0.0),
    (11, 2, -2.5, 2.9, 0.0, 0.1),
    (11, 3, 2.4, -0.6, 0.0, -0.0),
    (11, 4, -0.6, 0.2, 0.0, 0.1),
    (11, 5, -0.1, 0.5, -0.1, -0.0),
    (11, 6, -0.6, -0.3, 0.0, -0.0),
    (11, 7, -0.1, -1.2, -0.0, 0.1),
    (11, 8, 1.1, -1.7, -0.1, -0.0),
    (11, 9, -1.0, -2.9, -0.1, 0.0),
    (11, 10, -0.2, -1.8, -0.1, 0.0),
    (11, 11, 2.6, -2.3, -0.1, 0.0),
    (12, 0, -2.0, 0.0, 0.0, 0.0),
    (12, 1, -0.2, -1.3, 0.0, -0.0),
    (12, 2, 0.3, 0.7, -0.0, 0.0),
    (12, 3, 1.2, 1.0, -0.0, -0.1),
    (12, 4, -1.3, -1.4, -0.0, 0.1),
    (12, 5, 0.6, -0.0, -0.0, -0.0),
    (12, 6, 0.6, 0.6, 0.1, -0.0),
    (12, 7, 0.5, -0.1, -0.0, -0.0),
    (12, 8, -0.1, 0.8, 0.0, 0.0),
    (12, 9, -0.4, 0.1, 0.0, -0.0),
    (12, 10, -0.2, -1.0, -0.1, -0.0),
    (12, 11, -1.3, 0.1, -0.0, 0.0),
    (12, 12, -0.7, 0.2, -0.1, -0.1),
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MagneticField {
    /// Local geodetic East, North, Up magnetic components in nanoTesla (nT).
    pub enu_nt: [f64; 3],
    /// Horizontal intensity H = sqrt(N^2 + E^2) in nT.
    pub horiz_nt: f64,
    /// Total field intensity F in nT.
    pub total_nt: f64,
    /// Magnetic declination D (deg East of True North).
    pub declination_deg: f64,
    /// Magnetic inclination / dip I (deg below horizontal; positive Down).
    pub inclination_deg: f64,
}

#[inline]
pub fn utc_to_decimal_year(utc: f64) -> f64 {
    2000.0 + (utc - J2000_UNIX) / (365.2425 * 86400.0)
}

/// Evaluates WMM-2025 at geodetic `(lat_deg, lon_deg, alt_m)` and `decimal_year` (e.g., 2026.9).
pub fn wmm2025_year(lat_deg: f64, lon_deg: f64, alt_m: f64, decimal_year: f64) -> MagneticField {
    let dt = (decimal_year - WMM_EPOCH).clamp(-5.0, 10.0);
    let phi = lat_deg.clamp(-89.9999, 89.9999).to_radians();
    let lam = lon_deg.to_radians();
    let h_km = alt_m * 1e-3;

    let (sphi, cphi) = phi.sin_cos();
    let rc = WGS84_A_KM / (1.0 - WGS84_E2 * sphi * sphi).sqrt();
    let p_cyl = (rc + h_km) * cphi;
    let z_cyl = (rc * (1.0 - WGS84_E2) + h_km) * sphi;
    let r = p_cyl.hypot(z_cyl);
    let x = (z_cyl / r).clamp(-1.0, 1.0); // sin(phi_gc)
    let c = (p_cyl / r).max(1e-12); // cos(phi_gc)
    let phi_gc = x.asin();

    // Schmidt semi-normalized associated Legendre polynomials P[n][m] and dP[n][m]/d(phi_gc)
    let mut p = [[0.0f64; 13]; 13];
    let mut dp = [[0.0f64; 13]; 13];
    p[0][0] = 1.0;
    p[1][0] = x;
    dp[1][0] = c;
    p[1][1] = c;
    dp[1][1] = -x;

    for m in 2..=12 {
        let k = (1.0 - 1.0 / (2 * m) as f64).sqrt();
        p[m][m] = k * c * p[m - 1][m - 1];
        dp[m][m] = k * (-x * p[m - 1][m - 1] + c * dp[m - 1][m - 1]);
    }
    for m in 0..=11 {
        for n in (m + 1)..=12 {
            if n == 1 {
                continue;
            }
            let nf = n as f64;
            let mf = m as f64;
            let d_nm = (nf * nf - mf * mf).sqrt();
            let d_prev = if n - 1 > m {
                ((nf - 1.0).powi(2) - mf * mf).sqrt()
            } else {
                0.0
            };
            let two_n_1 = 2.0 * nf - 1.0;
            p[n][m] = (two_n_1 * x * p[n - 1][m] - d_prev * p[n - 2][m]) / d_nm;
            dp[n][m] = (two_n_1 * (c * p[n - 1][m] + x * dp[n - 1][m]) - d_prev * dp[n - 2][m])
                / d_nm;
        }
    }

    let mut cos_m = [0.0f64; 13];
    let mut sin_m = [0.0f64; 13];
    cos_m[0] = 1.0;
    for m in 1..=12 {
        let (sm, cm) = (m as f64 * lam).sin_cos();
        cos_m[m] = cm;
        sin_m[m] = sm;
    }

    let ratio = WMM_RE_KM / r;
    let mut r_pow = [0.0f64; 15];
    r_pow[0] = 1.0;
    for k in 1..15 {
        r_pow[k] = r_pow[k - 1] * ratio;
    }

    let (mut xp, mut yp, mut zp) = (0.0, 0.0, 0.0);
    for &(n, m, g0, h0, dg, dh) in &WMM2025 {
        let g = g0 + dt * dg;
        let h = h0 + dt * dh;
        let scale = r_pow[n + 2];
        let gh_cs = g * cos_m[m] + h * sin_m[m];
        xp -= scale * gh_cs * dp[n][m];
        zp -= (n as f64 + 1.0) * scale * gh_cs * p[n][m];
        if m > 0 {
            yp += scale * (m as f64) * (g * sin_m[m] - h * cos_m[m]) * p[n][m];
        }
    }
    yp /= c;

    let psi = phi_gc - phi;
    let (spsi, cpsi) = psi.sin_cos();
    let north = xp * cpsi - zp * spsi;
    let east = yp;
    let down = xp * spsi + zp * cpsi;

    let horiz = north.hypot(east);
    let total = horiz.hypot(down);
    MagneticField {
        enu_nt: [east, north, -down],
        horiz_nt: horiz,
        total_nt: total,
        declination_deg: east.atan2(north).to_degrees(),
        inclination_deg: down.atan2(horiz).to_degrees(),
    }
}

/// Evaluates WMM-2025 using a UTC Unix timestamp in seconds.
#[inline]
pub fn wmm2025(lat_deg: f64, lon_deg: f64, alt_m: f64, utc: f64) -> MagneticField {
    wmm2025_year(lat_deg, lon_deg, alt_m, utc_to_decimal_year(utc))
}

/// Heading-independent geomagnetic likelihood distance (Mahalanobis score on total intensity |B|
/// and dip inclination I) used to disambiguate cold-start overcast solar longitude/UTC.
pub fn geomagnetic_dip_intensity_chi2(
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    decimal_year: f64,
    measured_total_nt: f64,
    measured_inc_deg: f64,
) -> f64 {
    let m = wmm2025_year(lat_deg, lon_deg, alt_m, decimal_year);
    let df = (measured_total_nt - m.total_nt) / 1200.0; // ~1.2 uT crustal/calibration sigma
    let di = (measured_inc_deg - m.inclination_deg) / 1.8; // ~1.8 deg dip sigma
    df * df + di * di
}

/// Hypsometric pressure altitude in meters from static pressure (hPa) and sea-level QNH (default 1013.25 hPa).
#[inline]
pub fn pressure_to_altitude_m(pressure_hpa: f64, qnh_hpa: f64) -> f64 {
    let p = pressure_hpa.clamp(100.0, 1150.0);
    let p0 = qnh_hpa.clamp(850.0, 1090.0);
    44330.77 * (1.0 - (p / p0).powf(0.1902632))
}

/// Expected standard atmosphere pressure (hPa) at a given geometric altitude (m).
#[inline]
pub fn altitude_to_pressure_hpa(alt_m: f64, qnh_hpa: f64) -> f64 {
    qnh_hpa * (1.0 - (alt_m.clamp(-500.0, 20000.0) / 44330.77)).powf(5.255877)
}

#[inline]
fn saemundsson_rad(true_alt_deg: f64, meteo_scale: f64) -> f64 {
    let h = true_alt_deg.max(1.5);
    (meteo_scale * (1.02 / 60.0) / (h + 10.3 / (h + 5.11)).to_radians().tan()).to_radians()
}

/// Pressure- and temperature-compensated astronomical refraction correction
/// mapping apparent observed unit ray `apparent_ray` toward true vacuum unit ray given zenith `up`.
/// Uses 2-step fixed-point inversion of Saemundsson refraction for < 1e-10 rad round-trip precision.
pub fn unrefact_ray(apparent_ray: V, up: V, pressure_hpa: Option<f64>, temp_c: Option<f64>) -> V {
    let d = apparent_ray.normalize();
    let u = up.normalize();
    let sin_alt = u.dot(&d).clamp(-1.0, 1.0);
    let alt_app_deg = sin_alt.asin().to_degrees();
    if alt_app_deg < -1.5 || alt_app_deg > 89.99 {
        return d;
    }
    let p = pressure_hpa.unwrap_or(1010.0).clamp(300.0, 1080.0);
    let t = temp_c.unwrap_or(10.0).clamp(-50.0, 55.0);
    let meteo_scale = (p / 1010.0) * (283.15 / (273.15 + t));
    // Rotate in the vertical (u, d) plane by -r_rad
    let r0 = saemundsson_rad(alt_app_deg, meteo_scale);
    let r1 = saemundsson_rad(alt_app_deg - r0.to_degrees(), meteo_scale);
    let r_rad = saemundsson_rad(alt_app_deg - r1.to_degrees(), meteo_scale);
    let horiz = match (u - d * sin_alt).try_normalize(1e-9) {
        Some(v) => v, // unit tangent pointing toward zenith
        None => return d,
    };
    (d * r_rad.cos() - horiz * r_rad.sin()).normalize()
}

/// Forward refraction: maps vacuum geometric unit ray `true_ray` to apparent sky ray.
pub fn refract_ray(true_ray: V, up: V, pressure_hpa: Option<f64>, temp_c: Option<f64>) -> V {
    let d = true_ray.normalize();
    let u = up.normalize();
    let sin_alt = u.dot(&d).clamp(-1.0, 1.0);
    let alt_deg = sin_alt.asin().to_degrees();
    if alt_deg < -1.5 || alt_deg > 89.99 {
        return d;
    }
    let p = pressure_hpa.unwrap_or(1010.0).clamp(300.0, 1080.0);
    let t = temp_c.unwrap_or(10.0).clamp(-50.0, 55.0);
    let meteo_scale = (p / 1010.0) * (283.15 / (273.15 + t));
    let r_rad = saemundsson_rad(alt_deg, meteo_scale);
    let horiz = match (u - d * sin_alt).try_normalize(1e-9) {
        Some(v) => v,
        None => return d,
    };
    (d * r_rad.cos() + horiz * r_rad.sin()).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_official_noaa_wmm2025_test_values() {
        // Official NOAA WMM2025_TEST_VALUES.txt rows:
        // (year, alt_m, lat, lon, X_north, Y_east, Z_down, inc_deg, dec_deg)
        let cases = [
            (2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5, 83.21, 1.28),
            (
                2025.0, 100_000.0, 80.0, 0.0, 6216.0, 92.4, 52598.8, 83.26, 0.85,
            ),
            (
                2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2, -14.93, -0.16,
            ),
            (
                2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5, -72.00, 68.78,
            ),
            (
                2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4, 83.24, 2.59,
            ),
            (
                2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8, -14.65, -0.24,
            ),
            (
                2027.5, 100_000.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7, -72.10, 67.93,
            ),
        ];
        for (yr, alt, lat, lon, xn, ye, zd, inc, dec) in cases {
            let b = wmm2025_year(lat, lon, alt, yr);
            assert!(
                (b.enu_nt[1] - xn).abs() < 0.5,
                "X mismatch at {lat},{lon},{yr}: got {} vs {xn}",
                b.enu_nt[1]
            );
            assert!(
                (b.enu_nt[0] - ye).abs() < 0.5,
                "Y mismatch at {lat},{lon},{yr}: got {} vs {ye}",
                b.enu_nt[0]
            );
            assert!(
                (-b.enu_nt[2] - zd).abs() < 0.5,
                "Z mismatch at {lat},{lon},{yr}: got {} vs {zd}",
                -b.enu_nt[2]
            );
            assert!((b.inclination_deg - inc).abs() < 0.02);
            assert!((b.declination_deg - dec).abs() < 0.02);
        }
    }

    #[test]
    fn baro_and_refraction_roundtrip() {
        let h = pressure_to_altitude_m(898.75, 1013.25);
        assert!((h - 1000.0).abs() < 3.0, "alt={h}");
        let p = altitude_to_pressure_hpa(h, 1013.25);
        assert!((p - 898.75).abs() < 0.05);

        let up = V::new(0.0, 0.0, 1.0);
        let true_ray = V::new(15.0_f64.to_radians().cos(), 0.0, 15.0_f64.to_radians().sin());
        let app = refract_ray(true_ray, up, Some(1013.25), Some(15.0));
        let rec = unrefact_ray(app, up, Some(1013.25), Some(15.0));
        assert!((rec - true_ray).norm() < 5e-6);
    }
}
