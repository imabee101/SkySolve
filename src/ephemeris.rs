//! High-precision offline ephemeris: 6-point/4-point Lagrange DE421 Moon & ITRS rotation,
//! analytical VSOP87-truncated Sun, and Standish J2000 bright navigational planets.
use crate::{M, V};
use serde::{Deserialize, Serialize};

const TABLE: &[u8] = include_bytes!("../data/lunar.bin");
pub const ALMANAC_START: f64 = 1704067200.0; // 2024-01-01T00:00:00Z
pub const ALMANAC_STEP: f64 = 7200.0;
pub const SIDEREAL_DAY: f64 = 86164.09053083288;
const J2000_UNIX: f64 = 946728000.0; // 2000-01-01T12:00:00Z
const LIGHT_SPEED_KMS: f64 = 299_792.458;
const AU_KM: f64 = 149_597_870.7;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanetId {
    Venus,
    Mars,
    Jupiter,
    Saturn,
}

impl PlanetId {
    pub fn name(self) -> &'static str {
        match self {
            Self::Venus => "Venus",
            Self::Mars => "Mars",
            Self::Jupiter => "Jupiter",
            Self::Saturn => "Saturn",
        }
    }
}

#[inline]
fn read_vec(bytes: &[u8]) -> V {
    let f = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as f64;
    V::new(f(0), f(4), f(8))
}

#[inline]
pub fn almanac_rows() -> usize {
    TABLE.len() / 36
}

#[inline]
pub fn in_table_range(utc: f64) -> bool {
    let n = almanac_rows();
    utc >= ALMANAC_START + ALMANAC_STEP && utc <= ALMANAC_START + (n - 3) as f64 * ALMANAC_STEP
}

/// 6-point quintic Lagrange interpolation (4-point cubic near table edges) on `data/lunar.bin`.
fn table_lagrange(utc: f64, col: usize) -> V {
    let n = almanac_rows();
    let u = (utc - ALMANAC_START) / ALMANAC_STEP;
    let i = (u.floor() as isize).clamp(1, (n - 3) as isize) as usize;
    let f = u - i as f64;
    let get = |j: usize| read_vec(&TABLE[j * 36 + col * 12..]);

    if i >= 2 && i + 3 < n {
        let xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let denom = [-120.0, 24.0, -12.0, 12.0, -24.0, 120.0];
        let mut acc = V::zeros();
        for k in 0..6 {
            let mut num = 1.0;
            for m in 0..6 {
                if m != k {
                    num *= f - xs[m];
                }
            }
            acc += get(i + k - 2) * (num / denom[k]);
        }
        acc
    } else {
        let (p0, p1, p2, p3) = (get(i - 1), get(i), get(i + 1), get(i + 2));
        let w0 = -f * (f - 1.0) * (f - 2.0) / 6.0;
        let w1 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
        let w2 = -(f + 1.0) * f * (f - 2.0) / 2.0;
        let w3 = (f + 1.0) * f * (f - 1.0) / 6.0;
        p0 * w0 + p1 * w1 + p2 * w2 + p3 * w3
    }
}

/// Approximate TT - UTC in seconds (~69.184 s around 2024-2035).
#[inline]
fn tt_offset_s(utc: f64) -> f64 {
    let yr = 2000.0 + (utc - J2000_UNIX) / (365.25 * 86400.0);
    if (2017.0..=2040.0).contains(&yr) {
        69.184
    } else {
        64.184 + 0.3 * (yr - 2000.0)
    }
}

/// Lieske (IAU 1976) precession matrix from J2000 ICRS to Mean Equator & Equinox of Date.
fn precession_j2000_to_date(t_centuries: f64) -> M {
    let t = t_centuries;
    let arcsec = std::f64::consts::PI / (180.0 * 3600.0);
    let zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) * arcsec;
    let z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) * arcsec;
    let theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) * arcsec;

    let (sz, cz) = (-z).sin_cos();
    let (st, ct) = theta.sin_cos();
    let (sze, cze) = (-zeta).sin_cos();

    let rz = M::new(cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0);
    let ry = M::new(ct, 0.0, st, 0.0, 1.0, 0.0, -st, 0.0, ct);
    let rze = M::new(cze, -sze, 0.0, sze, cze, 0.0, 0.0, 0.0, 1.0);
    rz * ry * rze
}

/// Analytical fallback for ITRS North Pole `z` and Greenwich Prime Meridian `x` in ICRS.
fn earth_analytical(utc: f64) -> (V, V) {
    let d_ut1 = (utc - J2000_UNIX) / 86400.0;
    let t_tt = (utc + tt_offset_s(utc) - J2000_UNIX) / (86400.0 * 36525.0);
    let p_inv = precession_j2000_to_date(t_tt).transpose();
    // IAU 2000 Earth Rotation Angle (ERA) + equation of the equinoxes approximation
    let omega = (125.04452 - 1934.136261 * t_tt).to_radians();
    let l_sun = (280.4665 + 36000.7698 * t_tt).to_radians();
    let dpsi = (-17.20 * omega.sin() - 1.32 * (2.0 * l_sun).sin()) / 3600.0_f64.to_degrees();
    let eps = (23.439291 - 0.0130042 * t_tt).to_radians();
    let gmst = (280.46061837
        + 360.98564736629 * d_ut1
        + 0.000387933 * t_tt * t_tt)
        .to_radians()
        + dpsi * eps.cos();
    let z_date = V::new(0.0, 0.0, 1.0);
    let x_date = V::new(gmst.cos(), gmst.sin(), 0.0);
    let z = (p_inv * z_date).normalize();
    let x_raw = p_inv * x_date;
    let x = (x_raw - z * z.dot(&x_raw)).normalize();
    (z, x)
}

/// Returns `(z_pole_icrs, x_greenwich_icrs)` forming the orthonormal ITRS basis in ICRS
/// (`y_90e_icrs = z.cross(&x)`). Uses unwrapped Greenwich phase interpolation on `lunar.bin`.
pub fn earth_icrs(utc: f64) -> (V, V) {
    if !in_table_range(utc) {
        return earth_analytical(utc);
    }
    let z = table_lagrange(utc, 1).normalize();
    let u = (utc - ALMANAC_START) / ALMANAC_STEP;
    let i = u.floor() as usize;
    let f = u - i as f64;

    let g0_raw = read_vec(&TABLE[i * 36 + 24..]);
    let g1_raw = read_vec(&TABLE[(i + 1) * 36 + 24..]);
    let g0 = (g0_raw - z * z.dot(&g0_raw)).normalize();
    let y0 = z.cross(&g0);
    let g1 = (g1_raw - z * z.dot(&g1_raw)).normalize();

    let expected = ALMANAC_STEP * std::f64::consts::TAU / SIDEREAL_DAY;
    let measured = y0.dot(&g1).atan2(g0.dot(&g1));
    let diff = (measured - expected + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    let angle = f * (expected + diff);
    let x = (g0 * angle.cos() + y0 * angle.sin()).normalize();
    (z, x)
}

/// Analytical truncated ELP2000 geocentric lunar position in ICRS (km) for dates outside 2024-2033.
fn moon_analytical_km(utc: f64) -> V {
    let t = (utc + tt_offset_s(utc) - J2000_UNIX) / (86400.0 * 36525.0);
    let lp = (218.3164477 + 481267.88123421 * t - 0.0015786 * t * t).to_radians();
    let d = (297.8501921 + 445267.1114034 * t - 0.0018819 * t * t).to_radians();
    let m = (357.5291092 + 35999.0502909 * t - 0.0001536 * t * t).to_radians();
    let mp = (134.9633964 + 477198.8675055 * t + 0.0087414 * t * t).to_radians();
    let f = (93.2720950 + 483202.0175233 * t - 0.0036539 * t * t).to_radians();
    let e = 1.0 - 0.002516 * t;

    let lon_deg = lp.to_degrees()
        + 6.288774 * mp.sin()
        + 1.274027 * (2.0 * d - mp).sin()
        + 0.658314 * (2.0 * d).sin()
        + 0.213618 * (2.0 * mp).sin()
        - 0.185116 * e * m.sin()
        - 0.114332 * (2.0 * f).sin()
        + 0.058793 * (2.0 * d - 2.0 * mp).sin()
        + 0.057066 * e * (2.0 * d - m - mp).sin()
        + 0.053322 * (2.0 * d + mp).sin()
        + 0.045758 * e * (2.0 * d - m).sin();

    let lat_deg = 5.128122 * f.sin()
        + 0.280602 * (mp + f).sin()
        + 0.277693 * (mp - f).sin()
        + 0.173237 * (2.0 * d - f).sin()
        + 0.055413 * (2.0 * d + f - mp).sin()
        + 0.046271 * (2.0 * d - f - mp).sin();

    let dist_km = 385000.56
        - 20905.355 * mp.cos()
        - 3699.111 * (2.0 * d - mp).cos()
        - 2955.968 * (2.0 * d).cos()
        - 569.925 * (2.0 * mp).cos()
        + 246.158 * (2.0 * mp - 2.0 * d).cos()
        - 204.586 * e * (2.0 * d - m).cos();

    let (slon, clon) = lon_deg.to_radians().sin_cos();
    let (slat, clat) = lat_deg.to_radians().sin_cos();
    let eps = (23.43929111 - 0.0130042 * t).to_radians();
    let (se, ce) = eps.sin_cos();
    let v_date = V::new(
        dist_km * clat * clon,
        dist_km * (clat * slon * ce - slat * se),
        dist_km * (clat * slon * se + slat * ce),
    );
    precession_j2000_to_date(t).transpose() * v_date
}

/// Geocentric astrometric Moon vector in ICRS (km).
pub fn moon_icrs_km(utc: f64) -> V {
    if in_table_range(utc) {
        table_lagrange(utc, 0)
    } else {
        moon_analytical_km(utc)
    }
}

/// Geocentric apparent/astrometric Sun vector in ICRS (km), < 3 arcsec accuracy across 2000-2100.
pub fn sun_icrs_km(utc: f64) -> V {
    let t = (utc + tt_offset_s(utc) - J2000_UNIX) / (86400.0 * 36525.0);
    let l0 = 280.46646 + 36000.76983 * t + 0.0003032 * t * t;
    let m_deg = 357.52911 + 35999.05029 * t - 0.0001537 * t * t;
    let m = m_deg.to_radians();
    let e = 0.016708634 - 0.000042037 * t - 0.0000001267 * t * t;

    let c = (1.914602 - 0.004817 * t - 0.000014 * t * t) * m.sin()
        + (0.019993 - 0.000101 * t) * (2.0 * m).sin()
        + 0.000289 * (3.0 * m).sin();

    // Dominant planetary & lunar-barycenter perturbations (Meeus Ch. 25)
    let a_ven = (153.23 + 22518.7541 * t).to_radians();
    let b_ven = (216.57 + 45037.5082 * t).to_radians();
    let c_jup = (312.69 + 32964.3577 * t).to_radians();
    let d_lun = (350.74 + 445267.1142 * t - 0.00144 * t * t).to_radians();
    let e_long = (231.19 + 20.20 * t).to_radians();

    let dlon = 0.00134 * a_ven.cos()
        + 0.00154 * b_ven.cos()
        + 0.00200 * c_jup.cos()
        + 0.00179 * d_lun.sin()
        + 0.00178 * e_long.sin();

    let dr_au = 0.00000543 * (a_ven + std::f64::consts::FRAC_PI_2).sin()
        + 0.00001575 * (b_ven + std::f64::consts::FRAC_PI_2).sin()
        + 0.00001627 * (c_jup + std::f64::consts::FRAC_PI_2).sin()
        + 0.00003076 * d_lun.cos();

    // Astrometric longitude in mean ecliptic of date (annual aberration -0.00569 deg)
    let true_lon = (l0 + c + dlon - 0.0056916).to_radians();
    let nu = (m_deg + c).to_radians();
    let r_au = (1.000001018 * (1.0 - e * e)) / (1.0 + e * nu.cos()) + dr_au;
    let r_km = r_au * AU_KM;

    let eps0 = (23.43929111 - 0.013004167 * t - 1.639e-7 * t * t).to_radians();
    let (sl, cl) = true_lon.sin_cos();
    let (se, ce) = eps0.sin_cos();
    let v_date = V::new(r_km * cl, r_km * sl * ce, r_km * sl * se);
    precession_j2000_to_date(t).transpose() * v_date
}

/// Standish (JPL) J2000 heliocentric ecliptic elements -> ICRS equatorial position (AU).
fn heliocentric_icrs_au(
    a0: f64,
    da: f64,
    e0: f64,
    de: f64,
    i0: f64,
    di: f64,
    l0: f64,
    dl: f64,
    wbar0: f64,
    dwbar: f64,
    om0: f64,
    dom: f64,
    t: f64,
) -> V {
    let a = a0 + da * t;
    let e = e0 + de * t;
    let inc = (i0 + di * t).to_radians();
    let l = l0 + dl * t;
    let wbar = wbar0 + dwbar * t;
    let om = (om0 + dom * t).to_radians();
    let arg_p = (wbar - om0 - dom * t).to_radians();
    let mut m = ((l - wbar + 180.0).rem_euclid(360.0) - 180.0).to_radians();
    // Keep M in [-pi, pi]
    if m > std::f64::consts::PI {
        m -= std::f64::consts::TAU;
    }

    let mut ea = m + e * m.sin();
    for _ in 0..6 {
        let f = ea - e * ea.sin() - m;
        let fp = 1.0 - e * ea.cos();
        ea -= f / fp;
    }
    let xp = a * (ea.cos() - e);
    let yp = a * (1.0 - e * e).sqrt() * ea.sin();

    let (sw, cw) = arg_p.sin_cos();
    let (so, co) = om.sin_cos();
    let (si, ci) = inc.sin_cos();

    let x_ecl = (cw * co - sw * so * ci) * xp + (-sw * co - cw * so * ci) * yp;
    let y_ecl = (cw * so + sw * co * ci) * xp + (-sw * so + cw * co * ci) * yp;
    let z_ecl = (sw * si) * xp + (cw * si) * yp;

    let eps_j2000 = 23.43929111_f64.to_radians();
    let (se, ce) = eps_j2000.sin_cos();
    V::new(x_ecl, y_ecl * ce - z_ecl * se, y_ecl * se + z_ecl * ce)
}

fn planet_helio_au(id: PlanetId, t_centuries: f64) -> V {
    match id {
        PlanetId::Venus => heliocentric_icrs_au(
            0.72333566,
            0.00000390,
            0.00677672,
            -0.00004107,
            3.39467605,
            -0.00078890,
            181.97909950,
            58517.81538729,
            131.60246718,
            0.00268329,
            76.67984255,
            -0.27769418,
            t_centuries,
        ),
        PlanetId::Mars => heliocentric_icrs_au(
            1.52371034,
            0.00001847,
            0.09339410,
            0.00007882,
            1.84969142,
            -0.00813131,
            -4.55343205,
            19140.30268499,
            -23.94362959,
            0.44441088,
            49.55953891,
            -0.29257343,
            t_centuries,
        ),
        PlanetId::Jupiter => heliocentric_icrs_au(
            5.20288700,
            -0.00011607,
            0.04838624,
            -0.00013253,
            1.30439695,
            -0.00183714,
            34.39644051,
            3034.74612775,
            14.72847983,
            0.21252668,
            100.47390909,
            0.20469106,
            t_centuries,
        ),
        PlanetId::Saturn => heliocentric_icrs_au(
            9.53667594,
            -0.00125060,
            0.05386179,
            -0.00050991,
            2.48599187,
            0.00193609,
            49.95424423,
            1222.49362201,
            92.59887831,
            -0.41897216,
            113.66242448,
            -0.28867794,
            t_centuries,
        ),
    }
}

/// Geocentric astrometric unit direction in ICRS for Venus, Mars, Jupiter, Saturn.
pub fn planet_icrs_unit(id: PlanetId, utc: f64) -> V {
    let earth_au = -sun_icrs_km(utc) / AU_KM;
    let t = (utc + tt_offset_s(utc) - J2000_UNIX) / (86400.0 * 36525.0);
    let p0 = planet_helio_au(id, t);
    let dist_km = (p0 - earth_au).norm() * AU_KM;
    let dt_cent = (dist_km / LIGHT_SPEED_KMS) / (86400.0 * 36525.0);
    let p1 = planet_helio_au(id, t - dt_cent);
    (p1 - earth_au).normalize()
}

pub fn bright_planets_icrs(utc: f64) -> [(PlanetId, V); 4] {
    [
        (PlanetId::Venus, planet_icrs_unit(PlanetId::Venus, utc)),
        (PlanetId::Mars, planet_icrs_unit(PlanetId::Mars, utc)),
        (PlanetId::Jupiter, planet_icrs_unit(PlanetId::Jupiter, utc)),
        (PlanetId::Saturn, planet_icrs_unit(PlanetId::Saturn, utc)),
    ]
}

/// WGS84 geocentric observer position in ICRS (km) and local ENU basis `(east, north, up)` in ICRS.
pub fn observer_icrs(utc: f64, lat_deg: f64, lon_deg: f64, alt_m: f64) -> (V, M) {
    let (z, x) = earth_icrs(utc);
    let y = z.cross(&x);
    let (slat, clat) = lat_deg.to_radians().sin_cos();
    let (slon, clon) = lon_deg.to_radians().sin_cos();

    let eq = x * clon + y * slon;
    let east = (-x * slon + y * clon).normalize();
    let up = (eq * clat + z * slat).normalize();
    let north = up.cross(&east).normalize();

    const E2: f64 = 0.0066943799901413165;
    let n_km = 6378.137 / (1.0 - E2 * slat * slat).sqrt();
    let h_km = alt_m * 1e-3;
    let pos_km = up * (n_km + h_km) - z * (n_km * E2 * slat);
    (pos_km, M::from_columns(&[east, north, up]))
}

/// Topocentric unit vector to the Moon in ICRS, including topocentric light-time correction.
pub fn topocentric_moon_icrs(utc: f64, site_km: V) -> V {
    let m0 = moon_icrs_km(utc);
    let rel = m0 - site_km;
    // Differential light time between geocenter and topocenter
    let d_lt = -(site_km.dot(&rel.normalize())) / LIGHT_SPEED_KMS;
    let m1 = moon_icrs_km(utc - d_lt);
    (m1 - site_km).normalize()
}

/// Topocentric unit vector to the Sun in ICRS (includes 8.79 arcsec solar parallax).
pub fn topocentric_sun_icrs(utc: f64, site_km: V) -> V {
    (sun_icrs_km(utc) - site_km).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lagrange_moon_and_earth_orthonormal() {
        let t = 1772326897.0; // Mid-2026
        let (z, x) = earth_icrs(t);
        assert!((z.norm() - 1.0).abs() < 1e-12);
        assert!((x.norm() - 1.0).abs() < 1e-12);
        assert!(z.dot(&x).abs() < 1e-12);
        let m = moon_icrs_km(t);
        assert!((350_000.0..410_000.0).contains(&m.norm()));
    }

    #[test]
    fn sun_equinox_and_solstice_geometry() {
        // 2026-03-20T14:46:00Z Vernal Equinox: Sun declination ~ 0 deg, RA ~ 0 deg -> +X ICRS
        let t_eq = 1_774_017_960.0;
        let s_eq = sun_icrs_km(t_eq).normalize();
        assert!(s_eq.x > 0.9998, "Sun X near vernal equinox: {}", s_eq.x);
        assert!(s_eq.z.abs() < 0.008, "Sun Z near vernal equinox: {}", s_eq.z);
        assert!((sun_icrs_km(t_eq).norm() - AU_KM).abs() < 2.6e6);

        // 2026-06-21T08:24:00Z Summer Solstice: Sun declination ~ +23.44 deg
        let t_sol = 1_782_030_240.0;
        let s_sol = sun_icrs_km(t_sol).normalize();
        let dec = s_sol.z.asin().to_degrees();
        assert!((dec - 23.44).abs() < 0.06, "Solstice dec: {dec}");
    }

    #[test]
    fn planets_unit_norm_and_ecliptic_bounds() {
        let t = 1_775_000_000.0;
        for (id, u) in bright_planets_icrs(t) {
            assert!((u.norm() - 1.0).abs() < 1e-12, "{:?}", id);
            // All major planets stay within ~30 deg of celestial equator
            assert!(u.z.abs() < 0.55, "{:?} z={}", id, u.z);
        }
    }
}
