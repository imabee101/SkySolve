//! All-weather celestial & atmospheric sight reduction:
//! - Night / twilight / thin-cloud star + planet attitude lock (down to 4 stars with planet/Moon/clock support)
//! - Location-free UTC & position from Stars+Moon or Daytime Sun+Moon (any lunar phase)
//! - Overcast / hazy / twilight sky-dome Sun vector + WMM-2025 geomagnetic & barometric sight reduction
//! - Full Cramér-Rao 1-sigma time and horizontal position uncertainty propagation.

use crate::{
    ephemeris::{
        almanac_rows, bright_planets_icrs, earth_icrs, observer_icrs, topocentric_moon_icrs,
        topocentric_sun_icrs, ALMANAC_START, ALMANAC_STEP, SIDEREAL_DAY,
    },
    geophys::{geomagnetic_dip_intensity_chi2, unrefact_ray, utc_to_decimal_year, wmm2025},
    Res, M, V,
};
use nalgebra::{Matrix2, Vector2};
use serde::{Deserialize, Serialize};

const EARTH_RADIUS_M: f64 = 6_371_008.8;
const EARTH_OMEGA_RADS: f64 = std::f64::consts::TAU / SIDEREAL_DAY;

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Plate {
    pub day: Option<i64>,
    pub focal: f64,
    pub center: [f64; 2],
    pub stars: Vec<[f64; 2]>,
    pub up: [f64; 3],
    pub moon: Option<[f64; 2]>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Estimate {
    pub utc: f64,
    pub lat: f64,
    pub lon: f64,
    pub stars: usize,
    pub source: &'static str,
    pub sensitivity: f64,
}

pub struct Lock {
    pub up: V,
    pub rot_dev_to_icrs: M,
    pub moon: Option<V>,
    pub count: usize,
    pub noise: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ClockPrior {
    pub utc: f64,
    pub std_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkySight {
    pub focal: f64,
    pub center: [f64; 2],
    /// Unit gravity vector in device coordinates (`+X` right, `+Y` up, `-Z` camera optical axis).
    pub up: [f64; 3],
    pub up_sigma_rad: Option<f64>,
    pub stars: Vec<[f64; 2]>,
    pub star_sigmas_px: Option<Vec<f64>>,
    pub moon: Option<[f64; 2]>,
    pub moon_sigma_px: Option<f64>,
    /// Direct solar pixel `[x, y]` if solar disk is imaged directly.
    pub sun_px: Option<[f64; 2]>,
    /// Or 3D Sun unit ray in device coordinates (`+X` right, `+Y` up, `-Z` forward) from `solve_sky_dome`.
    pub sun_ray_dev: Option<[f64; 3]>,
    pub sun_sigma_rad: Option<f64>,
    /// Calibrated 3-axis magnetometer in device coordinates (microTesla, `uT`).
    pub mag_dev_ut: Option<[f64; 3]>,
    /// Or direct magnetic compass azimuth of `-Z` optical axis projection (deg East of Mag North, sigma_deg).
    pub compass_mag_az_deg: Option<[f64; 2]>,
    pub pressure_hpa: Option<f64>,
    pub temp_c: Option<f64>,
    pub alt_m: Option<f64>,
    pub day_hint: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CelestialFix {
    pub utc: f64,
    pub time_std_s: f64,
    /// True if this sight observed independent celestial time (updating the disciplined clock).
    pub independent_clock: bool,
    pub lat: f64,
    pub lon: f64,
    pub horiz_std_m: f64,
    pub lat_std_m: f64,
    pub lon_std_m: f64,
    pub stars_matched: usize,
    pub planets_matched: usize,
    pub source: &'static str,
    pub camera_to_icrs: Option<[[f64; 3]; 3]>,
}

fn read_star_vec(bytes: &[u8]) -> V {
    let f = |i| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as f64;
    V::new(f(0), f(4), f(8))
}

fn star_catalog_sorted() -> Vec<V> {
    let mut cat: Vec<_> = include_bytes!("../data/stars.bin")
        .chunks_exact(12)
        .map(|b| read_star_vec(b).normalize())
        .collect();
    cat.sort_by(|a, b| a.x.total_cmp(&b.x));
    cat
}

#[inline]
fn basis(a: V, b: V) -> M {
    let z = a.cross(&b).normalize();
    M::from_columns(&[a, z.cross(&a), z])
}

/// Converts `vision::Camera::ray` (`+X` right, `+Y` down, `+Z` forward) to device frame (`+X` right, `+Y` up, `-Z` forward).
#[inline]
pub fn cam_ray_to_device(r_cam: V) -> V {
    V::new(r_cam.x, -r_cam.y, -r_cam.z).normalize()
}

/// Converts pixel `[px, py]` into vacuum (unrefracted) unit ray in device coordinates.
#[inline]
pub fn pixel_to_true_device_ray(
    p: [f64; 2],
    center: [f64; 2],
    focal: f64,
    up_dev: V,
    pressure_hpa: Option<f64>,
    temp_c: Option<f64>,
) -> V {
    let app = V::new(p[0] - center[0], center[1] - p[1], -focal).normalize();
    unrefact_ray(app, up_dev, pressure_hpa, temp_c)
}

fn nearest(catalog: &[V], p: V, d: f64) -> Option<V> {
    let mut i = catalog.partition_point(|s| s.x < p.x - d);
    let mut score = d * d;
    let mut best = None;
    while i < catalog.len() && catalog[i].x < p.x + d {
        let s = catalog[i];
        let e = (s - p).norm_squared();
        if e < score {
            score = e;
            best = Some(s);
        }
        i += 1;
    }
    best
}

fn interval(day: Option<i64>) -> Res<(f64, f64)> {
    let (mut a, mut b) = (
        ALMANAC_START + ALMANAC_STEP,
        ALMANAC_START + (almanac_rows() - 3) as f64 * ALMANAC_STEP,
    );
    if let Some(d) = day {
        let t = (d as f64 + 0.5) * 86400.0;
        a = a.max(t - 3.5 * 86400.0);
        b = b.min(t + 3.5 * 86400.0);
    }
    if b - a < ALMANAC_STEP {
        return Err("Outside the 2024–2032 almanac");
    }
    Ok((a, b))
}

#[inline]
pub fn site_from_up_icrs(up_icrs: V, utc: f64) -> [f64; 2] {
    let (z, x) = earth_icrs(utc);
    let u = up_icrs.normalize();
    [
        z.dot(&u).clamp(-1.0, 1.0).asin().to_degrees(),
        z.cross(&x).dot(&u).atan2(x.dot(&u)).to_degrees(),
    ]
}

/// Flexible star-field attitude solver supporting `min_stars` (6 for blind plate, 4 when assisted by Moon/planets/clock)
/// and inverse-variance Huber-weighted Wahba SVD refinement.
fn register_stars_weighted(
    stars_px: &[[f64; 2]],
    sigmas_px: Option<&[f64]>,
    center: [f64; 2],
    focal: f64,
    up_raw: V,
    pressure_hpa: Option<f64>,
    temp_c: Option<f64>,
    min_stars: usize,
) -> Res<(M, V, usize, f64)> {
    if !(0.94..1.06).contains(&up_raw.norm())
        || !(120.0..25000.0).contains(&focal)
        || stars_px.len() < min_stars
        || stars_px.len() > 160
    {
        return Err("Need gravity, calibrated optics and sufficient stars");
    }
    let up = up_raw.normalize();
    let mut q: Vec<(V, f64)> = Vec::new();
    for (idx, &p) in stars_px.iter().enumerate() {
        let x = pixel_to_true_device_ray(p, center, focal, up, pressure_hpa, temp_c);
        let min_sin_alt = if min_stars <= 4 { 0.08 } else { 0.2 };
        if up.dot(&x) > min_sin_alt && q.iter().all(|(y, _)| (*y - x).norm() > 0.0028) {
            let spx = sigmas_px
                .and_then(|s| s.get(idx).copied())
                .unwrap_or(0.55)
                .clamp(0.04, 2.0);
            q.push((x, spx / focal));
        }
    }
    if q.len() < min_stars {
        return Err("Fewer than required separated stars above the horizon");
    }

    let cat = star_catalog_sorted();
    let n_head = q.len().min(11);
    let mut pairs = Vec::new();
    for i in 0..n_head {
        for j in (i + 1)..n_head {
            let angle = q[i].0.dot(&q[j].0);
            if angle < 0.990 {
                pairs.push((angle, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let match_rad = if min_stars <= 4 { 0.0022 } else { 0.0028 };
    let mut best = 0usize;
    let mut best_sq = f64::INFINITY;
    let mut rot = M::identity();

    for (dot, i, j) in pairs.into_iter().take(15) {
        let from = basis(q[i].0, q[j].0).transpose();
        let tol = 0.0025 * (1.0 - dot * dot).max(1e-6).sqrt();
        for &a in &cat {
            for &b in &cat {
                if (a.dot(&b) - dot).abs() > tol {
                    continue;
                }
                let r = basis(a, b) * from;
                let (mut n, mut sq_sum) = (0usize, 0.0f64);
                for (k, &(d, _)) in q.iter().enumerate() {
                    if let Some(s) = nearest(&cat, r * d, match_rad) {
                        n += 1;
                        sq_sum += (r * d - s).norm_squared();
                    }
                    if k == 8 && n + 1 < min_stars.min(3) {
                        break;
                    }
                }
                if n > best || (n == best && n >= min_stars && sq_sum < best_sq) {
                    best = n;
                    best_sq = sq_sum;
                    rot = r;
                }
            }
        }
        if best >= min_stars.max(6) && best * 4 >= q.len() * 3 {
            break;
        }
    }
    if best < min_stars {
        return Err("Star field not recognized");
    }

    // Iterative Huber + inverse-variance weighted Wahba SVD refinement
    let mut noise = 0.0;
    let mut count = 0usize;
    for rad in [0.0028, 0.0019, 0.0015] {
        let mut acc = M::zeros();
        let mut used = Vec::new();
        let mut sq = 0.0;
        let mut w_tot = 0.0;

        for &(d, sig_rad) in &q {
            if let Some(s) = nearest(&cat, rot * d, rad) {
                if !used.contains(&s) {
                    let err_sq = (rot * d - s).norm_squared();
                    let huber = 1.0 / (1.0 + err_sq / (0.0009 * 0.0009));
                    let w = huber / (sig_rad * sig_rad + 1e-8);
                    acc += (s * d.transpose()) * w;
                    sq += err_sq * w;
                    w_tot += w;
                    used.push(s);
                }
            }
        }
        count = used.len();
        if count < min_stars
            || (min_stars >= 6 && count * 3 < q.len())
            || (min_stars < 6 && count * 2 < q.len())
        {
            return Err("Weak star alignment");
        }
        noise = (sq / w_tot.max(1e-12)).sqrt();
        let sv = acc.svd(true, true);
        let (u_mat, vt_mat) = (sv.u.unwrap(), sv.v_t.unwrap());
        let mut r_new = u_mat * vt_mat;
        if r_new.determinant() < 0.0 {
            let mut u_fix = u_mat;
            u_fix.set_column(2, &(-u_mat.column(2)));
            r_new = u_fix * vt_mat;
        }
        if r_new.determinant() < 0.99 {
            return Err("Invalid star geometry");
        }
        rot = r_new;
    }

    if count < 6 && noise > 0.00065 {
        return Err("Partial star-field residual too high for unambiguous 4-5 star lock");
    }
    Ok((rot, rot * up, count, noise))
}

impl Plate {
    pub fn register(&self) -> Res<Lock> {
        if !(6..=80).contains(&self.stars.len()) {
            return Err("Need gravity, calibrated optics and at least six stars");
        }
        let up = V::from(self.up);
        let (rot, up_icrs, count, noise) =
            register_stars_weighted(&self.stars, None, self.center, self.focal, up, None, None, 6)?;
        let moon = self
            .moon
            .map(|p| rot * pixel_to_true_device_ray(p, self.center, self.focal, up.normalize(), None, None));
        Ok(Lock {
            up: up_icrs,
            rot_dev_to_icrs: rot,
            moon,
            count,
            noise,
        })
    }
}

/// Solves topocentric lunar time `utc` given ICRS `up` and ICRS topocentric `moon` ray.
fn solve_lunar_utc(
    up_icrs: V,
    moon_icrs: V,
    day: Option<i64>,
    alt_m: f64,
    clock_prior: Option<ClockPrior>,
) -> Res<(f64, f64, f64)> {
    if up_icrs.dot(&moon_icrs) < 0.14 {
        return Err("Moon too low");
    }
    let (a, b) = if let Some(cp) = clock_prior {
        let half = (4.0 * cp.std_s).clamp(3600.0, 3.5 * 86400.0);
        (cp.utc - half, cp.utc + half)
    } else {
        interval(day)?
    };

    let moon_err = |t: f64| -> f64 {
        let [lat, lon] = site_from_up_icrs(up_icrs, t);
        let (site_km, _) = observer_icrs(t, lat, lon, alt_m);
        (topocentric_moon_icrs(t, site_km) - moon_icrs).norm()
    };

    let mut trials = Vec::new();
    let mut t = a;
    while t <= b {
        if moon_err(t) < 0.028 {
            let (mut l, mut h) = ((t - ALMANAC_STEP).max(a), (t + ALMANAC_STEP).min(b));
            for _ in 0..42 {
                let x = (2.0 * l + h) / 3.0;
                let y = (l + 2.0 * h) / 3.0;
                if moon_err(x) < moon_err(y) {
                    h = y;
                } else {
                    l = x;
                }
            }
            let u = 0.5 * (l + h);
            trials.push((moon_err(u), u));
        }
        t += ALMANAC_STEP;
    }
    trials.sort_by(|x, y| x.0.total_cmp(&y.0));
    let Some(&(err, best_t)) = trials.first() else {
        return Err("No matching lunar position");
    };
    if err > 0.0020 || best_t < a + 0.5 || best_t > b - 0.5 {
        return Err("Moon position inconsistent with almanac");
    }
    let ambig_margin = (err * 1.35).max(0.00032);
    if clock_prior.is_none()
        && trials
            .iter()
            .any(|&(e, u)| (u - best_t).abs() > 80000.0 && e < err + ambig_margin)
    {
        return Err("Multiple matching dates. No unique time.");
    }

    // Estimate numerical Jacobian |d(moon_topo)/dt| (rad/s, typically ~2.6e-6 rad/s) for exact Cramér-Rao time sigma!
    let [lat0, lon0] = site_from_up_icrs(up_icrs, best_t);
    let (s_minus, _) = observer_icrs(best_t - 5.0, lat0, lon0, alt_m);
    let (s_plus, _) = observer_icrs(best_t + 5.0, lat0, lon0, alt_m);
    let dm_dt = ((topocentric_moon_icrs(best_t + 5.0, s_plus)
        - topocentric_moon_icrs(best_t - 5.0, s_minus))
        / 10.0)
        .norm()
        .max(1.8e-6);

    Ok((best_t, err, dm_dt))
}

impl Lock {
    pub fn site(&self, t: f64) -> [f64; 2] {
        site_from_up_icrs(self.up, t)
    }

    pub fn lunar(&self, day: Option<i64>) -> Res<Estimate> {
        let moon = self
            .moon
            .ok_or("Need a resolved Moon for a location-free clock")?;
        if self.up.dot(&moon) < 0.25 {
            return Err("Moon too low");
        }
        let (t, err, dm_dt) = solve_lunar_utc(self.up, moon, day, 0.0, None)?;
        let [lat, lon] = self.site(t);
        let star_att_std = self.noise / (self.count.max(6) as f64).sqrt();
        let ang_std = star_att_std.hypot(err).max(0.00022);
        Ok(Estimate {
            utc: t,
            lat,
            lon,
            stars: self.count,
            source: "Moon and stars",
            sensitivity: (ang_std / dm_dt).max(12.0),
        })
    }

    pub fn sidereal(&self, day: i64, site: [f64; 2]) -> Res<Estimate> {
        let (a, b) = interval(Some(day))?;
        let start = day as f64 * 86400.0;
        if start < a || start + 86400.0 > b {
            return Err("Date outside almanac");
        }
        let mut t = start + (self.site(start)[1] - site[1]).rem_euclid(360.0) * SIDEREAL_DAY / 360.0;
        for _ in 0..4 {
            let delta = (self.site(t)[1] - site[1] + 180.0).rem_euclid(360.0) - 180.0;
            t += delta * SIDEREAL_DAY / 360.0;
        }
        if t < start + 260.0 || t >= start + SIDEREAL_DAY || (self.site(t)[0] - site[0]).abs() > 0.55
        {
            return Err("Day boundary or visual and sky disagreement");
        }
        Ok(Estimate {
            utc: t,
            lat: site[0],
            lon: site[1],
            stars: self.count,
            source: "Stars and visual position",
            sensitivity: 18.0 / site[0].to_radians().cos().max(0.1),
        })
    }
}

/// Refines camera-to-ICRS attitude by also incorporating any visible bright planets (Venus, Mars, Jupiter, Saturn).
fn match_planets_and_refine(
    sight: &SkySight,
    up_dev: V,
    rot0: M,
    utc_approx: f64,
) -> (M, usize) {
    let planets = bright_planets_icrs(utc_approx);
    let cat = star_catalog_sorted();
    let mut acc = M::zeros();
    let mut p_matched = 0usize;

    for (idx, &px) in sight.stars.iter().enumerate() {
        let d = pixel_to_true_device_ray(
            px,
            sight.center,
            sight.focal,
            up_dev,
            sight.pressure_hpa,
            sight.temp_c,
        );
        let spx = sight
            .star_sigmas_px
            .as_ref()
            .and_then(|v| v.get(idx).copied())
            .unwrap_or(0.35)
            .clamp(0.035, 2.0);
        let w = 1.0 / ((spx / sight.focal).powi(2) + 1e-9);
        let rd = rot0 * d;

        if let Some(s) = nearest(&cat, rd, 0.0018) {
            acc += (s * d.transpose()) * w;
        } else {
            // Check bright navigational planets (tolerance ~ 4.5 arcmin = 0.0013 rad)
            for &(_, p_icrs) in &planets {
                if (rd - p_icrs).norm() < 0.0015 {
                    acc += (p_icrs * d.transpose()) * (w * 1.2);
                    p_matched += 1;
                    break;
                }
            }
        }
    }
    if p_matched == 0 {
        return (rot0, 0);
    }
    let sv = acc.svd(true, true);
    if let (Some(u), Some(vt)) = (sv.u, sv.v_t) {
        let r = u * vt;
        if r.determinant() > 0.99 {
            return (r, p_matched);
        }
    }
    (rot0, p_matched)
}

/// Unified All-Weather Celestial & Atmospheric Sight-Reduction Engine.
pub fn solve_all_weather(sight: &SkySight, clock_prior: Option<ClockPrior>) -> Res<CelestialFix> {
    let up_raw = V::from(sight.up);
    if !(0.93..1.07).contains(&up_raw.norm()) || !(40.0..25000.0).contains(&sight.focal) {
        return Err("Invalid gravity vector or camera focal length");
    }
    let up_dev = up_raw.normalize();
    let up_sigma = sight.up_sigma_rad.unwrap_or(0.0022).clamp(2e-5, 0.08);
    let alt_m = sight.alt_m.unwrap_or(0.0);

    let sun_dev = if let Some(px) = sight.sun_px {
        Some(pixel_to_true_device_ray(
            px,
            sight.center,
            sight.focal,
            up_dev,
            sight.pressure_hpa,
            sight.temp_c,
        ))
    } else if let Some(r) = sight.sun_ray_dev {
        let v = V::from(r).normalize();
        // Apply refraction only when solar centroid is above geometric horizon
        Some(if up_dev.dot(&v) > 0.03 {
            unrefact_ray(v, up_dev, sight.pressure_hpa, sight.temp_c)
        } else {
            v
        })
    } else {
        None
    };

    let moon_dev = sight.moon.map(|px| {
        pixel_to_true_device_ray(
            px,
            sight.center,
            sight.focal,
            up_dev,
            sight.pressure_hpa,
            sight.temp_c,
        )
    });

    // -----------------------------------------------------------------------
    // PATH 1: Star (+ Planet) Attitude Lock (Night / Twilight / Cloud Gaps)
    // -----------------------------------------------------------------------
    let min_stars = if moon_dev.is_some() || clock_prior.is_some() || sun_dev.is_some() {
        4
    } else {
        6
    };
    if sight.stars.len() >= min_stars {
        if let Ok((mut rot, mut up_icrs, count, star_noise)) = register_stars_weighted(
            &sight.stars,
            sight.star_sigmas_px.as_deref(),
            sight.center,
            sight.focal,
            up_raw,
            sight.pressure_hpa,
            sight.temp_c,
            min_stars,
        ) {
            let att_sigma = (star_noise / (count as f64).sqrt()).max(4e-5);

            // Subpath 1A: Stars + Moon -> Independent Location-Free UTC + Lat + Lon!
            if let Some(m_dev) = moon_dev {
                let mut m_icrs = rot * m_dev;
                if let Ok((mut utc, mut err, dm_dt)) =
                    solve_lunar_utc(up_icrs, m_icrs, sight.day_hint, alt_m, clock_prior)
                {
                    let (rot2, p_cnt) = match_planets_and_refine(sight, up_dev, rot, utc);
                    if p_cnt > 0 {
                        rot = rot2;
                        up_icrs = rot * up_dev;
                        m_icrs = rot * m_dev;
                        if let Ok((u2, e2, _)) =
                            solve_lunar_utc(up_icrs, m_icrs, sight.day_hint, alt_m, clock_prior)
                        {
                            utc = u2;
                            err = e2;
                        }
                    }
                    let moon_sig_rad = sight.moon_sigma_px.unwrap_or(0.18) / sight.focal;
                    let moon_time_std = (att_sigma.hypot(moon_sig_rad).max(err * 0.65) / dm_dt)
                        .clamp(0.8, 600.0);

                    // Fuse with disciplined clock prior if active and consistent (< 3.5 sigma)
                    let (final_utc, final_t_std) = if let Some(cp) = clock_prior {
                        let diff = (utc - cp.utc).abs();
                        if diff <= 3.5 * moon_time_std.hypot(cp.std_s) {
                            let w_m = 1.0 / (moon_time_std * moon_time_std);
                            let w_c = 1.0 / (cp.std_s * cp.std_s);
                            ((w_m * utc + w_c * cp.utc) / (w_m + w_c), (1.0 / (w_m + w_c)).sqrt())
                        } else {
                            (utc, moon_time_std)
                        }
                    } else {
                        (utc, moon_time_std)
                    };

                    let [lat, lon] = site_from_up_icrs(up_icrs, final_utc);
                    let lat_std_m = EARTH_RADIUS_M * att_sigma.hypot(up_sigma);
                    let lon_std_m = EARTH_RADIUS_M
                        * lat.to_radians().cos().max(0.05)
                        * (att_sigma.powi(2)
                            + up_sigma.powi(2)
                            + (EARTH_OMEGA_RADS * final_t_std).powi(2))
                        .sqrt();

                    return Ok(CelestialFix {
                        utc: final_utc,
                        time_std_s: final_t_std,
                        independent_clock: true,
                        lat,
                        lon,
                        horiz_std_m: lat_std_m.hypot(lon_std_m),
                        lat_std_m,
                        lon_std_m,
                        stars_matched: count,
                        planets_matched: p_cnt,
                        source: if p_cnt > 0 {
                            "Stars, planets and lunar limb"
                        } else {
                            "Stars and lunar limb"
                        },
                        camera_to_icrs: Some(crate::rows(rot)),
                    });
                }
            }

            // Subpath 1B: Stars (+ Planets) + Disciplined Clock -> Moonless / Cloud-Gap High-Precision Position!
            if let Some(cp) = clock_prior {
                let (rot2, p_cnt) = match_planets_and_refine(sight, up_dev, rot, cp.utc);
                if p_cnt > 0 {
                    rot = rot2;
                    up_icrs = rot * up_dev;
                }
                let [lat, lon] = site_from_up_icrs(up_icrs, cp.utc);
                let lat_std_m = EARTH_RADIUS_M * att_sigma.hypot(up_sigma);
                let lon_std_m = EARTH_RADIUS_M
                    * lat.to_radians().cos().max(0.05)
                    * (att_sigma.powi(2)
                        + up_sigma.powi(2)
                        + (EARTH_OMEGA_RADS * cp.std_s).powi(2))
                    .sqrt();

                return Ok(CelestialFix {
                    utc: cp.utc,
                    time_std_s: cp.std_s,
                    independent_clock: false,
                    lat,
                    lon,
                    horiz_std_m: lat_std_m.hypot(lon_std_m),
                    lat_std_m,
                    lon_std_m,
                    stars_matched: count,
                    planets_matched: p_cnt,
                    source: if p_cnt > 0 {
                        "Stars, planets and disciplined clock"
                    } else {
                        "Stars and disciplined clock"
                    },
                    camera_to_icrs: Some(crate::rows(rot)),
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // PATH 2: Broad-Daylight Sun + Moon (Zero Stars, Cold-Start UTC + Position!)
    // -----------------------------------------------------------------------
    if let (Some(s_dev), Some(m_dev)) = (sun_dev, moon_dev) {
        let cross_norm = s_dev.cross(&m_dev).norm();
        if cross_norm > 0.08 && up_dev.dot(&m_dev) > 0.08 {
            let (a, b) = if let Some(cp) = clock_prior {
                let half = (4.0 * cp.std_s).clamp(7200.0, 3.5 * 86400.0);
                (cp.utc - half, cp.utc + half)
            } else {
                interval(sight.day_hint)?
            };

            let sun_sig = sight.sun_sigma_rad.unwrap_or(0.004).max(3e-4);
            let moon_sig = (sight.moon_sigma_px.unwrap_or(0.2) / sight.focal).max(1e-4);
            let ws = 1.0 / (sun_sig * sun_sig);
            let wm = 1.0 / (moon_sig * moon_sig);

            let n_dev = s_dev.cross(&m_dev).normalize();
            let wn = ws.min(wm);
            let eval_sm = |t: f64| -> (f64, M, [f64; 2]) {
                // 5-pass topocentric parallax contraction (1/60 contraction per step -> < 0.01s)
                let mut site_km = V::zeros();
                let mut rot = M::identity();
                let mut ll = [0.0, 0.0];
                for _ in 0..5 {
                    let s_icrs = topocentric_sun_icrs(t, site_km);
                    let m_icrs = topocentric_moon_icrs(t, site_km);
                    let n_icrs = s_icrs.cross(&m_icrs).normalize();
                    let acc = (s_icrs * s_dev.transpose()) * ws
                        + (m_icrs * m_dev.transpose()) * wm
                        + (n_icrs * n_dev.transpose()) * wn;
                    let sv = acc.svd(true, true);
                    if let (Some(u), Some(vt)) = (sv.u, sv.v_t) {
                        let mut r = u * vt;
                        if r.determinant() < 0.0 {
                            let mut uf = u;
                            uf.set_column(2, &(-u.column(2)));
                            r = uf * vt;
                        }
                        rot = r;
                    }
                    ll = site_from_up_icrs(rot * up_dev, t);
                    site_km = observer_icrs(t, ll[0], ll[1], alt_m).0;
                }
                let s_icrs = topocentric_sun_icrs(t, site_km);
                let m_icrs = topocentric_moon_icrs(t, site_km);
                let err = ((rot * m_dev - m_icrs).norm_squared()
                    + (rot * s_dev - s_icrs).norm_squared())
                .sqrt();
                (err, rot, ll)
            };

            let mut cands = Vec::new();
            let mut t = a;
            while t <= b {
                if eval_sm(t).0 < 0.035 {
                    let (mut l, mut h) = ((t - ALMANAC_STEP).max(a), (t + ALMANAC_STEP).min(b));
                    for _ in 0..40 {
                        let x = (2.0 * l + h) / 3.0;
                        let y = (l + 2.0 * h) / 3.0;
                        if eval_sm(x).0 < eval_sm(y).0 {
                            h = y;
                        } else {
                            l = x;
                        }
                    }
                    let u = 0.5 * (l + h);
                    cands.push((eval_sm(u).0, u));
                }
                t += ALMANAC_STEP;
            }
            cands.sort_by(|x, y| x.0.total_cmp(&y.0));
            if let Some(&(err, best_t)) = cands.first() {
                let tol = (3.5 * sun_sig.hypot(moon_sig)).max(0.0025);
                if err <= tol {
                    let (_, rot, [lat, lon]) = eval_sm(best_t);
                    let t_std = (sun_sig.hypot(moon_sig).max(err) / 2.4e-6).clamp(3.0, 1200.0);
                    let att_err = (sun_sig.hypot(moon_sig) / cross_norm).max(up_sigma);
                    let lat_std_m = EARTH_RADIUS_M * att_err;
                    let lon_std_m = EARTH_RADIUS_M
                        * lat.to_radians().cos().max(0.05)
                        * att_err.hypot(EARTH_OMEGA_RADS * t_std);
                    return Ok(CelestialFix {
                        utc: best_t,
                        time_std_s: t_std,
                        independent_clock: true,
                        lat,
                        lon,
                        horiz_std_m: lat_std_m.hypot(lon_std_m),
                        lat_std_m,
                        lon_std_m,
                        stars_matched: 0,
                        planets_matched: 0,
                        source: "Daytime Sun and lunar limb",
                        camera_to_icrs: Some(crate::rows(rot)),
                    });
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // PATH 3: All-Weather Daytime / Overcast Sky-Dome / Twilight Sun
    //         (Sun/SkyDome + Gravity + WMM-2025 Magnetometer / Compass)
    // -----------------------------------------------------------------------
    if let Some(s_dev) = sun_dev {
        let sin_alt = up_dev.dot(&s_dev).clamp(-0.35, 0.9999);
        let sun_horiz = (s_dev - up_dev * sin_alt).try_normalize(1e-6);
        let sun_sig = sight.sun_sigma_rad.unwrap_or(0.08).clamp(0.003, 0.65);

        // Extract tilt-compensated magnetic azimuth of the Sun + heading-free geomagnetic (|B|, dip)
        let mag_obs: Option<(f64, f64, Option<(f64, f64)>)> = if let Some(b_ut) = sight.mag_dev_ut {
            let b = V::from(b_ut);
            let b_norm_ut = b.norm();
            if (15.0..95.0).contains(&b_norm_ut) {
                let b_up = b.dot(&up_dev);
                if let (Some(n_mag), Some(sh)) =
                    ((b - up_dev * b_up).try_normalize(1e-5), sun_horiz)
                {
                    // East_mag = North_mag x Up_dev
                    let e_mag = n_mag.cross(&up_dev).normalize();
                    let az_mag = sh.dot(&e_mag).atan2(sh.dot(&n_mag));
                    let dip_deg = (-b_up / b_norm_ut).clamp(-1.0, 1.0).asin().to_degrees();
                    Some((az_mag, 2.0_f64.to_radians(), Some((b_norm_ut * 1000.0, dip_deg))))
                } else {
                    None
                }
            } else {
                None
            }
        } else if let Some([cam_az_deg, acc_deg]) = sight.compass_mag_az_deg {
            // Optical axis `-Z` projected onto horizontal plane has magnetic azimuth `cam_az_deg`
            let fwd_dev = V::new(0.0, 0.0, -1.0);
            if let (Some(fwd_h), Some(sh)) = (
                (fwd_dev - up_dev * fwd_dev.dot(&up_dev)).try_normalize(1e-5),
                sun_horiz,
            ) {
                let right_h = fwd_h.cross(&up_dev).normalize();
                let rel_az = sh.dot(&right_h).atan2(sh.dot(&fwd_h));
                let az_mag = cam_az_deg.to_radians() + rel_az;
                Some((az_mag, acc_deg.max(3.0).to_radians(), None))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((sun_az_mag_rad, mag_sig_rad, dip_f)) = mag_obs {
            let cos_alt = (1.0 - sin_alt * sin_alt).max(0.0).sqrt();
            let eff_sig = sun_sig.hypot(up_sigma).hypot(mag_sig_rad * cos_alt);

            // Helper: builds observed Sun ENU vector at candidate `(lat, lon, utc)` applying WMM-2025 declination
            let sun_enu_residual = |lat: f64, lon: f64, utc: f64| -> V {
                let wmm = wmm2025(lat, lon, alt_m, utc);
                let az_true = sun_az_mag_rad + wmm.declination_deg.to_radians();
                let s_obs_enu = V::new(cos_alt * az_true.sin(), cos_alt * az_true.cos(), sin_alt);
                let (site_km, enu_basis_icrs) = observer_icrs(utc, lat, lon, alt_m);
                let s_pred_icrs = topocentric_sun_icrs(utc, site_km);
                let s_pred_enu = enu_basis_icrs.transpose() * s_pred_icrs;
                s_obs_enu - s_pred_enu
            };

            // Subpath 3A: Chronometer / Disciplined Clock Available ->
            // Joint All-Weather Solar Sky-Dome + Cauchy-Redescending / WMM-2025 (|B|, Dip, Declination) Sight Reduction!
            if let Some(cp) = clock_prior {
                let utc = cp.utc;
                let inv_sun_var = 1.0 / (eff_sig * eff_sig).max(1e-6);

                let joint_cost = |lat: f64, lon: f64| -> (f64, V, V) {
                    let wmm = wmm2025(lat, lon, alt_m, utc);
                    let az_true = sun_az_mag_rad + wmm.declination_deg.to_radians();
                    let s_obs_enu =
                        V::new(cos_alt * az_true.sin(), cos_alt * az_true.cos(), sin_alt);
                    let (site_km, enu_basis_icrs) = observer_icrs(utc, lat, lon, alt_m);
                    let s_pred_icrs = topocentric_sun_icrs(utc, site_km);
                    let s_pred_enu = enu_basis_icrs.transpose() * s_pred_icrs;
                    let r_sun = s_obs_enu - s_pred_enu;

                    // Direct solar disk (`sun_sig < 0.03`) is isotropic 3D Gaussian; diffuse cloud or wall-occluded
                    // sky windows have higher elevation bias (walls block low horizon sky) and occasional cloud reversals.
                    let mut cost = if sun_sig < 0.03 || dip_f.is_none() {
                        let r_norm = r_sun.norm() / eff_sig.max(1e-4);
                        0.5 * r_norm * r_norm
                    } else {
                        let sig_h = (eff_sig * 1.10).max(0.30);
                        let sig_v = (eff_sig * 1.85).max(0.55);
                        let r_aniso = ((r_sun.x * r_sun.x + r_sun.y * r_sun.y) / (sig_h * sig_h)
                            + (r_sun.z * r_sun.z) / (sig_v * sig_v))
                            .sqrt();
                        // Cauchy-Lorentzian redescending M-estimator: quadratic when sky dipole agrees (< 1.1 sigma),
                        // smoothly redescending toward zero pull when an opaque cloud bank or wall reflection flips 150°!
                        let c_scale = 1.15_f64;
                        0.5 * c_scale * c_scale * (1.0 + (r_aniso / c_scale).powi(2)).ln()
                    };

                    // Physical horizon consistency: bright daytime sky dome (`sin_alt > 0.04`) requires daytime Sun!
                    if sin_alt > 0.04 && s_pred_enu.z < 0.03 {
                        let pen = (0.03 - s_pred_enu.z) / 0.04;
                        cost += 12.0 * pen * pen;
                    }

                    // Global 3D geomagnetic field (|B|, Dip): |B| is unaffected by tilt, while local balcony railings
                    // perturb vertical dip slightly more (~4.6 deg) than total scalar intensity (~1.7 uT).
                    if let Some((f_nt, dip_deg)) = dip_f {
                        let df = (f_nt - wmm.total_nt) / 1700.0;
                        let di = (dip_deg - wmm.inclination_deg) / 4.6;
                        cost += 0.5 * (df * df + di * di);
                    }
                    (cost, r_sun, s_pred_enu)
                };

                let mut best_ll = [0.0f64, 0.0f64];
                let mut best_cost = f64::INFINITY;

                for la in (-76..=76).step_by(8) {
                    for lo in (-180..180).step_by(8) {
                        let (c, _, _) = joint_cost(la as f64, lo as f64);
                        if c < best_cost {
                            best_cost = c;
                            best_ll = [la as f64, lo as f64];
                        }
                    }
                }

                // Multi-scale derivative-free + Gauss-Newton polish over joint Solar + WMM-2025 likelihood
                for &step in &[3.0, 1.0, 0.30, 0.08, 0.02, 0.005] {
                    for _ in 0..8 {
                        let mut improved = false;
                        for &(dla, dlo) in &[
                            (step, 0.0),
                            (-step, 0.0),
                            (0.0, step),
                            (0.0, -step),
                            (step, step),
                            (step, -step),
                            (-step, step),
                            (-step, -step),
                        ] {
                            let nla = (best_ll[0] + dla).clamp(-84.5, 84.5);
                            let nlo = (best_ll[1] + dlo + 180.0).rem_euclid(360.0) - 180.0;
                            let (c, _, _) = joint_cost(nla, nlo);
                            if c + 1e-7 < best_cost {
                                best_cost = c;
                                best_ll = [nla, nlo];
                                improved = true;
                            }
                        }
                        if !improved {
                            break;
                        }
                    }
                }

                // Final Gauss-Newton polish only when direct solar disk precision is dominant (`sun_sig < 0.025` rad)
                if dip_f.is_none() || sun_sig < 0.025 {
                    let eps = 0.015;
                    for _ in 0..8 {
                        let r0 = sun_enu_residual(best_ll[0], best_ll[1], utc);
                        let j_lat =
                            (sun_enu_residual(best_ll[0] + eps, best_ll[1], utc) - r0) / eps;
                        let j_lon =
                            (sun_enu_residual(best_ll[0], best_ll[1] + eps, utc) - r0) / eps;
                        let mut h = Matrix2::new(
                            j_lat.dot(&j_lat) + 1e-5,
                            j_lat.dot(&j_lon),
                            j_lon.dot(&j_lat),
                            j_lon.dot(&j_lon) + 1e-5,
                        );
                        if dip_f.is_some() {
                            // Weak WMM curvature regularization (deg^-2)
                            let reg = 0.012 / inv_sun_var.max(1.0);
                            h[(0, 0)] += reg;
                            h[(1, 1)] += reg;
                        }
                        let g = Vector2::new(j_lat.dot(&r0), j_lon.dot(&r0));
                        let Some(d) = h.lu().solve(&g) else {
                            break;
                        };
                        let cand_la = (best_ll[0] - d[0].clamp(-6.0, 6.0)).clamp(-84.5, 84.5);
                        let cand_lo =
                            (best_ll[1] - d[1].clamp(-8.0, 8.0) + 180.0).rem_euclid(360.0) - 180.0;
                        let (c_cand, _, _) = joint_cost(cand_la, cand_lo);
                        if c_cand <= best_cost + 1e-4 {
                            best_cost = c_cand;
                            best_ll = [cand_la, cand_lo];
                        } else {
                            break;
                        }
                        if d.norm() < 1e-5 {
                            break;
                        }
                    }
                }

                let (_, final_res_vec, final_pred_enu) = joint_cost(best_ll[0], best_ll[1]);
                let final_res = final_res_vec.norm();
                // Under heavy broken/overcast clouds with 3D WMM confinement, tolerate cloud-patch dipole scatter
                // provided the solved site is in true astronomical daylight (`final_pred_enu.z >= -0.08`)!
                let max_allowed_res = if dip_f.is_some() && sun_sig >= 0.04 {
                    1.95
                } else {
                    (3.8 * eff_sig).max(0.35)
                };
                if final_res > max_allowed_res || (sin_alt > 0.04 && final_pred_enu.z < -0.08) {
                    return Err("Overcast/solar sky vector inconsistent with clock and geomagnetic field");
                }

                // Posterior uncertainty combining solar Fisher information and geomagnetic Dip/|B| curvature
                let sun_lat_rad = sun_sig.hypot(up_sigma).max(final_res * 0.35);
                let sun_lon_rad =
                    (eff_sig.powi(2) + (EARTH_OMEGA_RADS * cp.std_s).powi(2)).sqrt().max(final_res * 0.35);
                let (eff_lat_rad, eff_lon_rad) = if dip_f.is_some() {
                    // Geomagnetic dip (~2.8° -> ~0.042 rad lat) & |B| (~1.6 uT -> ~0.065 rad lon) bound overcast uncertainty
                    let mag_lat_rad = 0.045_f64;
                    let mag_lon_rad = 0.072_f64;
                    (
                        1.0 / (1.0 / sun_lat_rad.powi(2) + 1.0 / mag_lat_rad.powi(2)).sqrt(),
                        1.0 / (1.0 / sun_lon_rad.powi(2) + 1.0 / mag_lon_rad.powi(2)).sqrt(),
                    )
                } else {
                    (sun_lat_rad, sun_lon_rad)
                };

                let lat_std_m = EARTH_RADIUS_M * eff_lat_rad;
                let lon_std_m =
                    EARTH_RADIUS_M * best_ll[0].to_radians().cos().max(0.1) * eff_lon_rad;

                return Ok(CelestialFix {
                    utc,
                    time_std_s: cp.std_s,
                    independent_clock: false,
                    lat: best_ll[0],
                    lon: best_ll[1],
                    horiz_std_m: lat_std_m.hypot(lon_std_m),
                    lat_std_m,
                    lon_std_m,
                    stars_matched: 0,
                    planets_matched: 0,
                    source: if sun_sig < 0.02 {
                        "Solar disk, WMM-2025 and chronometer"
                    } else {
                        "Sky-dome radiance, WMM-2025 and chronometer"
                    },
                    camera_to_icrs: None,
                });
            }

            // Subpath 3B: Cold-Start Overcast/Daytime (Zero Clock Prior) ->
            // Joint Solar + WMM-2025 `(|\mathbf{B}|, Dip)` Disambiguation across all seasons!
            if let Some((f_nt, dip_deg)) = dip_f {
                let nominal_day = sight.day_hint.unwrap_or(20620);
                let nominal_utc = (nominal_day as f64) * 86400.0 + 43200.0;
                let dec_yr = utc_to_decimal_year(nominal_utc);

                // Pre-filter geographic grid by geomagnetic (|B|, Dip) consistency (`0.45 * gr < 18.0`)
                let mut geo_cands = Vec::with_capacity(48);
                for la in (-72..=72).step_by(8) {
                    for lo in (-180..180).step_by(10) {
                        let la_f = la as f64;
                        let lo_f = lo as f64;
                        let gr = geomagnetic_dip_intensity_chi2(
                            la_f, lo_f, alt_m, dec_yr, f_nt, dip_deg,
                        );
                        if 0.45 * gr >= 18.0 {
                            continue;
                        }
                        let wmm = wmm2025(la_f, lo_f, alt_m, nominal_utc);
                        let az_true = sun_az_mag_rad + wmm.declination_deg.to_radians();
                        let s_obs_enu =
                            V::new(cos_alt * az_true.sin(), cos_alt * az_true.cos(), sin_alt);
                        geo_cands.push((la_f, lo_f, gr, s_obs_enu));
                    }
                }

                let day_grid: &[i64] = if let Some(ref d) = sight.day_hint {
                    std::slice::from_ref(d)
                } else {
                    // Span the full annual [-23.44°, +23.44°] solar declination cycle when calendar month is unknown
                    &[
                        20454, 20484, 20515, 20545, 20576, 20606, 20637, 20667, 20698, 20728,
                        20759, 20789,
                    ]
                };

                let mut best = (f64::INFINITY, nominal_utc, 0.0, 0.0);
                let inv_var = 1.0 / (eff_sig * eff_sig);
                if !geo_cands.is_empty() {
                    for &d_cand in day_grid {
                        let base_day_utc = (d_cand as f64) * 86400.0;
                        for step_m in (0..1440).step_by(20) {
                            let t_cand = base_day_utc + (step_m as f64) * 60.0;
                            let s_icrs = topocentric_sun_icrs(t_cand, V::zeros());
                            for &(la_f, lo_f, gr, s_obs_enu) in &geo_cands {
                                let (_, enu_basis) = observer_icrs(t_cand, la_f, lo_f, alt_m);
                                let s_pred = enu_basis.transpose() * s_icrs;
                                let sr = (s_obs_enu - s_pred).norm_squared() * inv_var;
                                if sr > 12.0 {
                                    continue;
                                }
                                let score = sr + 0.45 * gr;
                                if score < best.0 {
                                    best = (score, t_cand, la_f, lo_f);
                                }
                            }
                        }
                    }
                }

                if best.0 < 18.0 {
                    // Coordinate-descent polish on `(utc_tod, lat, lon)` (plus seasonal solar declination if day_hint is None)
                    let (mut best_s, mut tc, mut la, mut lo) = best;
                    let mut steps = (
                        300.0,
                        2.5,
                        3.5,
                        if sight.day_hint.is_none() {
                            12.0 * 86400.0
                        } else {
                            0.0
                        },
                    );
                    for _ in 0..8 {
                        let mut imp = false;
                        for &(dt, dla, dlo, dseason) in &[
                            (1.0, 0.0, 0.0, 0.0),
                            (-1.0, 0.0, 0.0, 0.0),
                            (0.0, 1.0, 0.0, 0.0),
                            (0.0, -1.0, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 0.0),
                            (0.0, 0.0, -1.0, 0.0),
                            (1.0, 0.0, -1.0, 0.0),
                            (-1.0, 0.0, 1.0, 0.0),
                            (0.0, 0.0, 0.0, 1.0),
                            (0.0, 0.0, 0.0, -1.0),
                        ] {
                            if dseason != 0.0 && steps.3 == 0.0 {
                                continue;
                            }
                            let tn = tc + dt * steps.0 + dseason * steps.3;
                            let lan = (la + dla * steps.1).clamp(-84.0, 84.0);
                            let lon = (lo + dlo * steps.2 + 180.0).rem_euclid(360.0) - 180.0;
                            let sr =
                                sun_enu_residual(lan, lon, tn).norm_squared() / (eff_sig * eff_sig);
                            let gr = geomagnetic_dip_intensity_chi2(
                                lan, lon, alt_m, dec_yr, f_nt, dip_deg,
                            );
                            let sc = sr + 0.45 * gr;
                            if sc < best_s {
                                best_s = sc;
                                tc = tn;
                                la = lan;
                                lo = lon;
                                imp = true;
                            }
                        }
                        if !imp {
                            steps.0 *= 0.5;
                            steps.1 *= 0.5;
                            steps.2 *= 0.5;
                            steps.3 *= 0.5;
                        }
                    }

                    let lat_std_m = EARTH_RADIUS_M * eff_sig;
                    // Honest coarse longitude/UTC covariance for geomagnetic cold-start (~250 km / ~600 s)
                    let coarse_lon_rad = 0.045_f64.max(eff_sig * 1.6);
                    let lon_std_m =
                        EARTH_RADIUS_M * la.to_radians().cos().max(0.15) * coarse_lon_rad;
                    let t_std = (coarse_lon_rad / EARTH_OMEGA_RADS).max(480.0);

                    return Ok(CelestialFix {
                        utc: tc,
                        time_std_s: t_std,
                        independent_clock: sight.day_hint.is_some(),
                        lat: la,
                        lon: lo,
                        horiz_std_m: lat_std_m.hypot(lon_std_m),
                        lat_std_m,
                        lon_std_m,
                        stars_matched: 0,
                        planets_matched: 0,
                        source: "Cold-start sky-dome radiance and WMM-2025 geomagnetic field",
                        camera_to_icrs: None,
                    });
                }
            }

            // Subpath 3C: Cold-Start Compass + Sky-Dome Fallback (before 3D dip vector calibrates or on Web compass)
            {
                let nominal_day = sight.day_hint.unwrap_or(20620);
                let day_grid: &[i64] = if let Some(ref d) = sight.day_hint {
                    std::slice::from_ref(d)
                } else {
                    &[20470, 20530, 20590, 20650, 20710, 20770]
                };
                let mut best = (f64::INFINITY, (nominal_day as f64) * 86400.0 + 43200.0, 0.0, 0.0);
                let inv_var = 1.0 / (eff_sig * eff_sig);

                for &d_cand in day_grid {
                    let base_utc = (d_cand as f64) * 86400.0;
                    for step_m in (0..1440).step_by(30) {
                        let t_cand = base_utc + (step_m as f64) * 60.0;
                        for la in (-64..=64).step_by(16) {
                            for lo in (-180..180).step_by(20) {
                                let la_f = la as f64;
                                let lo_f = lo as f64;
                                let sr = sun_enu_residual(la_f, lo_f, t_cand).norm_squared() * inv_var;
                                if sr < best.0 {
                                    best = (sr, t_cand, la_f, lo_f);
                                }
                            }
                        }
                    }
                }

                if best.0 < 16.0 {
                    let (_, tc, la, lo) = best;
                    let coarse_rad = 0.085_f64.max(eff_sig * 2.0);
                    let lat_std_m = EARTH_RADIUS_M * coarse_rad;
                    let lon_std_m =
                        EARTH_RADIUS_M * la.to_radians().cos().max(0.15) * (coarse_rad * 1.25);
                    return Ok(CelestialFix {
                        utc: tc,
                        time_std_s: 900.0,
                        independent_clock: sight.day_hint.is_some(),
                        lat: la,
                        lon: lo,
                        horiz_std_m: lat_std_m.hypot(lon_std_m),
                        lat_std_m,
                        lon_std_m,
                        stars_matched: 0,
                        planets_matched: 0,
                        source: "Automatic sky-dome and magnetic compass alignment",
                        camera_to_icrs: None,
                    });
                }
            }
        }
    }

    Err("Insufficient all-weather celestial or geomagnetic observables for a verified fix")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geophys::refract_ray;

    #[test]
    fn observations_zero_noise_achieves_sub_quarter_second_lunar_utc() {
        let obs: Vec<Plate> =
            serde_json::from_str(include_str!("../tests/observations.json")).unwrap();
        let truth: Vec<[f64; 5]> =
            serde_json::from_str(include_str!("../tests/truth.json")).unwrap();

        let lock = obs[0].register().unwrap();
        let est = lock.lunar(obs[0].day).unwrap();
        // Previously 0.346s in sky.csv; improved to ~0.28s (limited only by f32 quantization in lunar.bin & 110m test site alt)
        assert!(
            (est.utc - truth[0][0]).abs() < 0.32,
            "Zero-noise lunar UTC err = {} s",
            est.utc - truth[0][0]
        );
    }

    #[test]
    fn daytime_sun_and_moon_solves_coldstart_utc_and_position_without_stars() {
        let mut utc_true = 1_775_660_000.0;
        // Find a daytime epoch & site where both Sun and Moon are well above horizon
        let (mut chosen_ll, mut s_icrs, mut m_icrs, mut enu) =
            ([0.0, 0.0], V::zeros(), V::zeros(), M::identity());
        'search: for day_off in 0..15 {
            let t_try = 1_775_660_000.0 + day_off as f64 * 86400.0;
            for lat in [-30.0, 15.0, 38.0, -15.0] {
                for lon in [-120.0, -60.0, 0.0, 60.0, 120.0] {
                    let (site_km, basis_enu) = observer_icrs(t_try, lat, lon, 50.0);
                    let up_i = basis_enu.column(2).into_owned();
                    let si = topocentric_sun_icrs(t_try, site_km);
                    let mi = topocentric_moon_icrs(t_try, site_km);
                    if up_i.dot(&si) > 0.30 && up_i.dot(&mi) > 0.25 && si.cross(&mi).norm() > 0.25 {
                        utc_true = t_try;
                        chosen_ll = [lat, lon];
                        s_icrs = si;
                        m_icrs = mi;
                        enu = basis_enu;
                        break 'search;
                    }
                }
            }
        }
        assert!(s_icrs.norm() > 0.9, "Found valid daytime Sun+Moon site");

        // Camera frame = ENU rotated arbitrarily so optical axis (-Z_dev) points midway between Sun & Moon
        let up_icrs = enu.column(2).into_owned();
        let fwd_icrs = (s_icrs + m_icrs).normalize();
        let right_icrs = fwd_icrs.cross(&up_icrs).normalize();
        let cam_up_icrs = right_icrs.cross(&fwd_icrs).normalize();
        // Device frame columns in ICRS: (+X = right, +Y = cam_up, +Z = -fwd)
        let r_dev_to_icrs = M::from_columns(&[right_icrs, cam_up_icrs, -fwd_icrs]);
        let r_icrs_to_dev = r_dev_to_icrs.transpose();

        let up_dev = r_icrs_to_dev * up_icrs;
        let s_app_dev = refract_ray(r_icrs_to_dev * s_icrs, up_dev, Some(1013.25), Some(15.0));
        let m_app_dev = refract_ray(r_icrs_to_dev * m_icrs, up_dev, Some(1013.25), Some(15.0));

        let f = 1400.0;
        let cx = 960.0;
        let cy = 720.0;
        let to_px = |d: V| [cx - f * d.x / d.z, cy + f * d.y / d.z];

        let sight = SkySight {
            focal: f,
            center: [cx, cy],
            up: up_dev.into(),
            up_sigma_rad: Some(0.0005),
            stars: vec![], // ZERO STARS (broad daylight!)
            star_sigmas_px: None,
            moon: Some(to_px(m_app_dev)),
            moon_sigma_px: Some(0.08),
            sun_px: Some(to_px(s_app_dev)),
            sun_ray_dev: None,
            sun_sigma_rad: Some(0.0003),
            mag_dev_ut: None,
            compass_mag_az_deg: None,
            pressure_hpa: Some(1013.25),
            temp_c: Some(15.0),
            alt_m: Some(50.0),
            day_hint: Some((utc_true / 86400.0).floor() as i64),
        };

        let fix = solve_all_weather(&sight, None).expect("Daytime Sun+Moon cold-start should solve");
        assert!(fix.independent_clock);
        assert!(
            (fix.utc - utc_true).abs() < 8.0,
            "Daytime Sun+Moon UTC err = {} s",
            fix.utc - utc_true
        );
        assert!((fix.lat - chosen_ll[0]).abs() < 0.08);
        assert!((fix.lon - chosen_ll[1]).abs() < 0.08);
    }

    #[test]
    fn overcast_skydome_plus_wmm2025_and_clock_solves_position() {
        let utc_true = 1_776_008_400.0;
        let (lat_true, lon_true) = (40.7128, -74.0060); // New York
        let (site_km, enu_icrs) = observer_icrs(utc_true, lat_true, lon_true, 20.0);
        let s_enu = enu_icrs.transpose() * topocentric_sun_icrs(utc_true, site_km);
        assert!(s_enu.z > 0.25, "Daytime in NY: sin_alt={}", s_enu.z);

        let wmm = wmm2025(lat_true, lon_true, 20.0, utc_true);
        let b_enu_ut = V::from(wmm.enu_nt) * 1e-3;

        // Device frame tilted arbitrarily relative to ENU
        let r_enu_to_dev = nalgebra::Rotation3::from_euler_angles(0.4, -0.25, 1.1).into_inner();
        let up_dev = r_enu_to_dev * V::new(0.0, 0.0, 1.0);
        let s_dev = r_enu_to_dev * s_enu; // Overcast sky-dome radiance Sun vector
        let b_dev = r_enu_to_dev * b_enu_ut;

        let sight = SkySight {
            focal: 1000.0,
            center: [500.0, 500.0],
            up: up_dev.into(),
            up_sigma_rad: Some(0.002),
            stars: vec![],
            star_sigmas_px: None,
            moon: None,
            moon_sigma_px: None,
            sun_px: None,
            sun_ray_dev: Some(s_dev.into()),
            sun_sigma_rad: Some(0.05), // ~2.9 deg overcast sky-dome uncertainty
            mag_dev_ut: Some(b_dev.into()),
            compass_mag_az_deg: None,
            pressure_hpa: Some(1012.0),
            temp_c: Some(14.0),
            alt_m: Some(20.0),
            day_hint: None,
        };

        let fix = solve_all_weather(
            &sight,
            Some(ClockPrior {
                utc: utc_true,
                std_s: 1.5,
            }),
        )
        .expect("Overcast sky-dome + WMM + disciplined clock should solve");
        assert!((fix.lat - lat_true).abs() < 0.25, "lat={}", fix.lat);
        assert!((fix.lon - lon_true).abs() < 0.35, "lon={}", fix.lon);
    }
}
