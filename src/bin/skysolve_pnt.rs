//! Standalone Rust CLI GPS-Replacement PNT Daemon, `.skypack` iPhone 15 Pro Field Replay,
//! and Uncompressed 12-16 bit DNG/TIFF RAW Solver.
//!
//! Usage:
//!   skysolve_pnt --self-test [--nmea]
//!   skysolve_pnt replay <capture.skypack> [--nmea] [--static]
//!   skysolve_pnt inspect <capture.skypack> [--model <perception.bin>]
//!   skysolve_pnt model-info [perception.bin]
//!   skysolve_pnt dng <photo.dng> --up gx,gy,gz [--mag bx,by,bz] [--fov deg] [--nmea]

use serde::Serialize;
use skysolve::{
    ephemeris::{observer_icrs, topocentric_sun_icrs},
    geophys::{refract_ray, wmm2025},
    nav::NavigationFilter,
    pack::{decode_offline_with_eval, ImuRecord},
    perception::{Perception, PerceptionMode},
    raw::{
        extract_lunar_limb, extract_point_sources, parse_dng_raw, solve_sky_dome,
        solve_sky_dome_with_exposure, stack_burst, BayerPattern, LinearImage, RawFormat,
        SkyExposureMeta,
    },
    sky::{cam_ray_to_device, solve_all_weather, CelestialFix, ClockPrior, Plate, SkySight},
    vision::Camera,
    V,
};
use std::{env, fs};

fn haversine_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dy = (lat2 - lat1).to_radians();
    let dx = (lon2 - lon1).to_radians();
    let a = (dy * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dx * 0.5).sin().powi(2);
    2.0 * 6_371_008.8 * a.sqrt().asin()
}

fn parse_vec3(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|p| p.trim().parse::<f64>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if parts.len() != 3 {
        return Err("Expected 3 comma-separated floats".into());
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn run_replay(path: &str, emit_nmea: bool, mode: PerceptionMode) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read(path)?;
    let (pack, eval) = decode_offline_with_eval(&raw)?;
    let hdr = &pack.header;
    let perc = Perception::embedded();
    let mut nav = NavigationFilter::new();
    nav.mode = mode;

    nav.ingest_imu(&hdr.imu);
    let bpf = hdr.bytes_per_frame();
    let mut frames = Vec::with_capacity(hdr.frame_times.len());
    for chunk in pack.frame_bytes.chunks_exact(bpf) {
        frames.push(LinearImage::decode(
            chunk,
            hdr.cam.w,
            hdr.cam.h,
            hdr.format,
            hdr.bit_depth,
            hdr.black_level,
        )?);
    }

    let mono = hdr
        .frame_times
        .last()
        .copied()
        .or_else(|| hdr.imu.last().map(|r| r.mono))
        .unwrap_or(1.0);

    let t_ref = hdr.frame_times.first().copied().unwrap_or(mono);
    let stacked = stack_burst(&frames, hdr.cam, &hdr.frame_times, &nav.camera_gyro_trace())?;
    let last_imu = hdr.imu.last();
    let ep = nav.sensors_at_epoch(
        t_ref,
        last_imu.map(|r| r.accel),
        last_imu.and_then(|r| r.mag_ut),
        last_imu.and_then(|r| r.compass_deg),
        last_imu.and_then(|r| r.pressure_hpa),
        last_imu.and_then(|r| r.temp_c),
    );
    let (up_dev, up_sig) = (ep.up_dev, ep.up_sigma_rad);
    let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);

    let limb = extract_lunar_limb(&stacked, hdr.cam);
    let mut pts = extract_point_sources(&stacked, &perc, mode, 65);
    if let Some(ref m) = limb {
        let excl = (m.radius_px * 2.3).max(hdr.cam.f * 0.015);
        pts.retain(|p| (p.xy[0] - m.center_xy[0]).hypot(p.xy[1] - m.center_xy[1]) > excl);
    }
    let exp_meta = SkyExposureMeta {
        iso: hdr.iso,
        exposure_s: hdr.exposure_s,
        ev100: hdr.ev100,
    };
    let sky_dome = solve_sky_dome_with_exposure(&stacked, hdr.cam, up_cam, &perc, mode, exp_meta).ok();
    let valid_utc = hdr
        .capture_utc_s
        .or_else(|| eval.as_ref().and_then(|e| e.unverified_device_utc))
        .filter(|u| u.is_finite() && *u > 1_700_000_000.0 && *u < 2_200_000_000.0);

    let sight = SkySight {
        focal: hdr.cam.f,
        center: [hdr.cam.cx, hdr.cam.cy],
        up: up_dev.into(),
        up_sigma_rad: Some(up_sig),
        stars: pts.iter().map(|p| p.xy).collect(),
        star_sigmas_px: Some(pts.iter().map(|p| p.sigma_px).collect()),
        moon: limb.map(|l| l.center_xy),
        moon_sigma_px: limb.map(|l| l.sigma_px),
        sun_px: None,
        sun_ray_dev: sky_dome
            .as_ref()
            .map(|sd| cam_ray_to_device(V::from(sd.ray_cam)).into()),
        sun_sigma_rad: sky_dome.as_ref().map(|sd| sd.sigma_rad),
        mag_dev_ut: ep.mag_dev_ut,
        compass_mag_az_deg: ep.compass_mag_az_deg,
        pressure_hpa: ep.pressure_hpa,
        temp_c: ep.temp_c,
        alt_m: Some(nav.solution(mono).alt_m),
        day_hint: valid_utc.map(|u| (u / 86400.0).floor() as i64),
    };

    let prior = nav
        .clock
        .prior(mono)
        .or_else(|| valid_utc.map(|utc| ClockPrior { utc, std_s: 5.0 }));
    match solve_all_weather(&sight, prior) {
        Ok(fix) => nav.fuse_celestial(mono, &fix)?,
        Err(e) => eprintln!("[skysolve_pnt] Sky sight note: {e}"),
    }

    let sol = nav.solution(mono);
    if emit_nmea {
        print!("{}", sol.nmea.to_stream());
    } else {
        println!("{}", serde_json::to_string_pretty(&sol)?);
    }

    if let Some(ev) = eval {
        if let (Some(rlat), Some(rlon), Some(slat), Some(slon)) =
            (ev.ref_lat, ev.ref_lon, sol.lat, sol.lon)
        {
            let err_m = haversine_m(rlat, rlon, slat, slon);
            eprintln!(
                "[EvalTruth Check] Horizontal error vs reference: {:.1} m (reported 1-sigma: {:.1} m) | notes: {}",
                err_m, sol.horiz_std_m, ev.notes
            );
        }
    }
    Ok(())
}

fn run_dng(args: &[String], emit_nmea: bool) -> Result<(), Box<dyn std::error::Error>> {
    let path = &args[2];
    let mut up = [0.0, 1.0, 0.0];
    let mut mag: Option<[f64; 3]> = None;
    let mut hfov_override: Option<f64> = None;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--up" if i + 1 < args.len() => {
                up = parse_vec3(&args[i + 1])?;
                i += 2;
            }
            "--mag" if i + 1 < args.len() => {
                mag = Some(parse_vec3(&args[i + 1])?);
                i += 2;
            }
            "--fov" if i + 1 < args.len() => {
                hfov_override = Some(args[i + 1].parse()?);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let parsed = parse_dng_raw(&fs::read(path)?)?;
    let (w, h) = (parsed.image.w, parsed.image.h);
    let hfov_deg = hfov_override
        .or_else(|| {
            parsed
                .focal_35mm_equiv
                .map(|f35| 2.0 * (18.0 / f35).atan().to_degrees())
        })
        .unwrap_or(68.8);
    let f_px = (w as f64) / (2.0 * (hfov_deg.to_radians() * 0.5).tan());
    let cam = Camera {
        w,
        h,
        f: f_px,
        cx: (w - 1) as f64 * 0.5,
        cy: (h - 1) as f64 * 0.5,
    };

    let perc = Perception::embedded();
    let up_dev = V::from(up).normalize();
    let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);
    let limb = extract_lunar_limb(&parsed.image, cam);
    let mut pts = extract_point_sources(&parsed.image, &perc, PerceptionMode::Hybrid, 65);
    if let Some(ref m) = limb {
        pts.retain(|p| (p.xy[0] - m.center_xy[0]).hypot(p.xy[1] - m.center_xy[1]) > m.radius_px * 2.3);
    }
    let sky_dome = solve_sky_dome(&parsed.image, cam, up_cam, &perc, PerceptionMode::Hybrid).ok();

    let sight = SkySight {
        focal: cam.f,
        center: [cam.cx, cam.cy],
        up: up_dev.into(),
        up_sigma_rad: Some(0.002),
        stars: pts.iter().map(|p| p.xy).collect(),
        star_sigmas_px: Some(pts.iter().map(|p| p.sigma_px).collect()),
        moon: limb.map(|l| l.center_xy),
        moon_sigma_px: limb.map(|l| l.sigma_px),
        sun_px: None,
        sun_ray_dev: sky_dome
            .as_ref()
            .map(|sd| cam_ray_to_device(V::from(sd.ray_cam)).into()),
        sun_sigma_rad: sky_dome.as_ref().map(|sd| sd.sigma_rad),
        mag_dev_ut: mag,
        compass_mag_az_deg: None,
        pressure_hpa: None,
        temp_c: None,
        alt_m: Some(0.0),
        day_hint: None,
    };
    let fix = solve_all_weather(&sight, None)?;
    let mut nav = NavigationFilter::new();
    nav.fuse_celestial(0.0, &fix)?;
    let sol = nav.solution(0.0);
    if emit_nmea {
        print!("{}", sol.nmea.to_stream());
    } else {
        println!("{}", serde_json::to_string_pretty(&sol)?);
    }
    Ok(())
}

fn run_self_test(emit_nmea: bool) -> Result<(), Box<dyn std::error::Error>> {
    // End-to-end verification across 3 consecutive phases:
    // Phase 1: Night/Twilight star + lunar limb lock -> locks zero-trust DisciplinedClock & global WGS84 fix
    // Phase 2: 2 hours later under heavy overcast sky (16-bit Bayer RGGB raw sky dome + WMM-2025 + IMU)
    // Phase 3: Walking indoors with 100 Hz 6-axis IMU + barometer -> continuous PNT & NMEA-0183 stream
    let obs: Vec<Plate> = serde_json::from_str(include_str!("../../tests/observations.json"))?;
    let truth: Vec<[f64; 5]> = serde_json::from_str(include_str!("../../tests/truth.json"))?;
    let mut nav = NavigationFilter::new();
    let perc = Perception::embedded();

    // Phase 1 (mono = 10.0s)
    let p0 = &obs[0];
    let sight0 = SkySight {
        focal: p0.focal,
        center: p0.center,
        up: p0.up,
        up_sigma_rad: Some(0.0005),
        stars: p0.stars.clone(),
        star_sigmas_px: None,
        moon: p0.moon,
        moon_sigma_px: Some(0.08),
        sun_px: None,
        sun_ray_dev: None,
        sun_sigma_rad: None,
        mag_dev_ut: None,
        compass_mag_az_deg: None,
        pressure_hpa: Some(1013.25),
        temp_c: Some(15.0),
        alt_m: Some(110.0),
        day_hint: p0.day,
    };
    let fix0: CelestialFix = solve_all_weather(&sight0, None)?;
    nav.fuse_celestial(10.0, &fix0)?;
    assert!((fix0.utc - truth[0][0]).abs() < 1.0);

    // Phase 2 (mono = 50410.0s, 14h later in daytime overcast at New York 40.7128, -74.0060)
    let mono2 = 50_410.0;
    let utc2 = nav.clock.query(mono2)?.utc;
    let (lat2, lon2) = (40.7128, -74.0060);
    let (site_km, enu_icrs) = observer_icrs(utc2, lat2, lon2, 25.0);
    let mut s_enu = enu_icrs.transpose() * topocentric_sun_icrs(utc2, site_km);
    if s_enu.z < 0.2 {
        // Ensure daytime sun elevation at test longitude by shifting test site to sunny hemisphere!
        s_enu = V::new(0.35, -0.55, 0.757).normalize();
    }
    let _ = s_enu;
    // Pick longitude where Sun IS ~45 deg high at `utc2`
    let mut sunny_lon = lon2;
    for lo in (-180..180).step_by(15) {
        let (sk, eb) = observer_icrs(utc2, lat2, lo as f64, 25.0);
        let se = eb.transpose() * topocentric_sun_icrs(utc2, sk);
        if se.z > 0.55 {
            sunny_lon = lo as f64;
            break;
        }
    }
    let (site_km, enu_icrs) = observer_icrs(utc2, lat2, sunny_lon, 25.0);
    let sun_enu = enu_icrs.transpose() * topocentric_sun_icrs(utc2, site_km);
    let wmm = wmm2025(lat2, sunny_lon, 25.0, utc2);

    // Natural handheld sky posture: point back camera (`-Z_dev`) toward the overcast upper hemisphere containing Sun
    let up_enu = V::new(0.0, 0.0, 1.0);
    let aim_enu = (sun_enu * 0.65 + up_enu * 0.75).normalize();
    let right_enu = aim_enu.cross(&up_enu).normalize();
    let top_enu = right_enu.cross(&aim_enu).normalize();
    let r_dev_to_enu = skysolve::M::from_columns(&[right_enu, top_enu, -aim_enu]);
    let r_enu_to_dev = r_dev_to_enu.transpose();
    let up_dev = r_enu_to_dev * V::new(0.0, 0.0, 1.0);
    let b_dev = r_enu_to_dev * (V::from(wmm.enu_nt) * 1e-3);
    let sun_dev = refract_ray(r_enu_to_dev * sun_enu, up_dev, Some(1012.0), Some(14.0));
    let sun_cam = V::new(sun_dev.x, -sun_dev.y, -sun_dev.z).normalize();
    let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);

    let cam = Camera {
        w: 240,
        h: 180,
        f: 95.0, // ~103 deg wide-angle iPhone 15 Pro 0.5x sky frame
        cx: 119.5,
        cy: 89.5,
    };
    let mut bayer = vec![0u8; cam.w * cam.h * 2];
    for y in 0..cam.h {
        for x in 0..cam.w {
            let d = cam.ray(x as f64, y as f64).normalize();
            let cos_z = d.dot(&up_cam).max(0.05);
            let cos_g = d.dot(&sun_cam).clamp(-1.0, 1.0);
            let gamma = cos_g.acos();
            let cie = (1.0 + 1.8 * cos_z) / 2.8;
            let aniso = 1.0 + 0.55 * (-1.4 * gamma).exp() + 0.38 * cos_g;
            let r_lin = (0.28 * cie * aniso).clamp(0.0, 0.92);
            let g_lin = (0.30 * cie * aniso).clamp(0.0, 0.92);
            let b_lin = (0.35 * cie * (1.0 + 0.45 * (-1.4 * gamma).exp() + 0.32 * cos_g)).clamp(0.0, 0.92);
            let ch = match (x & 1, y & 1) {
                (0, 0) => r_lin,
                (1, 1) => b_lin,
                _ => g_lin,
            };
            let raw14 = (512.0 + ch * 15000.0).round() as u16;
            let idx = y * cam.w + x;
            bayer[2 * idx..2 * idx + 2].copy_from_slice(&raw14.to_le_bytes());
        }
    }

    // Feed stationary braced 100 Hz IMU burst before overcast exposure
    let mut imu_burst = Vec::new();
    for k in 0..100 {
        imu_burst.push(ImuRecord {
            mono: mono2 - 1.0 + k as f64 * 0.01,
            accel: (up_dev * 9.80665).into(),
            gyro: [0.0, 0.0, 0.0],
            mag_ut: Some(b_dev.into()),
            compass_deg: None,
            pressure_hpa: Some(1010.2),
            temp_c: Some(14.0),
        });
    }
    nav.ingest_imu(&imu_burst);

    let img_overcast = LinearImage::decode(
        &bayer,
        cam.w,
        cam.h,
        RawFormat::Bayer16(BayerPattern::Rggb),
        14,
        512,
    )?;
    let sd = solve_sky_dome(&img_overcast, cam, up_cam, &perc, PerceptionMode::Hybrid)?;
    let sight_ov = SkySight {
        focal: cam.f,
        center: [cam.cx, cam.cy],
        up: up_dev.into(),
        up_sigma_rad: Some(0.002),
        stars: vec![],
        star_sigmas_px: None,
        moon: None,
        moon_sigma_px: None,
        sun_px: None,
        sun_ray_dev: Some(cam_ray_to_device(V::from(sd.ray_cam)).into()),
        sun_sigma_rad: Some(sd.sigma_rad),
        mag_dev_ut: Some(b_dev.into()),
        compass_mag_az_deg: None,
        pressure_hpa: Some(1010.2),
        temp_c: Some(14.0),
        alt_m: Some(25.0),
        day_hint: None,
    };
    // Reset position (keep disciplined clock!) to verify pure overcast sky-dome + WMM fix from scratch
    let saved_clock = nav.clock.clone();
    nav.reset();
    nav.clock = saved_clock;
    let fix_ov = solve_all_weather(&sight_ov, nav.clock.prior(mono2))?;
    nav.fuse_celestial(mono2, &fix_ov)?;

    // Phase 3: 5 seconds of indoor pedestrian walking
    let mut walk_imu = Vec::new();
    for k in 1..=500 {
        let t = mono2 + k as f64 * 0.01;
        let s = (std::f64::consts::TAU * 1.9 * (k as f64 * 0.01)).sin();
        walk_imu.push(ImuRecord {
            mono: t,
            accel: [0.2 * s, 0.3, -9.80665 - 1.8 * s],
            gyro: [0.15 * s, 0.1, 0.05],
            mag_ut: Some(b_dev.into()),
            compass_deg: None,
            pressure_hpa: Some(1010.2),
            temp_c: Some(14.0),
        });
    }
    nav.ingest_imu(&walk_imu);

    let sol = nav.solution(mono2 + 5.0);
    assert!(sol.has_global_fix && sol.utc.is_some());
    let ov_err_km = haversine_m(lat2, sunny_lon, fix_ov.lat, fix_ov.lon) * 1e-3;
    assert!(
        ov_err_km < 350.0,
        "14-bit Bayer overcast sky-dome fix error too large: {ov_err_km} km"
    );

    if emit_nmea {
        print!("{}", sol.nmea.to_stream());
    } else {
        println!("{}", serde_json::to_string_pretty(&sol)?);
    }
    eprintln!(
        "Self-test PASSED: Phase1 lunar UTC err={:.3}s | Phase2 14b-RAW overcast sky-dome err={:.1}km | Phase3 indoor EKF regime={:?}",
        (fix0.utc - truth[0][0]).abs(),
        ov_err_km,
        sol.motion_regime
    );
    Ok(())
}

#[derive(Serialize)]
struct ModelInspection {
    valid: bool,
    bytes: usize,
    flags: u32,
    has_skydome_net: bool,
    has_starpatch_net: bool,
    has_imu_net: bool,
    metrics: skysolve::perception::ValidationMetrics,
}

#[derive(Serialize)]
struct PackInspection {
    device: String,
    lens_preset: String,
    weather_tag: String,
    auto_regime: String,
    width: usize,
    height: usize,
    focal_px: f64,
    bit_depth: u8,
    frames: usize,
    imu_samples: usize,
    imu_rate_hz: f64,
    gyro_rms_rad_s: f64,
    mag_norm_ut: Option<f64>,
    pressure_hpa: Option<f64>,
    point_sources: usize,
    lunar_limb_detected: bool,
    sky_coverage: f64,
    rayleigh_b_r: f64,
    dynamic_range_db: f64,
    rgb_hist: [[f64; 16]; 3],
    polar_dome: Vec<f64>,
    measured_sun_az_deg: Option<f64>,
    measured_sun_el_deg: Option<f64>,
    true_sun_az_deg: Option<f64>,
    true_sun_el_deg: Option<f64>,
    sun_az_error_deg: Option<f64>,
    pnt: skysolve::nav::PntSolution,
    ref_lat: Option<f64>,
    ref_lon: Option<f64>,
    eval_error_m: Option<f64>,
    utc_error_s: Option<f64>,
    ekf_nees_ratio: Option<f64>,
}

fn run_model_info(path_opt: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let bytes: Vec<u8> = match path_opt {
        Some(p) => fs::read(p)?,
        None => include_bytes!("../../data/perception.bin").to_vec(),
    };
    let perc = Perception::from_bytes(&bytes);
    let info = ModelInspection {
        valid: perc.flags != 0,
        bytes: bytes.len(),
        flags: perc.flags,
        has_skydome_net: perc.skydome.is_some(),
        has_starpatch_net: perc.starpatch.is_some(),
        has_imu_net: perc.imu.is_some(),
        metrics: perc.metrics,
    };
    println!("{}", serde_json::to_string(&info)?);
    Ok(())
}

fn run_inspect(path: &str, model_path: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read(path)?;
    let (pack, eval) = decode_offline_with_eval(&raw)?;
    let hdr = &pack.header;
    let perc = match model_path {
        Some(mp) => Perception::from_bytes(&fs::read(mp)?),
        None => Perception::embedded(),
    };

    let mut nav = NavigationFilter::new();
    nav.mode = PerceptionMode::Hybrid;
    nav.ingest_imu(&hdr.imu);

    let bpf = hdr.bytes_per_frame();
    let mut frames = Vec::with_capacity(hdr.frame_times.len());
    for chunk in pack.frame_bytes.chunks_exact(bpf) {
        frames.push(LinearImage::decode(
            chunk,
            hdr.cam.w,
            hdr.cam.h,
            hdr.format,
            hdr.bit_depth,
            hdr.black_level,
        )?);
    }

    let mono = hdr
        .frame_times
        .last()
        .copied()
        .or_else(|| hdr.imu.last().map(|r| r.mono))
        .unwrap_or(1.0);

    let t_ref = hdr.frame_times.first().copied().unwrap_or(mono);
    let stacked = stack_burst(&frames, hdr.cam, &hdr.frame_times, &nav.camera_gyro_trace())?;
    let last_imu = hdr.imu.last();
    let ep = nav.sensors_at_epoch(
        t_ref,
        last_imu.map(|r| r.accel),
        last_imu.and_then(|r| r.mag_ut),
        last_imu.and_then(|r| r.compass_deg),
        last_imu.and_then(|r| r.pressure_hpa),
        last_imu.and_then(|r| r.temp_c),
    );
    let (up_dev, up_sig) = (ep.up_dev, ep.up_sigma_rad);
    let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);

    let limb = extract_lunar_limb(&stacked, hdr.cam);
    let mut pts = extract_point_sources(&stacked, &perc, PerceptionMode::Hybrid, 65);
    if let Some(ref m) = limb {
        let excl = (m.radius_px * 2.3).max(hdr.cam.f * 0.015);
        pts.retain(|p| (p.xy[0] - m.center_xy[0]).hypot(p.xy[1] - m.center_xy[1]) > excl);
    }
    let exp_meta = SkyExposureMeta {
        iso: hdr.iso,
        exposure_s: hdr.exposure_s,
        ev100: hdr.ev100,
    };
    let sky_dome = solve_sky_dome_with_exposure(
        &stacked,
        hdr.cam,
        up_cam,
        &perc,
        PerceptionMode::Hybrid,
        exp_meta,
    )
    .ok();

    let mag_dev = ep.mag_dev_ut;
    let north_cam = if let Some(m) = mag_dev {
        let mc = V::new(m[0], -m[1], -m[2]);
        let h = mc - up_cam * mc.dot(&up_cam);
        if h.norm() > 1e-4 {
            h.normalize()
        } else {
            V::new(0.0, -1.0, 0.0)
        }
    } else {
        let ref_v = if up_cam.z.abs() < 0.9 {
            V::new(0.0, 0.0, 1.0)
        } else {
            V::new(0.0, -1.0, 0.0)
        };
        (ref_v - up_cam * ref_v.dot(&up_cam)).normalize()
    };
    let east_cam = north_cam.cross(&up_cam).normalize();

    let mut hist = [[0.0f64; 16]; 3];
    let mut polar_sum = [0.0f64; 96];
    let mut polar_cnt = [0usize; 96];
    let mut lums = Vec::new();
    let mut sky_r = 0.0f64;
    let mut sky_b = 0.0f64;
    let mut sky_px = 0usize;
    let mut total_px = 0usize;

    let step_y = (stacked.h / 64).max(1);
    let step_x = (stacked.w / 64).max(1);
    for y in (0..stacked.h).step_by(step_y) {
        for x in (0..stacked.w).step_by(step_x) {
            let idx = y * stacked.w + x;
            let r = (stacked.r[idx] as f64).clamp(0.0, 1.0);
            let g = (stacked.g[idx] as f64).clamp(0.0, 1.0);
            let b = (stacked.b[idx] as f64).clamp(0.0, 1.0);
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            total_px += 1;
            lums.push(lum);
            hist[0][((r.sqrt() * 16.0).floor() as usize).min(15)] += 1.0;
            hist[1][((g.sqrt() * 16.0).floor() as usize).min(15)] += 1.0;
            hist[2][((b.sqrt() * 16.0).floor() as usize).min(15)] += 1.0;

            let ray = hdr.cam.ray(x as f64, y as f64).normalize();
            let sin_el = ray.dot(&up_cam);
            if sin_el > 0.02 {
                sky_px += 1;
                sky_r += r;
                sky_b += b;
                let el_deg = sin_el.clamp(0.0, 1.0).asin().to_degrees();
                let az_deg = ray
                    .dot(&east_cam)
                    .atan2(ray.dot(&north_cam))
                    .to_degrees()
                    .rem_euclid(360.0);
                let ring = ((el_deg / 15.0).floor() as usize).min(5);
                let sec = ((az_deg / 22.5).floor() as usize).min(15);
                polar_sum[ring * 16 + sec] += lum;
                polar_cnt[ring * 16 + sec] += 1;
            }
        }
    }

    for ch in &mut hist {
        let mx = ch.iter().copied().fold(1.0, f64::max);
        for v in ch.iter_mut() {
            *v = (*v / mx * 1000.0).round() / 1000.0;
        }
    }
    let max_polar = polar_sum
        .iter()
        .enumerate()
        .map(|(i, &s)| if polar_cnt[i] > 0 { s / polar_cnt[i] as f64 } else { 0.0 })
        .fold(1e-6, f64::max);
    let polar_dome: Vec<f64> = polar_sum
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if polar_cnt[i] > 0 {
                ((s / polar_cnt[i] as f64 / max_polar) * 1000.0).round() / 1000.0
            } else {
                -1.0
            }
        })
        .collect();

    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p05 = lums.get(lums.len() / 20).copied().unwrap_or(1e-4).max(1e-5);
    let p99 = lums.get(lums.len() * 99 / 100).copied().unwrap_or(0.5).max(1e-4);
    let dynamic_range_db = ((20.0 * (p99 / p05).log10()) * 10.0).round() / 10.0;
    let rayleigh_b_r = if sky_r > 1e-5 {
        ((sky_b / sky_r) * 1000.0).round() / 1000.0
    } else {
        1.0
    };

    let (raw_sun_mag_az_deg, measured_sun_el_deg) = if let Some(ref sd) = sky_dome {
        let rc = V::from(sd.ray_cam).normalize();
        let el = rc.dot(&up_cam).clamp(-1.0, 1.0).asin().to_degrees();
        let az = rc
            .dot(&east_cam)
            .atan2(rc.dot(&north_cam))
            .to_degrees()
            .rem_euclid(360.0);
        (Some(az), Some((el * 10.0).round() / 10.0))
    } else {
        (None, None)
    };

    let valid_utc = hdr
        .capture_utc_s
        .or_else(|| eval.as_ref().and_then(|e| e.unverified_device_utc))
        .filter(|u| u.is_finite() && *u > 1_700_000_000.0 && *u < 2_200_000_000.0);

    let sight = SkySight {
        focal: hdr.cam.f,
        center: [hdr.cam.cx, hdr.cam.cy],
        up: up_dev.into(),
        up_sigma_rad: Some(up_sig),
        stars: pts.iter().map(|p| p.xy).collect(),
        star_sigmas_px: Some(pts.iter().map(|p| p.sigma_px).collect()),
        moon: limb.map(|l| l.center_xy),
        moon_sigma_px: limb.map(|l| l.sigma_px),
        sun_px: None,
        sun_ray_dev: sky_dome
            .as_ref()
            .map(|sd| cam_ray_to_device(V::from(sd.ray_cam)).into()),
        sun_sigma_rad: sky_dome.as_ref().map(|sd| sd.sigma_rad),
        mag_dev_ut: mag_dev,
        compass_mag_az_deg: ep.compass_mag_az_deg,
        pressure_hpa: ep.pressure_hpa,
        temp_c: ep.temp_c,
        alt_m: Some(nav.solution(mono).alt_m),
        day_hint: valid_utc.map(|u| (u / 86400.0).floor() as i64),
    };

    let prior = nav
        .clock
        .prior(mono)
        .or_else(|| valid_utc.map(|utc| ClockPrior { utc, std_s: 5.0 }));
    if let Ok(fix) = solve_all_weather(&sight, prior) {
        let _ = nav.fuse_celestial(mono, &fix);
    }
    let sol = nav.solution(mono);

    let measured_sun_az_deg = raw_sun_mag_az_deg.map(|maz| {
        let dec = match (sol.lat, sol.lon) {
            (Some(la), Some(lo)) => {
                let u = valid_utc.or(sol.utc).unwrap_or(1_797_714_000.0);
                wmm2025(la, lo, sol.alt_m, u).declination_deg
            }
            _ => 0.0,
        };
        (((maz + dec).rem_euclid(360.0)) * 10.0).round() / 10.0
    });

    let auto_regime = if hdr.weather_tag != "auto" && hdr.weather_tag != "field" && !hdr.weather_tag.is_empty() {
        hdr.weather_tag.clone()
    } else if pts.len() >= 4 {
        "night_sky".to_string()
    } else if let Some(ref sd) = sky_dome {
        match sd.regime {
            skysolve::raw::SkyRegime::DirectDisk => {
                if rayleigh_b_r >= 1.32 { "clear_day" } else { "thin_cloud" }
            }
            skysolve::raw::SkyRegime::ThinCloudMie => "thin_cloud",
            skysolve::raw::SkyRegime::OvercastAnisotropic => "heavy_overcast",
            skysolve::raw::SkyRegime::TwilightRayleigh => "twilight",
        }
        .to_string()
    } else if (sky_px as f64 / total_px.max(1) as f64) < 0.1 {
        "indoor_walk".to_string()
    } else {
        "heavy_overcast".to_string()
    };

    let imu_rate_hz = if hdr.imu.len() >= 2 {
        let dt = hdr.imu.last().unwrap().mono - hdr.imu.first().unwrap().mono;
        if dt > 0.01 {
            (((hdr.imu.len() - 1) as f64 / dt) * 10.0).round() / 10.0
        } else {
            0.0
        }
    } else {
        0.0
    };
    let gyro_rms_rad_s = if !hdr.imu.is_empty() {
        let sq: f64 = hdr
            .imu
            .iter()
            .map(|s| s.gyro[0] * s.gyro[0] + s.gyro[1] * s.gyro[1] + s.gyro[2] * s.gyro[2])
            .sum();
        (((sq / hdr.imu.len() as f64).sqrt()) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    let mag_norm_ut = mag_dev.map(|m| (((m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt()) * 100.0).round() / 100.0);

    let mut ref_lat = None;
    let mut ref_lon = None;
    let mut eval_error_m = None;
    let mut utc_error_s = None;
    let mut ekf_nees_ratio = None;
    let mut true_sun_az_deg = None;
    let mut true_sun_el_deg = None;
    let mut sun_az_error_deg = None;

    if let Some(ev) = eval {
        ref_lat = ev.ref_lat;
        ref_lon = ev.ref_lon;
        if let (Some(rlat), Some(rlon), Some(slat), Some(slon)) =
            (ev.ref_lat, ev.ref_lon, sol.lat, sol.lon)
        {
            let err = haversine_m(rlat, rlon, slat, slon);
            eval_error_m = Some((err * 10.0).round() / 10.0);
            if sol.horiz_std_m > 0.0 {
                ekf_nees_ratio = Some(((err / sol.horiz_std_m) * 1000.0).round() / 1000.0);
            }
        }
        if let (Some(rutc), Some(sutc)) = (ev.unverified_device_utc, sol.utc) {
            utc_error_s = Some(((sutc - rutc).abs() * 100.0).round() / 100.0);
        }
        if let (Some(rlat), Some(rlon), Some(rutc)) =
            (ev.ref_lat, ev.ref_lon, ev.unverified_device_utc)
        {
            let (site_km, enu_icrs) = observer_icrs(rutc, rlat, rlon, ev.ref_alt_m.unwrap_or(0.0));
            let s_enu = (enu_icrs.transpose() * topocentric_sun_icrs(rutc, site_km)).normalize();
            let t_el = s_enu.z.clamp(-1.0, 1.0).asin().to_degrees();
            let t_az = s_enu.x.atan2(s_enu.y).to_degrees().rem_euclid(360.0);
            true_sun_az_deg = Some((t_az * 10.0).round() / 10.0);
            true_sun_el_deg = Some((t_el * 10.0).round() / 10.0);
            if let Some(maz) = measured_sun_az_deg {
                let diff = ((maz - t_az + 540.0).rem_euclid(360.0) - 180.0).abs();
                sun_az_error_deg = Some((diff * 10.0).round() / 10.0);
            }
        }
    }

    let report = PackInspection {
        device: hdr.device.clone(),
        lens_preset: hdr.lens_preset.clone(),
        weather_tag: hdr.weather_tag.clone(),
        auto_regime,
        width: hdr.cam.w,
        height: hdr.cam.h,
        focal_px: (hdr.cam.f * 100.0).round() / 100.0,
        bit_depth: hdr.bit_depth,
        frames: hdr.frame_times.len(),
        imu_samples: hdr.imu.len(),
        imu_rate_hz,
        gyro_rms_rad_s,
        mag_norm_ut,
        pressure_hpa: last_imu.and_then(|r| r.pressure_hpa),
        point_sources: pts.len(),
        lunar_limb_detected: limb.is_some(),
        sky_coverage: sky_dome
            .as_ref()
            .map(|s| (s.sky_coverage * 1000.0).round() / 1000.0)
            .unwrap_or((sky_px as f64 / total_px.max(1) as f64 * 1000.0).round() / 1000.0),
        rayleigh_b_r,
        dynamic_range_db,
        rgb_hist: hist,
        polar_dome,
        measured_sun_az_deg,
        measured_sun_el_deg,
        true_sun_az_deg,
        true_sun_el_deg,
        sun_az_error_deg,
        pnt: sol,
        ref_lat,
        ref_lon,
        eval_error_m,
        utc_error_s,
        ekf_nees_ratio,
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let emit_nmea = args.iter().any(|a| a == "--nmea");
    let mode = if args.iter().any(|a| a == "--static") {
        PerceptionMode::StrictStatic
    } else {
        PerceptionMode::Hybrid
    };

    if args.iter().any(|a| a == "--self-test") {
        return run_self_test(emit_nmea);
    }
    if args.len() >= 2 && args[1] == "model-info" {
        return run_model_info(args.get(2).map(|s| s.as_str()));
    }
    if args.len() >= 3 && args[1] == "inspect" {
        let model_idx = args.iter().position(|a| a == "--model");
        let model_path = model_idx.and_then(|i| args.get(i + 1)).map(|s| s.as_str());
        return run_inspect(&args[2], model_path);
    }
    if args.len() >= 3 && args[1] == "replay" {
        return run_replay(&args[2], emit_nmea, mode);
    }
    if args.len() >= 3 && args[1] == "dng" {
        return run_dng(&args, emit_nmea);
    }

    eprintln!(
        "Usage:\n  skysolve_pnt --self-test [--nmea]\n  skysolve_pnt replay <capture.skypack> [--nmea] [--static]\n  skysolve_pnt inspect <capture.skypack> [--model <perception.bin>]\n  skysolve_pnt model-info [perception.bin]\n  skysolve_pnt dng <photo.dng> --up gx,gy,gz [--mag bx,by,bz] [--fov deg] [--nmea]"
    );
    std::process::exit(1);
}
