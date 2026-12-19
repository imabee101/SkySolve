//! WebAssembly & native binary bridge. Recorded/inspected files never alter the live session clock or EKF.
use crate::{
    nav::NavigationFilter,
    pack::{encode_skypack, EvalTruth, ImuRecord, SkyPackHeader},
    perception::{Perception, PerceptionMode},
    raw::{
        extract_lunar_limb, extract_point_sources, solve_sky_dome_with_exposure, stack_burst,
        LinearImage, RawFormat, SkyExposureMeta,
    },
    sky::*,
    vision::*,
    Res, V,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Op {
    Atlas,
    Forget,
    Survey {
        cam: Camera,
        center: [f64; 3],
        rotation: [[f64; 3]; 3],
    },
    Locate {
        cam: Camera,
        mono: f64,
    },
    Inspect {
        plate: Plate,
    },
    Exposure {
        cam: Camera,
        up: [f64; 3],
        day: Option<i64>,
        mono: f64,
    },
    Imu {
        samples: Vec<ImuRecord>,
    },
    RawSky {
        cam: Camera,
        format: RawFormat,
        bit_depth: Option<u8>,
        black_level: Option<u16>,
        frame_times: Vec<f64>,
        up: Option<[f64; 3]>,
        mag_ut: Option<[f64; 3]>,
        compass_mag_az_deg: Option<[f64; 2]>,
        pressure_hpa: Option<f64>,
        temp_c: Option<f64>,
        day: Option<i64>,
        #[serde(default)]
        utc_hint: Option<f64>,
        #[serde(default)]
        iso: Option<f64>,
        #[serde(default)]
        exposure_s: Option<f64>,
        #[serde(default)]
        ev100: Option<f64>,
        mode: Option<PerceptionMode>,
        mono: f64,
    },
    VoFrame {
        cam: Camera,
        mono: f64,
    },
    Pnt {
        mono: f64,
    },
    PackField {
        header: SkyPackHeader,
        eval_truth: Option<EvalTruth>,
    },
    SetModel,
    Reset,
    Time {
        mono: f64,
    },
}

struct State {
    map: Option<Map>,
    last: Option<(f64, [f64; 2])>,
    nav: NavigationFilter,
    perception: Perception,
}

impl Default for State {
    fn default() -> Self {
        Self {
            map: None,
            last: None,
            nav: NavigationFilter::new(),
            perception: Perception::embedded(),
        }
    }
}

fn encode_base64(data: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            LUT[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            LUT[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn blobs(src: &[u8], c: Camera, is_moon: bool) -> Res<Vec<[f64; 2]>> {
    let (w, h) = (c.w, c.h);
    let mut hist = [0usize; 256];
    for &b in src.iter().step_by(19) {
        hist[b as usize] += 1;
    }
    let mut s = 0;
    let mid = hist
        .iter()
        .position(|i| {
            s += i;
            s > src.len() / 38
        })
        .unwrap_or(255);
    let thresh = if is_moon {
        (mid + 50).max(125)
    } else {
        mid + 17
    };
    if thresh > 252 {
        return Err("Bright background. Reduce exposure.");
    }
    let mut used = vec![false; src.len()];
    let mut stack = vec![];
    let mut seen = vec![];
    let mut blobs = 0;
    for i in 0..src.len() {
        if used[i] || src[i] as usize <= thresh {
            continue;
        }
        used[i] = true;
        stack.push(i);
        blobs += 1;
        if blobs > 30000 {
            return Err("Too much image noise");
        }
        let (mut xmin, mut ymin, mut xmax, mut ymax, mut n) = (w, h, 0, 0, 0);
        let (mut a, mut b, mut total) = (0f64, 0f64, 0f64);
        while let Some(j) = stack.pop() {
            let x = j % w;
            let y = j / w;
            xmin = xmin.min(x);
            ymin = ymin.min(y);
            xmax = xmax.max(x);
            ymax = ymax.max(y);
            n += 1;
            let mass = if is_moon {
                1.0
            } else {
                (src[j] as usize - mid) as f64
            };
            a += x as f64 * mass;
            b += y as f64 * mass;
            total += mass;
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let k = ny * w + nx;
                    if !used[k] && src[k] as usize > thresh {
                        used[k] = true;
                        stack.push(k);
                    }
                }
            }
        }
        let dx = (xmax - xmin + 1) as f64;
        let dy = (ymax - ymin + 1) as f64;
        let diameter = c.f * 0.009;
        if xmin < 3 || ymin < 3 || xmax + 3 >= w || ymax + 3 >= h {
            continue;
        }
        let valid = if is_moon {
            dx >= 6.
                && (dx / diameter - 1.).abs() < 0.22
                && (dy / diameter - 1.).abs() < 0.22
                && (dx / dy - 1.).abs() < 0.14
                && n as f64 / (dx * dy) > 0.62
        } else {
            (2..=68).contains(&n) && dx.max(dy) < 12. && dx.max(dy) < dx.min(dy) * 2.5 + 1.
        };
        if valid {
            seen.push((total, [a / total, b / total]));
        }
    }
    seen.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(seen.into_iter().take(45).map(|p| p.1).collect())
}

impl State {
    fn clock(&self, t: f64) -> Res<Value> {
        let c = self.nav.clock.query(t)?;
        Ok(json!({
            "utc": c.utc,
            "age": c.age,
            "sensitivity": c.sensitivity,
            "drift_ppm": c.drift_ppm,
            "count": c.count
        }))
    }

    fn run(&mut self, op: Op, bytes: &[u8]) -> Res<Value> {
        match op {
            Op::Atlas => {
                let m: Map = serde_json::from_slice(bytes).map_err(|_| "Invalid atlas")?;
                m.validate()?;
                let v = json!({"name":m.name,"total":m.views.len(),"global":m.origin.is_some()});
                self.map = Some(m);
                self.last = None;
                Ok(v)
            }
            Op::Forget => {
                self.map = None;
                self.last = None;
                Ok(json!({}))
            }
            Op::Locate { cam, mono } => {
                let m = self.map.as_ref().ok_or("No atlas installed")?;
                let fix = m.locate(bytes, cam, true)?;
                if let Some(site) = fix.location {
                    self.last = Some((mono, site));
                }
                self.nav.fuse_visual_atlas(&fix);
                Ok(json!(fix))
            }
            Op::Survey {
                cam,
                center,
                rotation,
            } => {
                if !cam.valid() || bytes.len() != 3 * cam.w * cam.h {
                    return Err("Invalid RGB-D observation");
                }
                let (a, b) = bytes.split_at(cam.w * cam.h);
                let depth = b
                    .chunks_exact(2)
                    .map(|p| u16::from_le_bytes([p[0], p[1]]))
                    .collect::<Vec<_>>();
                Ok(json!(survey(a, &depth, cam, center, rotation, true)?))
            }
            Op::Inspect { plate } => {
                let lock = plate.register()?;
                Ok(json!({"estimate":lock.lunar(plate.day)?,"recorded":true}))
            }
            Op::Exposure { cam, up, day, mono } => {
                if !(240..=3072).contains(&cam.w)
                    || !(240..=3072).contains(&cam.h)
                    || bytes.len() != cam.w * cam.h * 2
                    || mono < 0.
                {
                    return Err("Invalid image pair");
                }
                let (long, short) = bytes.split_at(cam.w * cam.h);
                // Prefer phase-invariant lunar limb fit (supports crescent/quarter/gibbous Moon!), fallback to disk blob
                let short_lin = LinearImage::decode(short, cam.w, cam.h, RawFormat::SrgbGray8, 8, 0)?;
                let moon = if let Some(limb) = extract_lunar_limb(&short_lin, cam) {
                    Some(limb.center_xy)
                } else {
                    let disks = blobs(short, cam, true)?;
                    if disks.len() == 1 {
                        Some(disks[0])
                    } else {
                        None
                    }
                };

                let mut stars = blobs(long, cam, false)?;
                if stars.len() < 6 {
                    let long_lin =
                        LinearImage::decode(long, cam.w, cam.h, RawFormat::SrgbGray8, 8, 0)?;
                    let pts = extract_point_sources(
                        &long_lin,
                        &self.perception,
                        PerceptionMode::Hybrid,
                        55,
                    );
                    if pts.len() > stars.len() {
                        stars = pts.into_iter().map(|p| p.xy).collect();
                    }
                }
                if let Some(m) = moon {
                    stars.retain(|p| (p[0] - m[0]).hypot(p[1] - m[1]) > cam.f * 0.022);
                }
                let plate = Plate {
                    up,
                    moon,
                    day,
                    stars,
                    center: [cam.cx, cam.cy],
                    focal: cam.f,
                };
                let lock = plate.register()?;
                let result = match (self.last, day) {
                    (Some((t, site)), Some(d)) if (0.0..90.).contains(&(mono - t)) => {
                        lock.sidereal(d, site)?
                    }
                    _ => lock.lunar(day)?,
                };
                self.nav
                    .clock
                    .observe_utc(mono, result.utc, result.sensitivity)?;
                let cfix = CelestialFix {
                    utc: result.utc,
                    time_std_s: result.sensitivity,
                    independent_clock: false, // already updated clock above
                    lat: result.lat,
                    lon: result.lon,
                    horiz_std_m: (result.sensitivity * 465.0).max(1500.0),
                    lat_std_m: 1800.0,
                    lon_std_m: (result.sensitivity * 465.0).max(1800.0),
                    stars_matched: result.stars,
                    planets_matched: 0,
                    source: result.source,
                    camera_to_icrs: Some(crate::rows(lock.rot_dev_to_icrs)),
                };
                let _ = self.nav.fuse_celestial(mono, &cfix);
                Ok(json!({
                    "estimate": result,
                    "plate": plate,
                    "clock": self.clock(mono)?,
                    "pnt": self.nav.solution(mono)
                }))
            }
            Op::Imu { samples } => {
                self.nav.ingest_imu(&samples);
                Ok(json!({
                    "buffered": self.nav.camera_gyro_trace().len()
                }))
            }
            Op::RawSky {
                cam,
                format,
                bit_depth,
                black_level,
                frame_times,
                up,
                mag_ut,
                compass_mag_az_deg,
                pressure_hpa,
                temp_c,
                day,
                utc_hint,
                iso,
                exposure_s,
                ev100,
                mode,
                mono,
            } => {
                if mono < 0.0 || frame_times.is_empty() || frame_times.len() > 64 {
                    return Err("Invalid burst timing");
                }
                let p_mode = mode.unwrap_or(self.nav.mode);
                let bpp = match format {
                    RawFormat::SrgbGray8 => 1,
                    RawFormat::SrgbRgb8 => 3,
                    RawFormat::SrgbRgba8 => 4,
                    RawFormat::LinearGray16 | RawFormat::Bayer16(_) => 2,
                    RawFormat::LinearRgb16 => 6,
                };
                let frame_len = cam
                    .w
                    .checked_mul(cam.h)
                    .and_then(|n| n.checked_mul(bpp))
                    .ok_or("Frame dimension overflow")?;
                if bytes.len() != frame_len * frame_times.len() {
                    return Err("Raw burst byte size does not match frame count");
                }
                let bits = bit_depth.unwrap_or(if bpp >= 2 { 16 } else { 8 });
                let black = black_level.unwrap_or(0);

                let mut decoded = Vec::with_capacity(frame_times.len());
                for chunk in bytes.chunks_exact(frame_len) {
                    decoded.push(LinearImage::decode(chunk, cam.w, cam.h, format, bits, black)?);
                }

                let gyro = self.nav.camera_gyro_trace();
                let stacked = stack_burst(&decoded, cam, &frame_times, &gyro)?;
                let t_ref = frame_times.first().copied().unwrap_or(mono);
                let ep = self.nav.sensors_at_epoch(
                    t_ref,
                    up,
                    mag_ut,
                    compass_mag_az_deg,
                    pressure_hpa,
                    temp_c,
                );
                let (up_dev, up_sig) = (ep.up_dev, ep.up_sigma_rad);
                // Vision camera frame (+X right, +Y down, +Z fwd) vs device frame (+X right, +Y up, -Z fwd)
                let up_cam = V::new(up_dev.x, -up_dev.y, -up_dev.z);

                let limb = extract_lunar_limb(&stacked, cam);
                let mut pts = extract_point_sources(&stacked, &self.perception, p_mode, 65);
                if let Some(ref m) = limb {
                    let excl = (m.radius_px * 2.3).max(cam.f * 0.015);
                    pts.retain(|p| (p.xy[0] - m.center_xy[0]).hypot(p.xy[1] - m.center_xy[1]) > excl);
                }

                let exp_meta = SkyExposureMeta {
                    iso,
                    exposure_s,
                    ev100,
                };
                let sky_dome = solve_sky_dome_with_exposure(
                    &stacked,
                    cam,
                    up_cam,
                    &self.perception,
                    p_mode,
                    exp_meta,
                )
                .ok();
                let (sun_ray_dev, sun_sig) = if let Some(ref sd) = sky_dome {
                    let (r_dev, sig) = self.nav.accumulate_and_refine_sky_dome(
                        t_ref,
                        sd,
                        up_dev,
                        ep.mag_dev_ut,
                    );
                    (Some(r_dev.into()), Some(sig))
                } else {
                    (None, None)
                };

                let valid_utc_hint =
                    utc_hint.filter(|u| u.is_finite() && *u > 1_700_000_000.0 && *u < 2_200_000_000.0);
                let day_resolved =
                    day.or_else(|| valid_utc_hint.map(|u| (u / 86400.0).floor() as i64));

                let sight = SkySight {
                    focal: cam.f,
                    center: [cam.cx, cam.cy],
                    up: up_dev.into(),
                    up_sigma_rad: Some(up_sig),
                    stars: pts.iter().map(|p| p.xy).collect(),
                    star_sigmas_px: Some(pts.iter().map(|p| p.sigma_px).collect()),
                    moon: limb.map(|l| l.center_xy),
                    moon_sigma_px: limb.map(|l| l.sigma_px),
                    sun_px: None,
                    sun_ray_dev,
                    sun_sigma_rad: sun_sig,
                    mag_dev_ut: ep.mag_dev_ut,
                    compass_mag_az_deg: ep.compass_mag_az_deg,
                    pressure_hpa: ep.pressure_hpa,
                    temp_c: ep.temp_c,
                    alt_m: Some(self.nav.solution(mono).alt_m),
                    day_hint: day_resolved,
                };

                // Verified celestial DisciplinedClock always takes precedence; non-GPS device chronometer
                // provides marine-chronometer UTC when no independent lunar/stellar lock has occurred yet.
                let prior = self
                    .nav
                    .clock
                    .prior(mono)
                    .or_else(|| valid_utc_hint.map(|utc| ClockPrior { utc, std_s: 5.0 }));
                let fix = solve_all_weather(&sight, prior)?;
                self.nav.fuse_celestial(mono, &fix)?;

                Ok(json!({
                    "fix": fix,
                    "pnt": self.nav.solution(mono),
                    "clock": self.clock(mono).ok(),
                    "stacked_frames": decoded.len(),
                    "point_sources": pts.len(),
                    "lunar_limb": limb,
                    "sky_dome": sky_dome,
                }))
            }
            Op::VoFrame { cam, mono } => {
                let mut atlas_fix = None;
                if let Some(ref m) = self.map {
                    if let Ok(fx) = m.locate(bytes, cam, true) {
                        if let Some(site) = fx.location {
                            self.last = Some((mono, site));
                        }
                        self.nav.fuse_visual_atlas(&fx);
                        atlas_fix = Some(fx);
                    }
                }
                let vo = if atlas_fix.is_none() {
                    self.nav.step_visual_odometry(bytes, cam, mono)?
                } else {
                    None
                };
                Ok(json!({
                    "pnt": self.nav.solution(mono),
                    "atlas_fix": atlas_fix,
                    "vo_tracks": vo.map(|v| v.matched_tracks).unwrap_or(0),
                    "vo_stationary": vo.map(|v| v.stationary).unwrap_or(false),
                }))
            }
            Op::Pnt { mono } => Ok(json!(self.nav.solution(mono))),
            Op::PackField { header, eval_truth } => {
                let bin = encode_skypack(&header, bytes, eval_truth.as_ref())?;
                Ok(json!({
                    "bytes": bin.len(),
                    "skypack_b64": encode_base64(&bin),
                }))
            }
            Op::SetModel => {
                if bytes.len() < 40 || &bytes[..8] != crate::perception::MAGIC {
                    return Err("Invalid perception weights header");
                }
                let next = Perception::from_bytes(bytes);
                if next.skydome.is_none() || next.starpatch.is_none() || next.imu.is_none() {
                    return Err("Corrupt or truncated perception weights");
                }
                let flags = next.flags;
                self.perception = next;
                Ok(json!({
                    "ok": true,
                    "flags": flags,
                    "bytes": bytes.len(),
                }))
            }
            Op::Reset => {
                self.nav.reset();
                self.last = None;
                Ok(json!({}))
            }
            Op::Time { mono } => self.clock(mono),
        }
    }
}

thread_local! {
    static IO: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ENGINE: RefCell<State> = RefCell::new(State::default());
}

#[no_mangle]
pub extern "C" fn buffer(n: usize) -> *mut u8 {
    IO.with(|v| {
        let mut a = v.borrow_mut();
        a.resize(n, 0);
        a.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn size() -> usize {
    IO.with(|v| v.borrow().len())
}

#[no_mangle]
pub extern "C" fn process(h: usize) -> *const u8 {
    IO.with(|cell| {
        let mut io = cell.borrow_mut();
        let answer = if h <= io.len() {
            let (head, data) = io.split_at(h);
            serde_json::from_slice(head)
                .map_err(|_| "Malformed request")
                .and_then(|op| ENGINE.with(|s| s.borrow_mut().run(op, data)))
        } else {
            Err("Header size")
        };
        *io = serde_json::to_vec(&answer.unwrap_or_else(|e| json!({"error": e}))).unwrap();
        io.as_ptr()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_never_sets_time() {
        let p: Vec<Plate> =
            serde_json::from_str(include_str!("../tests/observations.json")).unwrap();
        let mut s = State::default();
        assert!(s
            .run(
                Op::Inspect {
                    plate: p[0].clone()
                },
                &[]
            )
            .is_ok());
        assert!(s.clock(10.).is_err());
    }

    #[test]
    fn expires() {
        let mut s = State::default();
        s.nav.clock.observe_utc(10., 1709000010., 40.).unwrap();
        assert!(s.clock(9.).is_err());
        assert_eq!(s.clock(55.).unwrap()["utc"], 1709000055.0);
        assert!(s.clock(90000.).is_err());
    }

    #[test]
    fn blank() {
        let c = Camera {
            w: 640,
            h: 480,
            f: 525.,
            cx: 319.5,
            cy: 239.5,
        };
        assert!(blobs(&vec![0; 640 * 480], c, true).unwrap().is_empty());
        assert!(survey(
            &vec![0; 640 * 480],
            &vec![1500; 640 * 480],
            c,
            [0.; 3],
            crate::rows(crate::M::identity()),
            true
        )
        .is_err());
    }

    #[test]
    fn metric_projection() {
        let p = geo([0., 0.], crate::V::new(10., 10., 2.));
        assert!(
            (p[0] * 110574.28 - 10.).abs() < 0.0001 && (p[1] * 111319.49 - 10.).abs() < 0.0001
        );
    }

    #[test]
    fn model_hot_swap_validates_payload() {
        let mut s = State::default();
        assert!(s.run(Op::SetModel, b"bad_weights").is_err());
        let valid = include_bytes!("../data/perception.bin");
        assert!(s.run(Op::SetModel, &valid[..128]).is_err());
        let res = s.run(Op::SetModel, valid).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["bytes"], valid.len());
    }
}
