//! Register an image to depth landmarks. The query has no starting pose.
use crate::{mat, rows, Res, M, V};
use nalgebra::{Rotation3, SMatrix, SVector, Vector2 as P};
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Camera {
    pub w: usize,
    pub h: usize,
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
}
impl Camera {
    pub fn ray(&self, x: f64, y: f64) -> V {
        V::new((x - self.cx) / self.f, (y - self.cy) / self.f, 1.)
    }
    pub fn valid(&self) -> bool {
        self.w.max(self.h) == 640
            && self.w.min(self.h) >= 192
            && (150.0..2500.).contains(&self.f)
            && (0.0..self.w as f64).contains(&self.cx)
            && (0.0..self.h as f64).contains(&self.cy)
    }
}
type D = [u32; 8];
#[derive(Serialize, Deserialize, Clone)]
pub struct Point {
    pub xyz: [f64; 3],
    pub bits: D,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct View {
    pub center: [f64; 3],
    pub camera_to_enu: [[f64; 3]; 3],
    pub points: Vec<Point>,
}
#[derive(Serialize, Deserialize)]
pub struct Map {
    pub format: String,
    pub name: String,
    pub origin: Option<[f64; 2]>,
    pub survey_error_m: Option<f64>,
    pub views: Vec<View>,
}
#[derive(Serialize, Debug)]
pub struct Fix {
    pub enu: [f64; 3],
    pub location: Option<[f64; 2]>,
    pub matched_views: usize,
    pub inliers: usize,
    pub rms: f64,
    pub spread: f64,
    pub survey_error_m: Option<f64>,
    pub camera_to_enu: [[f64; 3]; 3],
}
pub(crate) type Key = (usize, usize, D);
pub(crate) fn extract_features(a: &[u8], c: Camera) -> Res<Vec<Key>> {
    keys(a, c, true, 0., 1.)
}
#[inline]
pub(crate) fn hamming_256(a: &D, b: &D) -> u32 {
    (0..8).map(|k| (a[k] ^ b[k]).count_ones()).sum()
}
fn keys(a: &[u8], c: Camera, trained: bool, rot: f64, scale: f64) -> Res<Vec<Key>> {
    if !c.valid() || a.len() != c.w * c.h {
        return Err("Need a calibrated image with 640 pixels on the long edge");
    }
    let (w, h) = (c.w, c.h);
    let mut ii = vec![0i32; a.len()];
    let mut out = Vec::new();
    for y in 0..h {
        let mut s = 0;
        for x in 0..w {
            let i = y * w + x;
            s += a[i] as i32;
            ii[i] = s + if y == 0 { 0 } else { ii[i - w] };
        }
    }
    let t = w as isize;
    let ring = [
        -3 * t,
        1 - 3 * t,
        2 - 2 * t,
        3 - t,
        3,
        3 + t,
        2 + 2 * t,
        1 + 3 * t,
        3 * t,
        3 * t - 1,
        2 * t - 2,
        t - 3,
        -3,
        -3 - t,
        -2 - 2 * t,
        -1 - 3 * t,
    ];
    for y in 24..h - 24 {
        for x in 24..w - 24 {
            let i = y * w + x;
            let f = a[i] as i32;
            let diff = |k: usize| a[(i as isize + ring[k]) as usize] as i32 - f;
            if (diff(0).abs() < 13 && diff(8).abs() < 13)
                || (diff(4).abs() < 13 && diff(12).abs() < 13)
            {
                continue;
            }
            let (mut pos, mut neg, mut score) = (0u32, 0u32, 0);
            for k in 0..16 {
                let d = diff(k);
                score += d.abs();
                if d >= 13 {
                    pos |= 1 << k
                }
                if d <= -13 {
                    neg |= 1 << k
                }
            }
            let run = |n: u32| {
                let n = n | (n << 16);
                let m = n & (n >> 1);
                let m = m & (m >> 2);
                m & (m >> 4) & (n >> 8) != 0
            };
            if run(pos) || run(neg) {
                out.push((score, x, y))
            }
        }
    }
    out.sort_unstable_by(|a, b| b.cmp(a));
    let mut taken = vec![false; a.len()];
    let mut cells = [0; 64];
    let mut found = vec![];
    let p = if trained {
        include_bytes!("../data/fern.bin")
    } else {
        include_bytes!("../data/control.bin")
    };
    let (s, co) = rot.to_radians().sin_cos();
    let offsets: Vec<isize> = p
        .chunks_exact(2)
        .map(|k| {
            let x = k[0] as i8 as f64;
            let y = k[1] as i8 as f64;
            ((co * x - s * y) * scale).round() as isize
                + ((s * x + co * y) * scale).round() as isize * t
        })
        .collect();
    for (_, x, y) in out {
        let i = y * w + x;
        let cell = (8 * y / h) * 8 + 8 * x / w;
        if taken[i] || cells[cell] >= 18 {
            continue;
        }
        cells[cell] += 1;
        for j in y - 5..=y + 5 {
            taken[j * w + x - 5..=j * w + x + 5].fill(true)
        }
        let val = |k: usize| {
            let b = (i as isize + offsets[k]) as usize + 2 * w + 2;
            ii[b] + ii[b - 5 * w - 5] - ii[b - 5] - ii[b - 5 * w]
        };
        let mut d = [0; 8];
        for j in 0..256 {
            if val(2 * j) > val(2 * j + 1) {
                d[j / 32] |= 1 << (j % 32)
            }
        }
        found.push((x, y, d));
        if found.len() >= 420 {
            break;
        }
    }
    Ok(found)
}
pub fn survey(
    a: &[u8],
    z: &[u16],
    cam: Camera,
    center: [f64; 3],
    camera_to_enu: [[f64; 3]; 3],
    trained: bool,
) -> Res<View> {
    if a.len() != z.len() {
        return Err("Depth and luminance dimensions differ");
    }
    let mut points = vec![];
    for (x, y, bits) in keys(a, cam, trained, 0., 1.)? {
        let depth = z[y * cam.w + x] as f64 / 1000.;
        if !(0.2..50.).contains(&depth) {
            continue;
        }
        let q = V::from(center) + mat(camera_to_enu) * cam.ray(x as f64, y as f64) * depth;
        points.push(Point {
            xyz: q.into(),
            bits,
        })
    }
    if points.len() < 22 {
        return Err("Too few depth landmarks");
    }
    Ok(View {
        center,
        camera_to_enu,
        points,
    })
}
type Pair = (V, P<f64>);
fn pairs(q: &[Key], v: &View) -> Vec<Pair> {
    let mut a = vec![(999, 0, 0); v.points.len()];
    for &(x, y, b) in q {
        let (mut best, mut next, mut idx) = (257, 257, 0);
        for (i, p) in v.points.iter().enumerate() {
            let d = (0..8).map(|k| (p.bits[k] ^ b[k]).count_ones()).sum::<u32>();
            if d < best {
                next = best;
                best = d;
                idx = i
            } else if d < next {
                next = d
            }
        }
        if best < (if q.len() > 420 { 87 } else { 77 })
            && best * 100 < next * (if q.len() > 420 { 93 } else { 83 })
            && best < a[idx].0
        {
            a[idx] = (best, x, y)
        }
    }
    let mut m = vec![];
    for ((d, x, y), p) in a.into_iter().zip(&v.points) {
        if d < 99 {
            m.push((V::from(p.xyz), P::new(x as f64, y as f64)))
        }
    }
    m
}
#[derive(Clone)]
struct Pose {
    r: M,
    t: V,
    n: usize,
    rms: f64,
}
impl Pose {
    fn center(&self) -> V {
        -self.r.transpose() * self.t
    }
}
fn solve(m: &[Pair], v: &View, c: Camera) -> Option<Pose> {
    if m.len() < 12 {
        return None;
    }
    let mut r = mat(v.camera_to_enu).transpose();
    let mut t = -r * V::from(v.center);
    for step in 0..20 {
        let mut h = SMatrix::<f64, 6, 6>::zeros();
        let mut b = SVector::<f64, 6>::zeros();
        let mut count = 0;
        let scale = match step {
            0..=3 => 30.,
            4..=7 => 12.,
            8..=12 => 5.,
            _ => 3.,
        };
        for &(p, uv) in m {
            let q = r * p + t;
            if q.z <= 0.12 {
                continue;
            }
            let (x, y, f) = (q.x / q.z, q.y / q.z, c.f / q.z);
            let e = uv - P::new(c.f * x + c.cx, c.f * y + c.cy);
            let e2 = e.norm_squared();
            if step >= 13 && e2 > 16. {
                continue;
            }
            let w = 1. / (1. + e2 / (scale * scale)).powi(2);
            let j = SMatrix::<f64, 2, 6>::from_row_slice(&[
                f,
                0.,
                -x * f,
                -c.f * x * y,
                c.f * (1. + x * x),
                -c.f * y,
                0.,
                f,
                -y * f,
                -c.f * (1. + y * y),
                c.f * x * y,
                c.f * x,
            ]);
            h += j.transpose() * j * w;
            b += j.transpose() * e * w;
            count += 1;
        }
        if count < 10 {
            return None;
        }
        let d = h.lu().solve(&b)?;
        if !d.norm().is_finite() || d.norm() > 4. {
            return None;
        }
        let dr = Rotation3::new(V::new(d[3], d[4], d[5])).into_inner();
        r = dr * r;
        t = dr * t + V::new(d[0], d[1], d[2]);
        if step >= 14 && d.norm() < 1e-6 {
            break;
        }
    }
    let (mut sum, mut n, mut cells) = (0., 0, 0u32);
    for &(p, uv) in m {
        let q = r * p + t;
        if q.z <= 0.1 {
            continue;
        }
        let e = (uv - P::new(c.f * q.x / q.z + c.cx, c.f * q.y / q.z + c.cy)).norm_squared();
        if e <= 16. {
            n += 1;
            sum += e;
            cells |= 1 << ((uv.x as usize * 4 / c.w) + 4 * (uv.y as usize * 4 / c.h));
        }
    }
    let rms = (sum / n as f64).sqrt();
    if n < 12 || n * 3 < m.len() || rms > 2.4 || cells.count_ones() < 4 {
        return None;
    }
    Some(Pose { r, t, n, rms })
}
pub fn geo(origin: [f64; 2], q: V) -> [f64; 2] {
    let a = origin[0].to_radians();
    let f = 1. - 0.00669437999 * a.sin().powi(2);
    let n = 6378137. / f.sqrt();
    let m = 6378137. * (1. - 0.00669437999) / f.powf(1.5);
    [
        origin[0] + (q.y / m).to_degrees(),
        (origin[1] + (q.x / (a.cos() * n)).to_degrees() + 180.).rem_euclid(360.) - 180.,
    ]
}
impl Map {
    pub fn validate(&self) -> Res<()> {
        if self.format != "SkySolve-2" || !(2..=100).contains(&self.views.len()) {
            return Err("Use a SkySolve-2 atlas with 2 to 100 views");
        }
        if let Some([lat, lon]) = self.origin {
            if lat.abs() > 85.
                || lon.abs() > 180.
                || !self.survey_error_m.is_some_and(|v| v > 0. && v < 500.)
            {
                return Err("Invalid map registration");
            }
        }
        for v in &self.views {
            let r = mat(v.camera_to_enu);
            if (r.determinant() - 1.).abs() > 0.02
                || (r * r.transpose() - M::identity()).norm() > 0.04
                || V::from(v.center).norm() > 20000.
                || !(22..=500).contains(&v.points.len())
                || v.points.iter().any(|p| V::from(p.xyz).norm() > 20100.)
            {
                return Err("Invalid survey geometry");
            }
        }
        Ok(())
    }
    pub fn locate(&self, a: &[u8], c: Camera, trained: bool) -> Res<Fix> {
        self.validate()?;
        let mut q = keys(a, c, trained, 0., 1.)?;
        if q.len() < 22 {
            return Err("Too few corners. Try a textured surface.");
        }
        let mut ranked: Vec<_> = self.views.iter().map(|v| (pairs(&q, v), v)).collect();
        ranked.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
        ranked.truncate(10);
        let mut answers: Vec<_> = ranked.iter().map(|(p, v)| solve(p, v, c)).collect();
        if answers.iter().flatten().count() < 2 && self.views.len() <= 40 {
            for (rot, s) in [(-14., 1.), (14., 1.), (0., 0.78), (0., 1.23)] {
                q.extend(keys(a, c, trained, rot, s)?);
            }
            for ((_, v), ans) in ranked.iter().zip(&mut answers) {
                if ans.is_none() {
                    // Search for a cluster of consistent reference-to-query displacements.
                    let m = pairs(&q, v);
                    let tr = mat(v.camera_to_enu).transpose();
                    let flow: Vec<_> = m
                        .iter()
                        .map(|(p, b)| {
                            let d = tr * (p - V::from(v.center));
                            *b - P::new(c.cx + c.f * d.x / d.z, c.cy + c.f * d.y / d.z)
                        })
                        .collect();
                    let mut clusters: Vec<_> = flow
                        .iter()
                        .map(|f| {
                            flow.iter()
                                .zip(&m)
                                .filter(|(x, _)| (*x - f).norm() < 55.)
                                .map(|(_, z)| *z)
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    clusters.sort_by_key(|c| std::cmp::Reverse(c.len()));
                    *ans = clusters
                        .iter()
                        .take(5)
                        .filter_map(|a| solve(a, v, c))
                        .max_by_key(|p| p.n)
                        .or_else(|| solve(&m, v, c))
                }
            }
        }
        let mut poses: Vec<_> = answers.into_iter().flatten().collect();
        poses.sort_by_key(|p| std::cmp::Reverse(p.n));
        let Some(best) = poses.first() else {
            return Err("No confirmed match. Keep scanning.");
        };
        let (mut ctr, mut n, mut spread) = (V::zeros(), 0, 0f64);
        for p in &poses {
            let d = (best.center() - p.center()).norm();
            if d < 0.5 && (best.r - p.r).norm() < 0.18 {
                ctr += p.center();
                n += 1;
                spread = spread.max(d)
            } else if p.n * 2 >= best.n {
                return Err("Ambiguous scene. No fix.");
            }
        }
        if n < 2 {
            return Err("Need a second agreeing view. No fix.");
        }
        ctr /= n as f64;
        Ok(Fix {
            enu: ctr.into(),
            location: self.origin.map(|o| geo(o, ctr)),
            inliers: best.n,
            matched_views: n,
            rms: best.rms,
            spread,
            survey_error_m: self.survey_error_m,
            camera_to_enu: rows(best.r.transpose()),
        })
    }
}
