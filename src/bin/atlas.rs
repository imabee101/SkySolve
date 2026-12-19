//! pack, benchmark, or align an overlapping survey without a starting pose.
use serde::Deserialize;
use skysolve::{mat, rows, vision::*, M, V};
use std::{env, fs, path::Path, time::Instant};
#[derive(Deserialize)]
struct Input {
    name: String,
    origin: Option<[f64; 2]>,
    survey_error_m: Option<f64>,
    frames: Vec<Frame>,
}
#[derive(Deserialize)]
struct Frame {
    image: String,
    depth: String,
    camera: Camera,
    center: [f64; 3],
    camera_to_enu: [[f64; 3]; 3],
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().collect();
    if a.len() < 4 {
        return Err("atlas pack|bench|extend survey.json out.atlas [existing.atlas]".into());
    }
    let p = Path::new(&a[2]).canonicalize()?;
    let root = p.parent().ok_or("No parent")?;
    let input: Input = serde_json::from_slice(&fs::read(&p)?)?;
    let get = |s: &str| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let path = root.join(s).canonicalize()?;
        if !path.starts_with(root) || path.metadata()?.len() > 1200000 {
            return Err("Invalid frame".into());
        }
        Ok(fs::read(path)?)
    };
    let bench = a[1] == "bench";
    if bench {
        println!("model,frame,views,local_error_m,ms")
    }
    for trained in [true, false] {
        if !trained && !bench {
            break;
        }
        let mut map = Map {
            name: input.name.clone(),
            format: "SkySolve-2".into(),
            origin: input.origin,
            survey_error_m: input.survey_error_m,
            views: vec![],
        };
        let (mut r, mut t) = (M::identity(), V::zeros());
        if a[1] == "extend" {
            map = serde_json::from_slice(&fs::read(a.get(4).ok_or("Need an existing atlas")?)?)?;
            map.validate()?;
            let mut candidates = vec![];
            for f in &input.frames {
                if let Ok(x) = map.locate(&get(&f.image)?, f.camera, true) {
                    let u = mat(x.camera_to_enu) * mat(f.camera_to_enu).transpose();
                    candidates.push((u, V::from(x.enu) - u * V::from(f.center)))
                }
            }
            let g = candidates
                .iter()
                .map(|(m, p)| {
                    candidates
                        .iter()
                        .filter(|(n, q)| (m - n).norm() < 0.08 && (p - q).norm() < 0.35)
                        .collect::<Vec<_>>()
                })
                .max_by_key(|v| v.len())
                .unwrap_or_default();
            if g.len() < 3 || 3 * g.len() < 2 * candidates.len() {
                return Err("Inconsistent survey overlap".into());
            }
            let sv = g.iter().map(|x| x.0).sum::<M>().svd(true, true);
            r = sv.u.unwrap() * sv.v_t.unwrap();
            t = g.iter().map(|x| x.1).sum::<V>() / g.len() as f64;
            let mut spread = 0f64;
            for f in &input.frames {
                let p = V::from(f.center);
                for x in &g {
                    spread = spread.max((r * p + t - x.0 * p - x.1).norm())
                }
            }
            if spread > 1. || r.determinant() < 0.99 {
                return Err("Registration spread or orientation rejected".into());
            }
            if let Some(e) = map.survey_error_m.as_mut() {
                *e += spread
            }
            eprintln!(
                "{} agreeing estimates, {:.3} m maximum spread",
                g.len(),
                spread
            )
        } else if !bench && a[1] != "pack" {
            return Err("Unknown action".into());
        }
        for f in &input.frames {
            let z = get(&f.depth)?
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect::<Vec<_>>();
            map.views.push(survey(
                &get(&f.image)?,
                &z,
                f.camera,
                (r * V::from(f.center) + t).into(),
                rows(r * mat(f.camera_to_enu)),
                trained,
            )?)
        }
        map.validate()?;
        if trained {
            fs::write(&a[3], serde_json::to_vec(&map)?)?
        }
        if bench {
            let queries: Vec<Frame> = serde_json::from_slice(&get("queries.json")?)?;
            for q in queries {
                let x = get(&q.image)?;
                let now = Instant::now();
                let estimate = map.locate(&x, q.camera, trained);
                let ms = now.elapsed().as_secs_f64() * 1000.;
                let err = estimate
                    .map(|p| format!("{:.6}", (V::from(p.enu) - V::from(q.center)).norm()))
                    .unwrap_or_default();
                println!(
                    "{},{},{},{},{:.2}",
                    if trained { "learned" } else { "control" },
                    q.image,
                    map.views.len(),
                    err,
                    ms
                )
            }
        }
    }
    Ok(())
}
