//! Compare one complete teacher-forced prompt and its first greedy frame
//! with reference/drama3/ref.py, using the same quantized matrices.
use super::*;

pub fn run(
    files: &ModelFiles,
    g: &Arc<Gpu>,
    dir: &Path,
    log: &mut dyn FnMut(String),
) -> Result<f64> {
    let path = files
        .get("model")
        .ok_or_else(|| Error("missing model".into()))?;
    let (w, tok) = model::open(path)?;
    let m = model::Model::load(g, w, log)?;
    let rows = prompt(&tok, &tagged("Hello.", 0)?, &[]);
    let s = model::Session::new(&m)?;
    let pos = rows.len() - 1;
    for (i, row) in rows[..pos].iter().enumerate() {
        s.backbone(row, i, false)?;
        s.tower(i, false, None, None)?;
    }
    let mut worst = 0f64;
    let mut mismatch = false;
    let mut compare = |name: &str, actual: &[f32]| -> Result<i32> {
        let data = std::fs::read(dir.join(format!("{name}.f32")))
            .map_err(|e| Error(format!("{name}: {e}")))?;
        if data.len() != actual.len() * 4 {
            return Err(Error(format!("{name}: wrong reference length")));
        }
        let expected = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>();
        let (mut diff, mut energy) = (0., 0.);
        for (&x, &y) in actual.iter().zip(&expected) {
            diff += f64::from(x - y).powi(2);
            energy += f64::from(y).powi(2);
        }
        let error = (diff / energy).sqrt();
        let mut greedy = Sampler {
            seed: 0,
            greedy: true,
        };
        let a = greedy.pick(actual, 1.)?;
        let b = greedy.pick(&expected, 1.)?;
        log(format!(
            "{name}: GPU {a}, reference {b}, relative L2 {error:.6}"
        ));
        worst = worst.max(error);
        mismatch |= a != b || !error.is_finite() || error > 0.01;
        Ok(b)
    };
    let mut codes = [0; 10];
    codes[0] = compare("main", &s.backbone(&rows[pos], pos, true)?)? - 1;
    if codes[0] < 0 {
        return Err(Error("reference stopped before frame one".into()));
    }
    let mut j = 0;
    s.tower(
        pos,
        false,
        Some(&mut codes),
        Some(&mut |l| {
            let v = compare(&format!("residual{j}"), l)?;
            j += 1;
            Ok(v)
        }),
    )?;
    if mismatch {
        return Err(Error(
            "Drama 3 greedy frame or logits differ from reference".into(),
        ));
    }
    Ok(worst)
}

/// Fixed, text-only CLI fixture for tooling/gate.sh. Output paths never come from a server request.
pub fn gate(
    files: &ModelFiles,
    gpu: &Arc<Gpu>,
    logits_out: &Path,
    codes_out: &Path,
    log: &mut dyn FnMut(String),
) -> Result<()> {
    let path = files
        .get("model")
        .ok_or_else(|| Error("missing model".into()))?;
    let (w, tok) = model::open(path)?;
    let model = model::Model::load(gpu, w, log)?;
    let text = tagged(
        "The last lantern is still glowing. We should leave before sunrise.",
        0,
    )?;
    let rows = prompt(&tok, &text, &[]);
    let n = rows.len();
    let mut logits = Vec::new();
    let mut split = Instant::now();
    let start = Instant::now();
    let frames = generate_codes(
        &model,
        rows,
        64,
        Sampler {
            seed: 42,
            greedy: true,
        },
        &mut |_, _, _| Ok(()),
        |l| {
            split = Instant::now();
            logits.extend_from_slice(l);
        },
    )?;
    let pp = n as f64 / split.duration_since(start).as_secs_f64();
    let tg = frames.len() as f64 / split.elapsed().as_secs_f64();
    let write =
        |path: &Path, data: Vec<u8>| std::fs::write(path, data).map_err(|e| Error(e.to_string()));
    write(
        logits_out,
        logits.into_iter().flat_map(f32::to_le_bytes).collect(),
    )?;
    write(
        codes_out,
        frames
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
    )?;
    log(format!(
        "[prompt {n} rows ({pp:.2} tok/s), {} acoustic frames ({tg:.2} tok/s)]",
        frames.len()
    ));
    Ok(())
}
