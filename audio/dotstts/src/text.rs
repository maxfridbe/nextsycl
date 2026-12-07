//! The text and sound in front of the model, as dots_tts/runtime.py prepares them: the generation schedule's ids (the
//! `tts` template "[文本]{transcript}\n{text}[文本对应语音]", then `<|audio_gen_start|>`), the optional language tag,
//! librosa's silence trim of the recording (top_db 30) and torchaudio's windowed-sinc resamplers (the prompt to
//! 48 kHz: Kaiser, 64 zero crossings, roll-off 0.95; the speaker encoder's 48 -> 16 kHz: Hann, 6, 0.99).

use std::f64::consts::PI;

pub const TEXT_PREFIX: &str = "[文本]";
pub const AUDIO_PREFIX: &str = "[文本对应语音]";

/// The languages the model card names (MiniMax's 24-language test, the code dots.tts tags them with)
pub const LANGUAGES: &[(&str, &str)] = &[
    ("Arabic", "AR"), ("Cantonese", "YUE"), ("Chinese", "ZH"), ("Czech", "CS"), ("Dutch", "NL"), ("English", "EN"), ("Finnish", "FI"), ("French", "FR"),
    ("German", "DE"), ("Greek", "EL"), ("Hindi", "HI"), ("Indonesian", "ID"), ("Italian", "IT"), ("Japanese", "JA"), ("Korean", "KO"), ("Polish", "PL"),
    ("Portuguese", "PT"), ("Romanian", "RO"), ("Russian", "RU"), ("Spanish", "ES"), ("Thai", "TH"), ("Turkish", "TR"), ("Ukrainian", "UK"), ("Vietnamese", "VI"),
];

/// A language name or code to the tag's code (langcodes' upper-case ISO 639-1; Cantonese the reference's accent tag);
/// None for none / auto (no tag: the reference's default), Err for one it does not know
pub fn language_code(lang: &str) -> Result<Option<String>, String> {
    let l = lang.trim();
    if l.is_empty() || l.eq_ignore_ascii_case("none") || l.eq_ignore_ascii_case("auto") || l.eq_ignore_ascii_case("auto_detect") {
        return Ok(None);
    }
    for (name, code) in LANGUAGES {
        if l.eq_ignore_ascii_case(name) || l.eq_ignore_ascii_case(code) {
            return Ok(Some(code.to_string()));
        }
    }
    match l.to_ascii_lowercase().as_str() {
        "mandarin" | "zh-cn" | "zh-hans" | "cmn" => Ok(Some("ZH".into())),
        "en-us" | "en-gb" => Ok(Some("EN".into())),
        _ => Err(format!("language {l}: dots.tts tags {}", LANGUAGES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", "))),
    }
}

/// The tag in front of a text ("[EN]"; Cantonese "[口音:粤语]")
pub fn tag(code: &str) -> String {
    if code == "YUE" {
        "[口音:粤语]".into()
    } else {
        format!("[{code}]")
    }
}

/// The text inside the template: the transcript (stripped, with a newline) and the text (stripped), the language tag
/// on the transcript when there is one, else on the text
pub fn template_text(transcript: Option<&str>, text: &str, code: Option<&str>) -> String {
    let text = text.trim();
    let tr = transcript.map(str::trim).filter(|t| !t.is_empty());
    match (tr, code) {
        (Some(t), Some(c)) => format!("{}{t}\n{text}", tag(c)),
        (Some(t), None) => format!("{t}\n{text}"),
        (None, Some(c)) => format!("{}{text}", tag(c)),
        (None, None) => text.to_string(),
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The modified Bessel function I0 (its series)
fn i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0f64, 1.0f64, x * x / 4.0);
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The resampler's window
#[derive(Clone, Copy)]
pub enum Window {
    /// sinc_interp_hann
    Hann,
    /// sinc_interp_kaiser (beta 14.769656459379492)
    Kaiser,
}

/// torchaudio.functional.resample of mono samples: `lw` zero crossings, `rolloff`, the window (the kernel in float64,
/// applied in float32 sums as torch's conv1d does); the length ceil(n * to / rate)
pub fn resample(x: &[f32], rate: u32, to: u32, lw: f64, rolloff: f64, win: Window) -> Vec<f32> {
    if rate == to || x.is_empty() {
        return x.to_vec();
    }
    let g = gcd(rate as u64, to as u64);
    let (orig, new) = ((rate as u64 / g) as usize, (to as u64 / g) as usize);
    let base = orig.min(new) as f64 * rolloff;
    let width = (lw * orig as f64 / base).ceil() as usize;
    let len = 2 * width + orig;
    let beta = 14.769656459379492f64;
    let mut k = vec![0f32; new * len];
    let scale = base / orig as f64;
    for j in 0..new {
        for m in 0..len {
            let idx = (m as f64 - width as f64) / orig as f64;
            let t = ((-(j as f64) / new as f64 + idx) * base).clamp(-lw, lw);
            let window = match win {
                Window::Hann => (t * PI / lw / 2.0).cos().powi(2),
                Window::Kaiser => i0(beta * (1.0 - (t / lw) * (t / lw)).max(0.0).sqrt()) / i0(beta),
            };
            let tp = t * PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            k[j * len + m] = (sinc * window * scale) as f32;
        }
    }
    let frames = (x.len() + 2 * width + orig - len) / orig + 1;
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, width + orig));
    let mut out = vec![0f32; frames * new];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let per = frames.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * new).enumerate() {
            let (padded, k) = (&padded, &k);
            s.spawn(move || {
                for (fi, row) in chunk.chunks_mut(new).enumerate() {
                    let f = ci * per + fi;
                    let win = &padded[f * orig..f * orig + len];
                    for (j, o) in row.iter_mut().enumerate() {
                        *o = k[j * len..(j + 1) * len].iter().zip(win).map(|(a, b)| a * b).sum();
                    }
                }
            });
        }
    });
    out.truncate((new * x.len()).div_ceil(orig));
    out
}

/// The prompt to 48 kHz (runtime.py's high_quality_resample)
pub fn to_48k(x: &[f32], rate: u32) -> Vec<f32> {
    resample(x, rate, 48000, 64.0, 0.95, Window::Kaiser)
}

/// 48 kHz to the speaker encoder's 16 kHz (torchaudio.transforms.Resample's defaults)
pub fn to_16k(x: &[f32]) -> Vec<f32> {
    resample(x, 48000, 16000, 6.0, 0.99, Window::Hann)
}

/// librosa.effects.trim(y, top_db=30): the frames (2,048 / hop 512, centred, zero padded) whose RMS is within 30 dB of
/// the loudest; the samples from the first such frame's start to the last one's end
pub fn trim(y: &[f32], top_db: f64) -> Vec<f32> {
    let (fl, hop) = (2048usize, 512usize);
    if y.is_empty() {
        return Vec::new();
    }
    let pad = fl / 2;
    let n = y.len() + 2 * pad;
    let frames = if n >= fl { 1 + (n - fl) / hop } else { 0 };
    let at = |i: isize| -> f64 { if i < 0 || i as usize >= y.len() { 0.0 } else { y[i as usize] as f64 } };
    let rms: Vec<f64> = (0..frames).map(|f| {
        let s0 = (f * hop) as isize - pad as isize;
        let e: f64 = (0..fl as isize).map(|j| { let v = at(s0 + j) as f32; (v * v) as f64 }).sum();
        (e / fl as f64).sqrt()
    }).collect();
    let amin = 1e-5f64;
    let top = rms.iter().cloned().fold(0.0f64, f64::max).max(amin);
    let loud: Vec<usize> = rms.iter().enumerate().filter(|(_, r)| 20.0 * r.max(amin).log10() - 20.0 * top.log10() > -top_db).map(|(i, _)| i).collect();
    match (loud.first(), loud.last()) {
        (Some(&a), Some(&b)) => {
            let start = a * hop;
            let end = ((b + 1) * hop).min(y.len());
            y[start.min(end)..end].to_vec()
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_and_tags() {
        assert_eq!(template_text(Some(" Hello there. "), " Next. ", None), "Hello there.\nNext.");
        assert_eq!(template_text(Some("Hi."), "Next.", Some("EN")), "[EN]Hi.\nNext.");
        assert_eq!(template_text(None, "Next.", Some("YUE")), "[口音:粤语]Next.");
        assert_eq!(language_code("english").unwrap().as_deref(), Some("EN"));
        assert_eq!(language_code("auto").unwrap(), None);
        assert!(language_code("klingon").is_err());
    }

    #[test]
    fn resample_keeps_a_tone_and_the_length() {
        let tone = |rate: f64, n: usize| (0..n).map(|i| (2.0 * PI * 440.0 * i as f64 / rate).sin() as f32).collect::<Vec<_>>();
        let y = to_48k(&tone(16000.0, 16000), 16000);
        assert_eq!(y.len(), 48000);
        let want = tone(48000.0, 48000);
        let worst = (4000..44000).map(|i| (y[i] - want[i]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "{worst}");
        let z = to_16k(&want);
        assert_eq!(z.len(), 16000);
        let w16 = tone(16000.0, 16000);
        let worst = (1000..15000).map(|i| (z[i] - w16[i]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "{worst}");
    }

    #[test]
    fn trim_cuts_the_quiet_ends() {
        let mut y = vec![0f32; 48000];
        for (i, v) in y.iter_mut().enumerate().take(30000).skip(10000) {
            *v = (i as f32 * 0.05).sin() * 0.5;
        }
        let t = trim(&y, 30.0);
        assert!(t.len() < 24000 && t.len() > 19000, "{}", t.len());
    }
}
