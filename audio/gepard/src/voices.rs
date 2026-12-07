//! The preset voices: gepard-inference's ref_audio/platform_voices/ref_codes.pt (`torch.save` of {"meta": ...,
//! "voices": {name: {"ref_codes": int64 [1, T, 32], ...}}}): 42 recordings' codec codes, at most 15 s each (39 of
//! nineninesix's platform voices - en-US, en-GB, es-MX, pt-BR, nl-NL - and 3 demo clips). Named by their keys
//! ("tara_bay_area_f"); the engine also takes the first part alone ("tara") when only one voice has it (the command line; the
//! audio server checks a voice against the keys first).

use std::collections::BTreeMap;
use std::path::Path;

use nextsycl_audio::{Error, Result};
use nextsycl_gguf::pth::Pth;

use crate::lm::{level, CHANNELS};

/// The voice a request without one gets
pub const DEFAULT: &str = "tara_bay_area_f";

/// The voices' codes [T, 32] by name
pub fn load(path: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let p = Pth::open(path).map_err(|e| Error(e.0))?;
    let mut out = BTreeMap::new();
    for (name, t) in &p.tensors {
        let Some(voice) = name.strip_prefix("voices.").and_then(|n| n.strip_suffix(".ref_codes")) else { continue };
        if t.shape.last() != Some(&CHANNELS) {
            return Err(Error(format!("{}: {name} is {:?}, not frames of 32 codes", path.display(), t.shape)));
        }
        let v = p.i64(name).map_err(|e| Error(e.0))?;
        let mut codes = Vec::with_capacity(v.len());
        for (i, c) in v.iter().enumerate() {
            if *c < 0 || *c as usize >= level(i % CHANNELS) {
                return Err(Error(format!("{}: {name} has code {c} in channel {}", path.display(), i % CHANNELS)));
            }
            codes.push(*c as u8);
        }
        out.insert(voice.to_string(), codes);
    }
    if out.is_empty() {
        return Err(Error(format!("{}: no voices (gepard-inference's ref_codes.pt?)", path.display())));
    }
    Ok(out)
}

/// The voice a request names: a key, or a key's first part when only one voice has it (any case)
pub fn find<'a>(voices: &'a BTreeMap<String, Vec<u8>>, name: &str) -> Option<(&'a str, &'a [u8])> {
    let n = name.trim().to_lowercase();
    if let Some((k, v)) = voices.get_key_value(&n) {
        return Some((k, v));
    }
    let mut hits = voices.iter().filter(|(k, _)| k.split('_').next() == Some(n.as_str()));
    match (hits.next(), hits.next()) {
        (Some((k, v)), None) => Some((k, v)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_is_found_by_its_key_or_first_name() {
        let mut v = BTreeMap::new();
        for k in ["tara_bay_area_f", "matt_boston_m", "mattheus_brazil_m", "anna_bay-area_f"] {
            v.insert(k.to_string(), vec![0u8; 32]);
        }
        assert_eq!(find(&v, "Tara").map(|x| x.0), Some("tara_bay_area_f"));
        assert_eq!(find(&v, "matt").map(|x| x.0), Some("matt_boston_m"));
        assert_eq!(find(&v, "MATTHEUS_brazil_m").map(|x| x.0), Some("mattheus_brazil_m"));
        assert_eq!(find(&v, "anna").map(|x| x.0), Some("anna_bay-area_f"));
        assert!(find(&v, "bob").is_none());
    }
}
