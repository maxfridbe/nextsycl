//! CLIP byte BPE, with the 48,894 merges distributed alongside SAM 3.1.
use super::*;
use std::collections::HashMap;
pub fn tokens(path: &Path, text: &str) -> Result<Vec<usize>> {
    if text.trim().is_empty() || text.len() > 1024 {
        return Err(Error("expected a nonempty concept up to 1024 bytes".into()));
    }
    let merges = std::fs::read_to_string(path).map_err(err)?;
    let mut chars = [' '; 256];
    let mut vocab = HashMap::new();
    let mut bytes: Vec<_> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let direct = bytes.len();
    for b in 0..256 {
        if !bytes.contains(&b) {
            bytes.push(b)
        }
    }
    for (i, b) in bytes.into_iter().enumerate() {
        let ch = char::from_u32(if i < direct { b } else { 256 + i - direct } as u32).unwrap();
        chars[b] = ch;
        vocab.insert(ch.to_string(), i);
        vocab.insert(format!("{ch}</w>"), i + 256);
    }
    let mut ranks = HashMap::new();
    for (i, line) in merges.lines().skip(1).enumerate() {
        let (a, b) = line
            .split_once(' ')
            .ok_or_else(|| Error("invalid SAM merge".into()))?;
        ranks.insert((a, b), i);
        vocab.insert(format!("{a}{b}"), 512 + i);
    }
    if ranks.len() != 48894 {
        return Err(Error("wrong SAM BPE merge count".into()));
    }
    let pat = fancy_regex::Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")
        .map_err(err)?;
    let mut out = vec![49406];
    for found in pat.find_iter(&text.to_lowercase()) {
        let mut parts: Vec<_> = found
            .map_err(err)?
            .as_str()
            .bytes()
            .map(|b| chars[b as usize].to_string())
            .collect();
        parts.last_mut().unwrap().push_str("</w>");
        while let Some((_, i)) = parts
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| ranks.get(&(w[0].as_str(), w[1].as_str())).map(|r| (*r, i)))
            .min()
        {
            let (a, b) = (parts[i].clone(), parts[i + 1].clone());
            let mut j = 0;
            while j + 1 < parts.len() {
                if parts[j] == a && parts[j + 1] == b {
                    parts[j].push_str(&b);
                    parts.remove(j + 1);
                }
                j += 1;
            }
        }
        for part in parts {
            out.push(
                *vocab
                    .get(&part)
                    .ok_or_else(|| Error("unknown SAM token".into()))?,
            )
        }
    }
    out.truncate(31);
    out.push(49407);
    Ok(out)
}
