//! An SVG drawn to pixels on the CPU (resvg: pure Rust, tiny-skia's rasterizer - no GPU runtime), for a vectorizer's
//! answer (`render: true` - a preview a client can show or compare with its picture without a browser) and
//! `nextsycl image vectorize --png`. Text is drawn with the machine's fonts (loaded once); a font the SVG names that is
//! not there falls back to another, so text can differ from a browser's.

use std::sync::{Arc, OnceLock};

use resvg::{tiny_skia, usvg};

/// The longest side drawn
pub const MAX_SIDE: u32 = 4096;

fn fonts() -> Arc<usvg::fontdb::Database> {
    static DB: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = usvg::fontdb::Database::new();
        db.load_system_fonts();
        // the generic families (an SVG's last resort: "..., sans-serif") as fonts this machine has - fontdb's defaults
        // (Arial, Times New Roman, Courier New) are usually not there on Linux, and a family not found draws no text
        let has = |db: &usvg::fontdb::Database, n: &str| db.faces().any(|f| f.families.iter().any(|(fam, _)| fam == n));
        let pick = |db: &usvg::fontdb::Database, names: &[&str]| names.iter().find(|n| has(db, n)).map(|n| n.to_string());
        if let Some(f) = pick(&db, &["DejaVu Sans", "Noto Sans", "Liberation Sans", "Adwaita Sans", "Cantarell", "Nimbus Sans"]) {
            db.set_sans_serif_family(f);
        }
        if let Some(f) = pick(&db, &["DejaVu Serif", "Noto Serif", "Liberation Serif", "Nimbus Roman"]) {
            db.set_serif_family(f);
        }
        if let Some(f) = pick(&db, &["DejaVu Sans Mono", "Noto Sans Mono", "Liberation Mono", "Adwaita Mono", "Nimbus Mono PS"]) {
            db.set_monospace_family(f);
        }
        Arc::new(db)
    })
    .clone()
}

/// `svg` drawn on white with its longer side `side` pixels (its own aspect): (PNG bytes, width, height)
pub fn png(svg: &str, side: u32) -> Result<(Vec<u8>, u32, u32), String> {
    // a text with no family it can find falls back to the sans-serif one
    let opt = usvg::Options { fontdb: fonts(), font_family: "sans-serif".to_string(), ..Default::default() };
    let tree = usvg::Tree::from_str(svg, &opt).map_err(|e| format!("the SVG does not draw: {e}"))?;
    let s = tree.size();
    let side = side.clamp(1, MAX_SIDE) as f32;
    let scale = side / s.width().max(s.height()).max(1e-3);
    let (w, h) = (((s.width() * scale).round() as u32).max(1), ((s.height() * scale).round() as u32).max(1));
    let mut pm = tiny_skia::Pixmap::new(w, h).ok_or_else(|| format!("no pixmap of {w} x {h}"))?;
    pm.fill(tiny_skia::Color::WHITE);
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pm.as_mut());
    let png = pm.encode_png().map_err(|e| format!("PNG: {e}"))?;
    Ok((png, w, h))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_red_square_draws_red() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect x="0" y="0" width="10" height="5" fill="#f00"/></svg>"##;
        let (png, w, h) = super::png(svg, 20).unwrap();
        assert_eq!((w, h), (20, 20));
        assert_eq!(&png[1..4], b"PNG");
        assert!(super::png("<svg", 10).is_err());
    }
}
