//! Local JSON-lines client. The registered jobs never accept file paths.
//! Decode video containers to a private spool to allow exact reverse seeks
//! without holding the decoded video in host or device memory.
use nextsycl_core::{Error, Result};
use nextsycl_video::JobCtl;
use nextsycl_video_sam31::{Model, Session};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
};

fn err(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}
struct Spool(PathBuf);
impl Drop for Spool {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn read_frames(path: &Path) -> Result<Session<'static>> {
    let path = path.canonicalize().map_err(err)?;
    let mut spool = None;
    let is_image = |p: &Path| {
        p.extension().and_then(|v| v.to_str()).is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "ppm"
            )
        })
    };
    let mut files = vec![];
    if is_image(&path) && path.is_file() {
        files.push(path);
    } else {
        let dir = if path.is_dir() {
            path
        } else {
            if !path.is_file() {
                return Err(Error("expected a local movie, image or directory".into()));
            }
            let dir = std::env::temp_dir().join(format!(
                "sam31-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(err)?
                    .as_nanos()
            ));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            builder.create(&dir).map_err(err)?;
            spool = Some(Spool(dir.clone()));
            let status = Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                ])
                .arg(path)
                .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-threads", "2"])
                .arg(dir.join("%012d.png"))
                .status()
                .map_err(err)?;
            if !status.success() {
                return Err(Error(format!("FFmpeg decode failed ({status})")));
            }
            dir
        };
        for entry in fs::read_dir(dir).map_err(err)? {
            let path = entry.map_err(err)?.path();
            if path.is_file() && is_image(&path) {
                files.push(path);
            }
        }
        files.sort();
    }
    Session::new(files.len(), move |i| {
        let _keep_alive = &spool;
        let mut reader = image::ImageReader::open(&files[i]).map_err(err)?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        reader.limits(limits);
        Ok(reader.decode().map_err(err)?.to_rgb8())
    })
}
fn send(v: Value) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &v).map_err(err)?;
    out.write_all(b"\n").map_err(err)?;
    out.flush().map_err(err)
}
pub fn run(checkpoint: &Path, path: &Path, concept: Option<&str>) -> Result<()> {
    let mut session = read_frames(path)?;
    let model = Model::open(checkpoint, 0)?;
    let merges = checkpoint.with_file_name("merges.txt");
    let cancel = Arc::new(AtomicBool::new(false));
    let mut log = |msg: String| eprintln!("{msg}");
    let mut ctl = JobCtl {
        cancel: &cancel,
        log: &mut log,
        progress: None,
    };
    if let Some(text) = concept {
        session.request(
            &model,
            Some(&merges),
            &json!({"type":"add_prompt","text":text}),
            &mut ctl,
            &mut |_| Ok(()),
        )?;
        return session.request(&model,Some(&merges),&json!({"type":"propagate_in_video","propagation_direction":"forward","evict_cached_frame_outputs":true}),&mut ctl,&mut send);
    }
    send(json!({"type":"start_session","frames":session.frame_count()}))?;
    let (tx, rx) = mpsc::sync_channel(32);
    let interrupt = cancel.clone();
    thread::spawn(move || {
        for line in io::stdin()
            .lock()
            .lines()
            .map_while(std::result::Result::ok)
        {
            let spec = serde_json::from_str::<Value>(&line).map_err(err);
            if matches!(&spec,Ok(v) if v["type"]=="cancel_propagation") {
                interrupt.store(true, Ordering::Relaxed);
            }
            if tx.send(spec).is_err() {
                break;
            }
        }
    });
    for spec in rx {
        let spec = match spec {
            Ok(v) => v,
            Err(e) => {
                send(json!({"error":e.to_string()}))?;
                continue;
            }
        };
        let result = session.request(&model, Some(&merges), &spec, &mut ctl, &mut send);
        match result {
            Err(e) => send(json!({"error":e.to_string()}))?,
            Ok(()) if spec["type"] == "propagate_in_video" => send(json!({"type":"done"}))?,
            _ => (),
        }
        if spec["type"] == "cancel_propagation" {
            cancel.store(false, Ordering::Relaxed);
        }
        if spec["type"] == "close_session" {
            break;
        }
    }
    Ok(())
}
