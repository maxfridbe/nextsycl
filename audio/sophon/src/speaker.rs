//! A recording's speaker embedding (the Base checkpoint's ECAPA-TDNN x-vector, qwen-tts' Qwen3TTSSpeakerEncoder): the
//! voice a clone speaks in, one row the talker's prompt takes in place of a built-in speaker.
//!
//! The network, its mel front end and its card kernels are the foundation crate `nextsycl-speakerenc`'s (one
//! implementation, shared with Qwen3-TTS and Libra); this file reads the checkpoint's `speaker_encoder.*` tensors into its plan.
//! The network runs on the card unless `NS_SOPHON_SPK=host` (then on the host, float32 over the cores: the reference path).

use std::sync::Arc;

use nextsycl_audio::{Gpu, Result};
use nextsycl_speakerenc::Ecapa;

use crate::ops::Shards;

pub use nextsycl_speakerenc::ecapa::RATE;

pub struct Speaker {
    net: Ecapa,
    pub dim: usize,
}

impl Speaker {
    /// From a Base checkpoint's tensors (`speaker_encoder.`), on `gpu` unless `NS_SOPHON_SPK=host`
    pub fn load(f: &Shards, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Speaker> {
        let mut net = Ecapa::load("speaker_encoder.", &|n| f.shape(n), &|n| f.f32(n), &|n| f.has(n))?;
        if !std::env::var("NS_SOPHON_SPK").is_ok_and(|v| v == "host") {
            let t = std::time::Instant::now();
            if net.attach_gpu(gpu)? {
                log(format!("sophon: the speaker encoder runs on the card ({:.0} MiB of weights, {:.0} ms to load)", net.card_bytes() as f64 / (1u64 << 20) as f64,
                            t.elapsed().as_secs_f64() * 1e3));
            }
        }
        Ok(Speaker { dim: net.dim, net })
    }

    pub fn on_gpu(&self) -> bool {
        self.net.on_gpu()
    }

    /// 24 kHz mono samples to the speaker's embedding
    pub fn embed(&self, wav: &[f32]) -> Result<Vec<f32>> {
        self.net.embed(wav)
    }

    /// The same on the host (the reference path)
    pub fn embed_host(&self, wav: &[f32]) -> Result<Vec<f32>> {
        self.net.embed_host(wav)
    }
}

/// Mono samples at `rate` to 24 kHz: the codec's resampler (a recording goes through the same one to either)
pub use nextsycl_codec12hz::resample;
