//! The speaker encoders the speech engines share: a recording to the embedding a cloning model conditions on.
//!
//! - [`campp`]: CAM++ on Kaldi's 80-bin fbank ([`fbank`]) - FireRedTTS3 (512 numbers, a PyTorch checkpoint) and
//!   Ming-3.0-tts (192, an ONNX file);
//! - [`ecapa`]: the ECAPA-TDNN x-vector on a 128-band log mel at 24 kHz - Qwen3-TTS Base (and Libra's x-vector path)
//!   and Sophon (2,048 numbers, safetensors).
//!
//! Each engine builds its network's plan (plain weights) from its own weight format; the plan runs on the host (the
//! reference path) or on the card, through the audio kernel library's `ns_audio_spk_*` kernels
//! (`kernels/audio/speakerenc`, float32, one implementation for every engine). ZONOS3's speaker network is already on
//! the card in its own engine and is not here.

pub mod campp;
pub mod ecapa;
pub mod fbank;
mod ffi;
mod util;

pub use campp::Campp;
pub use ecapa::Ecapa;
pub use fbank::fbank;

/// A checkpoint tensor: its shape and values (float32)
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
