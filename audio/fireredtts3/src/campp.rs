//! The speaker encoder: CAM++ (3D-Speaker's `CAMPPlus`, the checkpoint `campplus_voxceleb.bin`, 512-d), a recording to the
//! embedding both the backbone's and the flow head's speaker projections read. The network and its Kaldi fbank front end
//! are the foundation crate `nextsycl-speakerenc`'s (shared with Ming-3.0-tts), which runs it on the card (the audio
//! library's `ns_audio_spk_*` kernels) unless `NS_FRT_CAMPP=host`, then on the host, float32, a few threads (about 0.17 s
//! for 8.5 s of speech): the reference path. This engine builds the plan from the checkpoint's state dict.

use std::path::Path;

use nextsycl_audio::Result;
pub use nextsycl_speakerenc::{fbank, Campp};

use crate::pth;

/// The plan from the PyTorch checkpoint at `path`
pub fn load(path: &Path) -> Result<Campp> {
    Campp::from_state_dict(&pth::load(path)?)
}
