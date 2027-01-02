//! The image server's routes (rpcgen `#[route]`): what it serves, what wfe/image, wfe/ocr and wfe/svg call
//! (`src/gen/routes.ts`) and what docs/api/image.openapi.yml lists, all from this table. Every route but /health is
//! internal (docs/api-standard.md: the front door and the switcher call it; the page through the door's /open/<id>/).
//! The bodies the front door relays are its methods' requests (home/methods.rs), taken as they came (`Given`: the
//! handlers read and check them as before); the answers typed here are held to their types as they are sent
//! (`Checked`), the others are untyped still.

use std::sync::atomic::Ordering;

use rpcgen::{route, routes, Checked, Rpc, Sent, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{edit_body, err, init_picture, ImageServer};
use crate::home::methods::{ImageLayersReq, ImageOcrReq, ImageRemoveBackgroundReq, ImageUpscaleReq, ImageVectorizeReq, VideoUpscaleReq};
use crate::page::{CancelReq, Cancelled, Cx, Fail, FileName, Given, Gpu, Health, ModelList};
use crate::serve::routes::ChatBody;

/// What OpenAI's images API takes here (/v1/images/generations, and the image server's own route): OpenAI's fields and
/// ours
#[derive(Serialize, Deserialize, Rpc)]
pub struct ImageGenerationsBody {
    /// what to draw
    pub prompt: String,
    /// the model's id (OpenAI's own names - dall-e-3, gpt-image-1 - mean the image model here; none: the loaded or first enabled one)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// pictures (each with the next seed)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 8, default = 1)]
    pub n: Option<i64>,
    /// WxH, e.g. 1024x1024, both multiples of the model's grid (default: the model's, or an init picture's aspect); auto: the default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// url (a link: GET it with the token) or b64_json (the PNG as base64)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// transparent: an alpha channel (a model that makes one: image.info's transparent)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// what not to draw (true guidance: cfg above 1)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// a model that rewrites prompts (Ideogram's magic prompt): false keeps the prompt as written, true rewrites it
    /// (absent: the model's default, on for Ideogram); the rewrite comes back as each picture's `modified_prompt`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magic_prompt: Option<bool>,
    /// sampling steps (also as num_inference_steps); a few-step model runs its own count
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// the guidance scale (also as guidance_scale, true_cfg_scale)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub seed: Option<i64>,
    /// ComfyUI's names (euler, euler_ancestral, dpmpp_2m ...: image.info's samplers)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// the schedule's shift (a model whose info says shift)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<f64>,
    /// LoRAs for this request: each "name:scale" (a registered LoRA's id or a file) or {name, scale}; [] unloads them
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"items": {"oneOf": [{"type": "string", "description": "name:scale"}, {"properties": {"name": {"type": "string"}, "scale": {"default": 1, "type": "number"}}, "required": ["name"], "type": "object"}]}}"#)]
    pub loras: Option<Vec<Value>>,
    /// the engine's own options, {NAME: value} (image.info lists them)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Map<String, Value>>,
    /// an init picture (base64 or a data: URL; also as init_image): a plain img2img from it, at strength below 1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// with an init picture: how far from it (0.05-1)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.05, max = 1)]
    pub strength: Option<f64>,
    /// what else the caller sent: the other names a field is taken by, request_id (the front door's job)
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// What OpenAI's edits take here (/v1/images/edits): JSON with the pictures as base64 or data: URLs, or the same fields
/// as a multipart form (image, image[] files; options and loras as JSON text)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ImageEditsBody {
    /// the instructions; they name the pictures ("the hat from picture 2")
    pub prompt: String,
    /// the pictures, the one to change first, then references (up to 8; also as image)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 8)]
    pub images: Option<Vec<String>>,
    /// how far from the first picture, 0.05-1 (1, the default: as far as a new one)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.05, max = 1, default = 1)]
    pub strength: Option<f64>,
    /// false: a plain img2img (the pictures do not condition)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub reference: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 8, default = 1)]
    pub n: Option<i64>,
    /// WxH (default: the last picture's aspect at the model's size)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// url or b64_json
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// a model that rewrites prompts (Ideogram's magic prompt): false keeps the prompt as written, true rewrites it
    /// (absent: the model's default, on for Ideogram); the rewrite comes back as each picture's `modified_prompt`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magic_prompt: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"items": {"oneOf": [{"type": "string", "description": "name:scale"}, {"properties": {"name": {"type": "string"}, "scale": {"default": 1, "type": "number"}}, "required": ["name"], "type": "object"}]}}"#)]
    pub loras: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Map<String, Value>>,
    /// what else the caller sent
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// The engine's own defaults (a request's absent fields)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Defaults {
    pub width: i64,
    pub height: i64,
    pub steps: i64,
    pub cfg: f64,
    pub sampler: String,
    pub schedule: String,
    pub shift: f64,
}

/// An instruction an OCR model is trained on
#[derive(Serialize, Deserialize, Rpc)]
pub struct OcrPromptInfo {
    pub id: String,
    pub prompt: String,
    /// what it reads
    pub title: String,
}

/// An option of the engine's own (a request sends it in `options`)
#[derive(Serialize, Deserialize, Rpc)]
pub struct EngineOptionInfo {
    pub name: String,
    /// what its value looks like ("" a flag)
    pub value: String,
    pub help: String,
}

/// A LoRA registered for the model
#[derive(Serialize, Deserialize, Rpc)]
pub struct LoraInfo {
    pub id: String,
    pub title: String,
    /// the scale it is merged at now; null: not loaded
    pub loaded: Option<f64>,
}

/// The sizes an engine offers: aspect ratios ("W:H") and pixel budgets
#[derive(Serialize, Deserialize, Rpc)]
pub struct SizesInfo {
    pub ratios: Vec<String>,
    pub pixels: Vec<i64>,
}

/// A variant an upscaler offers
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaleInfo {
    pub variant: String,
    pub about: String,
    pub scales: Vec<i64>,
    /// the denoise levels it takes (empty: none)
    pub noise: Vec<i64>,
}

/// The model and what it takes; while it loads, the model and `loading` only (and the load and idle stamps)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Info {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loading: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// it takes pictures (edits)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<bool>,
    /// it reads pictures (an OCR model: the OCR page)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reads: Option<bool>,
    /// it takes guidance: cfg above 1 and a negative prompt
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<bool>,
    /// the grid the picture's sides are multiples of
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<i64>,
    /// "transparent" gives an alpha channel
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transparent: Option<bool>,
    /// the schedule's shift can be set
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<bool>,
    /// the aspect ratios and pixel budgets it offers for a size (null: any size on its grid)
    #[serde(default)]
    pub sizes: Option<SizesInfo>,
    /// the most pictures an edit takes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pictures: Option<i64>,
    /// the most pages a reading takes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pages: Option<i64>,
    /// an OCR model's instructions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<Vec<OcrPromptInfo>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defaults: Option<Defaults>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samplers: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedules: Option<Vec<String>>,
    /// the engine's own per-request options (sent as `options`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<EngineOptionInfo>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loras: Option<Vec<LoraInfo>>,
    /// it keeps what it makes (an output directory: links, the history)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saves: Option<bool>,
    /// it serves its page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wfe: Option<bool>,
    /// it writes pictures as SVG (a vectorizer)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectorize: Option<bool>,
    /// it removes backgrounds (a remover)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remove_background: Option<bool>,
    /// it takes pictures apart into layers (image.layers)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<bool>,
    /// an upscaler's variants (empty: it draws)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale: Option<Vec<UpscaleInfo>>,
    /// when its model finished loading (Unix seconds)
    pub loaded_at: f64,
    /// it ends after this many idle seconds (--idle-exit; null: never), idle since (Unix seconds)
    pub idle_exit_s: Option<i64>,
    pub idle_since: Option<f64>,
}

/// A picture made: its link (response_format url) or its PNG (b64_json)
#[derive(Serialize, Deserialize, Rpc)]
pub struct PictureMade {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// the prompt the model ran: the request's, or the caption its own magic prompt wrote from it (Ideogram)
    pub revised_prompt: String,
    /// the model rewrote the prompt (magic prompt): `revised_prompt` is the rewrite
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magic_prompt: Option<bool>,
    /// the prompt as the model rewrote it (magic prompt on), for the caller to read or reuse; absent when the prompt ran
    /// as written
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_prompt: Option<String>,
    pub seed: i64,
    pub width: i64,
    pub height: i64,
}

/// How pictures were made
#[derive(Serialize, Deserialize, Rpc)]
pub struct PicturesRun {
    pub seconds: f64,
    pub steps: i64,
    /// the first picture's; the n-th is seed + n
    pub seed: i64,
    /// name:scale, as merged
    pub loras: Vec<String>,
    /// the card's energy, watt-hours
    pub wh: Option<f64>,
}

/// OpenAI's images answer, with how they were made (`nextsycl`)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Pictures {
    pub created: i64,
    pub data: Vec<PictureMade>,
    pub nextsycl: PicturesRun,
}

/// An SVG written
#[derive(Serialize, Deserialize, Rpc)]
pub struct Svg {
    /// the SVG: complete (a model the limit stopped short has what it wrote cut back and closed)
    pub svg: String,
    /// it is complete and parses
    pub closed: bool,
    /// the length limit stopped the model before </svg>
    pub truncated: bool,
    /// the engine changed the model's text (cut, closed, a namespace added)
    pub repaired: bool,
    pub tokens: i64,
    /// the sequence length it was held to
    pub max_length: i64,
    /// the SVG parses as XML (checked here), else the parser's reason
    pub valid: bool,
    pub parse_error: Option<String>,
    /// render: true - the SVG drawn here: a PNG (base64), its size; or why it could not be drawn
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_width: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_height: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_error: Option<String>,
}

/// How an SVG was written
#[derive(Serialize, Deserialize, Rpc)]
pub struct VectorizeRun {
    pub seconds: f64,
    pub prompt_seconds: f64,
    pub prompt_tokens: i64,
    pub tokens: i64,
    pub tok_s: f64,
    /// prompt tokens (the picture's and the prompt's) read a second
    pub pp_tok_s: f64,
    pub wh: Option<f64>,
}

/// A picture written as SVG
#[derive(Serialize, Deserialize, Rpc)]
pub struct Vectorized {
    pub created: i64,
    pub model: String,
    pub data: Vec<Svg>,
    pub nextsycl: VectorizeRun,
}

/// A picture or a clip upscaled: its link or its bytes (b64_json)
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaledItem {
    pub width: i64,
    pub height: i64,
    pub variant: String,
    /// the factor made
    pub scale: i64,
    pub noise: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// a clip: its frames, frame rate (as ffprobe gives it, 24/1) and file name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// How an upscale went
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaleRun {
    pub seconds: f64,
    /// a picture: its tiles and their side
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile: Option<i64>,
    /// a clip: its frames and frames a second made
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps_done: Option<f64>,
    pub wh: Option<f64>,
}

/// A picture or a clip upscaled
#[derive(Serialize, Deserialize, Rpc)]
pub struct Upscaled {
    pub created: i64,
    pub data: Vec<UpscaledItem>,
    pub nextsycl: UpscaleRun,
}

/// A picture with its background removed: the RGBA picture (and the mask) as links or bytes
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOutItem {
    /// the picture's own size
    pub width: i64,
    pub height: i64,
    /// the model that made it
    pub model: String,
    /// the RGBA PNG (its own colours, the mask as straight alpha): a link (response_format url) or base64
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// with mask: true, the 8-bit grey PNG of the mask alone
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_b64_json: Option<String>,
}

/// How a background removal went
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOutRun {
    pub seconds: f64,
}

/// A picture's background removed
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOut {
    pub created: i64,
    pub data: Vec<CutOutItem>,
    pub nextsycl: CutOutRun,
}

/// One layer of a picture taken apart: its link (url) or its PNG (b64_json); the front door adds `id`, its blob
#[derive(Serialize, Deserialize, Rpc)]
pub struct LayerItem {
    /// its place in the stack
    pub index: i64,
    /// the working size
    pub width: i64,
    pub height: i64,
    /// the RGBA PNG (straight alpha): a link (response_format url / blob) or base64
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// How a decomposition went
#[derive(Serialize, Deserialize, Rpc)]
pub struct LayersRun {
    pub seconds: f64,
    /// the card's energy over the request, watt-hours
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wh: Option<f64>,
    pub steps: i64,
    pub seed: i64,
}

/// A picture taken apart into layers
#[derive(Serialize, Deserialize, Rpc)]
pub struct Layers {
    pub created: i64,
    pub model: String,
    /// the layers, the bottom one first as the model returns them
    pub data: Vec<LayerItem>,
    /// what the layers were made under: the request's prompt, or the one the model wrote
    pub caption: String,
    /// the model wrote the caption (the request gave none)
    pub captioned: bool,
    /// the layers asked for
    pub layers: i64,
    pub width: i64,
    pub height: i64,
    pub steps: i64,
    pub cfg: f64,
    pub resolution: i64,
    pub seed: i64,
    pub nextsycl: LayersRun,
}

/// A reading (OCR): the text and how it went
#[derive(Serialize, Deserialize, Rpc)]
pub struct Reading {
    pub created: i64,
    pub model: String,
    /// as the model wrote it (its layout markup kept; several pages: a <PAGE> mark before each)
    pub text: String,
    pub prompt: String,
    pub pages: i64,
    pub tokens: i64,
    pub prompt_tokens: i64,
    pub prompt_seconds: f64,
    pub read_tok_s: f64,
    pub write_seconds: f64,
    pub tok_s: f64,
    pub seconds: f64,
    pub wh: Option<f64>,
}

/// What /internal_api/videos/depth takes: a clip on this machine and the depth control video to make of it (the
/// front door's video.control with control depth sends it)
#[derive(Serialize, Deserialize, Rpc)]
pub struct VideoDepthBody {
    /// the source clip: a path on this machine (a file of the clips directory)
    pub path: String,
    /// the control video's name: ref_<unix>_<stem>-depth.mp4
    pub name: String,
    /// the canvas: the source scaled to cover it and cut in the middle
    #[serde(deserialize_with = "rpcgen::de::int")]
    pub width: i64,
    #[serde(deserialize_with = "rpcgen::de::int")]
    pub height: i64,
    /// frames at 24 fps; a shorter source holds its last frame
    #[serde(deserialize_with = "rpcgen::de::int")]
    pub frames: i64,
    /// seconds into the source
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, default = 0)]
    pub start_s: Option<f64>,
    /// this server's model (another: 404)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the front door's job id (POST /internal_api/cancel {id} stops it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// A depth control video made
#[derive(Serialize, Deserialize, Rpc)]
pub struct DepthVideo {
    /// its name, and where it was written (this server's output directory: the front door moves it beside the clips)
    pub name: String,
    pub path: String,
    /// frames written
    pub frames: i64,
    /// the clip's depth range that became black to white
    pub range: Vec<f64>,
    pub seconds: f64,
    /// the depth's seconds a frame (the network and the host's resizes; decoding and encoding apart)
    pub frame_seconds: f64,
    pub model: String,
    pub wh: Option<f64>,
}

/// What /internal_api/images/depth takes: a picture
#[derive(Serialize, Deserialize, Rpc)]
pub struct ImageDepthBody {
    /// the picture: PNG, JPEG or WebP as base64 or a data: URL
    pub image: String,
    /// this server's model (another: 404)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// url (a link: GET it with the token) or b64_json (the PNG as base64, the default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// the front door's job id (POST /internal_api/cancel {id} stops it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// A picture's depth map: the grey PNG as a link or base64
#[derive(Serialize, Deserialize, Rpc)]
pub struct DepthItem {
    /// the picture's own size
    pub width: i64,
    pub height: i64,
    pub model: String,
    /// the depth values that became black and white (relative inverse depth, the model's own scale)
    pub range: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// How a depth estimate went
#[derive(Serialize, Deserialize, Rpc)]
pub struct DepthRun {
    pub seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wh: Option<f64>,
}

/// A picture's depth map
#[derive(Serialize, Deserialize, Rpc)]
pub struct DepthMap {
    pub created: i64,
    pub data: Vec<DepthItem>,
    pub nextsycl: DepthRun,
}

/// The card: its name, memory, power and temperatures
#[route(get = "/internal_api/gpu", tags = "page")]
fn gpu(s: &ImageServer, _cx: &mut Cx) -> Result<Checked<Gpu>, Fail> {
    Ok(Checked::new(s.gpu_json()))
}

/// Whether the server answers: ok, or loading (HTTP 503) while its engine loads
#[route(get = "/health", tags = "page")]
fn health(s: &ImageServer, cx: &mut Cx) -> Result<Sent<Health>, Fail> {
    let loaded = s.engine.try_lock().map(|e| e.is_some()).unwrap_or(true);
    cx.json(if loaded { 200 } else { 503 }, &json!(Health { status: if loaded { "ok" } else { "loading" }.into() }));
    Ok(Sent::new())
}

/// The model served, as OpenAI lists models
#[route(get = "/internal_api/v1/models", tags = "openai")]
fn models(s: &ImageServer, _cx: &mut Cx) -> Result<ModelList, Fail> {
    Ok(ModelList::of(&s.model))
}

/// The model and what it takes: its defaults, samplers, LoRAs, options; an OCR model's instructions, an upscaler's variants
#[route(get = "/internal_api/info", tags = "page")]
fn info(s: &ImageServer, _cx: &mut Cx) -> Result<Checked<Info>, Fail> {
    let mut info = s.info();
    crate::idle::stamp(&mut info, s.loaded_at, s.idle);
    Ok(Checked::new(info))
}

/// What the server is doing now (the page polls it): busy, and what it is making and how far it is
#[route(get = "/internal_api/progress", tags = "page")]
fn progress(s: &ImageServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut p = s.progress.lock().unwrap().clone();
    p["waiting"] = json!(s.waiting.load(Ordering::Relaxed));
    p["request_id"] = json!(s.cancel.current());
    Ok(Untyped(p))
}

/// What the server made since it started, newest first ({data: [...]}; files deleted since drop out)
#[route(get = "/internal_api/history", tags = "page")]
fn history(s: &ImageServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    // files deleted since (system.files.delete) drop out
    let mut h = s.history.lock().unwrap();
    if let Some(d) = &s.out_dir {
        h.retain(|e| e["url"].as_str().and_then(|u| u.rsplit('/').next()).is_none_or(|f| d.join(f).exists()));
    }
    Ok(Untyped(json!({"data": h.iter().collect::<Vec<_>>()})))
}

/// Stops a request: the one named (the front door's job, running or waiting), else the one running
#[route(post = "/internal_api/cancel", tags = "page")]
fn cancel(s: &ImageServer, _cx: &mut Cx, req: Given<CancelReq>) -> Result<Cancelled, Fail> {
    let busy = s.progress.lock().unwrap()["busy"] == true;
    let id = req.0["id"].as_str().map(str::to_string);
    let running = s.cancel.request(id.as_deref(), busy);
    Ok(Cancelled { cancelled: running, id })
}

/// A picture (or an upscaled clip) made here, by the name its answer's link ends in
#[route(get = "/internal_api/files/{name}", tags = "files", produces = "image/png, video/mp4")]
fn file(s: &ImageServer, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    s.file(&mut cx.s, &req.name, &cx.cors);
    Ok(Sent::new())
}

/// Pictures from a prompt (OpenAI's images API, and ours: steps, seed, sampler, schedule, cfg, negative_prompt, loras, options); an init picture (image) makes it a plain img2img
#[route(post = "/internal_api/v1/images/generations", tags = "openai")]
fn generations(s: &ImageServer, cx: &mut Cx, req: Given<ImageGenerationsBody>) -> Result<Checked<Pictures>, Fail> {
    let mut body = req.0;
    // an init picture: a plain img2img (the denoise starts from it; it is no edit's reference)
    let mut pics = Vec::new();
    if let Some(i) = ["image", "init_image"].iter().find_map(|k| body[*k].as_str().filter(|v| !v.is_empty())).map(str::to_string) {
        pics.push(init_picture(&i).map_err(|m| (400, m))?);
        body["reference"] = json!(false);
    }
    s.generate(&body, &cx.base(), pics).map(Checked::new)
}

/// An edit: pictures (up to 8) and the instructions, as OpenAI's multipart form (image, image[] files) or JSON with images (base64 / data URLs)
#[route(post = "/internal_api/v1/images/edits", tags = "openai", body = "json, multipart", form = "ImageEditsBody")]
fn edits(s: &ImageServer, cx: &mut Cx) -> Result<Checked<Pictures>, Fail> {
    let (body, pics) = edit_body(&cx.req).map_err(|m| (400, m))?;
    s.generate(&body, &cx.base(), pics).map(Checked::new)
}

/// A picture written as SVG by a vectorizer (StarVector, Unlimited-SVG): the SVG closed and checked as XML (valid,
/// parse_error); render: true adds the SVG drawn here (png, its longer side render_size); the SVG so far is in
/// /internal_api/progress while it is written. The public call is image.vectorize (or image.svg) on the front door
#[route(post = "/internal_api/images/vectorize", alias = "/internal_api/svg", tags = "internal")]
fn vectorize(s: &ImageServer, _cx: &mut Cx, req: Given<ImageVectorizeReq>) -> Result<Checked<Vectorized>, Fail> {
    s.vectorize(&req.0).map(Checked::new)
}

/// A picture's background removed (BiRefNet, IS-Net, RMBG-3.0): the RGBA PNG and with mask the mask, linked or as base64
#[route(post = "/internal_api/images/remove-background", tags = "internal")]
fn remove_background(s: &ImageServer, cx: &mut Cx, req: Given<ImageRemoveBackgroundReq>) -> Result<Checked<CutOut>, Fail> {
    s.remove_background(&req.0, &cx.base()).map(Checked::new)
}

/// A picture taken apart into RGBA layers (Qwen-Image-Layered): each a link, or the PNG as base64; the denoising step is in
/// /internal_api/progress. The public call is image.layers on the front door
#[route(post = "/internal_api/images/layers", tags = "internal")]
fn layers(s: &ImageServer, cx: &mut Cx, req: Given<ImageLayersReq>) -> Result<Checked<Layers>, Fail> {
    s.layers(&req.0, &cx.base()).map(Checked::new)
}

/// A picture upscaled (Real-ESRGAN, waifu2x, SeedVR2): a link, or the PNG as base64
#[route(post = "/internal_api/images/upscale", tags = "internal")]
fn upscale(s: &ImageServer, cx: &mut Cx, req: Given<ImageUpscaleReq>) -> Result<Checked<Upscaled>, Fail> {
    s.upscale(&req.0, &cx.base()).map(Checked::new)
}

/// A clip upscaled frame by frame (ffmpeg decodes and encodes, the audio copied): the MP4 linked, or as base64
#[route(post = "/internal_api/videos/upscale", tags = "internal")]
fn upscale_video(s: &ImageServer, cx: &mut Cx, req: Given<VideoUpscaleReq>) -> Result<Checked<Upscaled>, Fail> {
    s.upscale_video(&req.0, &cx.base()).map(Checked::new)
}

/// A picture's depth map (a depth model: Depth Anything V2): near bright, as a grey PNG its size, a link or base64; the depth values
/// that became black and white come back as `range`
#[route(post = "/internal_api/images/depth", tags = "internal")]
fn depth_image(s: &ImageServer, cx: &mut Cx, req: Given<ImageDepthBody>) -> Result<Checked<DepthMap>, Fail> {
    s.depth_image(&req.0, &cx.base()).map(Checked::new)
}

/// A clip made a depth control video (a depth model: Depth Anything V2) - every frame's depth, the clip scaled by one
/// range, near bright - written in this server's output directory
#[route(post = "/internal_api/videos/depth", tags = "internal")]
fn depth_video(s: &ImageServer, _cx: &mut Cx, req: Given<VideoDepthBody>) -> Result<Checked<DepthVideo>, Fail> {
    s.depth_video(&req.0).map(Checked::new)
}

/// Pages read (an OCR model): pictures or PDFs, the text as the model writes it; the text so far is in /internal_api/progress
#[route(post = "/internal_api/ocr", tags = "internal")]
fn ocr(s: &ImageServer, _cx: &mut Cx, req: Given<ImageOcrReq>) -> Result<Checked<Reading>, Fail> {
    s.ocr(&req.0).map(Checked::new)
}

/// OpenAI's chat for a vectorizer (the front door's /v1/chat/completions for such a model): the picture an image_url
/// part of the last user message, the SVG the assistant's content; stream for server-sent events
#[route(post = "/internal_api/v1/chat/completions", tags = "openai", produces = "application/json, text/event-stream")]
fn chat(s: &ImageServer, cx: &mut Cx, req: Given<ChatBody>) -> Result<Sent<Untyped>, Fail> {
    let cors = cx.cors.clone();
    s.chat_svg(&mut cx.s, &req.0, &cors);
    Ok(Sent::new())
}

routes![sync ImageServer, Cx, Fail; gpu, health, models, info, progress, history, cancel, file, generations, edits, vectorize, remove_background, layers,
        upscale, upscale_video, depth_image, depth_video, ocr, chat];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<ImageServer, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<ImageServer, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the pages' client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// An error in OpenAI's shape (what the routes answer)
pub(super) fn fail(m: String) -> Value {
    err(m)
}
