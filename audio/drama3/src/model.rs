//! Fixed audio.cpp GGUF layout, with the original Fish names in a metadata
//! array (the directory abbreviates long names). No embedded code is run.
use crate::{ffi, Row, CONTEXT, SEMANTIC};
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_fishcodec::{bytes, weights::Weights};
use nextsycl_gguf::{Gguf, Value};
use nextsycl_tok::Tokenizer;
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path, ptr, sync::Arc};

const EMB: &str = "model.language_model.embed_tokens.weight";
const BOOK: &str = "audio_decoder.codebook_embeddings.weight";
const EOS: usize = 248046;

pub fn open(path: &Path) -> Result<(Weights, Tokenizer)> {
    // Pin the entire metadata + tensor directory (including names, types,
    // shapes, offsets and embedded tokenizer) before using fixed-size kernels.
    // The catalog separately checks the hash of the entire file on download.
    let mut header = vec![0; 28_147_669];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|e| Error(format!("Drama 3 header: {e}")))?;
    if format!("{:x}", Sha256::digest(&header))
        != "8ebb7ff7a9dde180682ddfc6c4f7b4f68b5d51caaca4fdd62c262b21e36a7bea"
    {
        return Err(Error(
            "expected the Drama 3 Q4_K / Q8 tower GGUF from the drama-3 card".into(),
        ));
    }
    let mut g = Gguf::open(path).map_err(|e| Error(e.0))?;
    let bad = || Error("invalid audio.cpp file table".into());
    let list = |key: &str| g.meta(key).and_then(Value::as_array).ok_or_else(bad);
    let idx = list("audiocpp.embedded_files.names")?
        .iter()
        .position(|v| v.as_str() == Some("tokenizer.json"))
        .ok_or_else(bad)?;
    let offsets = list("audiocpp.embedded_files.offsets")?;
    let off = |i: usize| {
        offsets
            .get(i)
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .ok_or_else(bad)
    };
    let data = list("audiocpp.embedded_files.data")?
        .get(off(idx)?..off(idx + 1)?)
        .ok_or_else(bad)?;
    let raw = data
        .iter()
        .map(|v| v.as_u64().map(|x| x as u8).ok_or_else(bad))
        .collect::<Result<Vec<_>>>()?;
    let names = list("audiocpp.tensor_names")?
        .iter()
        .map(|v| {
            let n = v.as_str().ok_or_else(bad)?;
            Ok(if let Some(s) = n.strip_prefix("codec_weights/") {
                format!("c.{s}")
            } else {
                n.strip_prefix("model_weights/").ok_or_else(bad)?.to_owned()
            })
        })
        .collect::<Result<Vec<_>>>()?;
    g.rename_tensors(names).map_err(|e| Error(e.0))?;
    g.metadata.remove("audiocpp.embedded_files.data");
    let tok = Tokenizer::from_hf_json_text(std::str::from_utf8(&raw).map_err(|_| bad())?)
        .map_err(Error)?;
    for (key, n) in [
        ("latent_dim", 1024),
        ("quantizer_residual_codebooks", 9),
        ("rvq_transformer.window_size", 128),
    ] {
        g.metadata
            .insert(format!("fish_speech.codec.{key}"), Value::U(n));
    }
    Ok((Weights { g }, tok))
}

pub struct Model {
    pub gpu: Arc<Gpu>,
    w: Weights,
    layers: Vec<Vec<DevBuf>>,
    tower: Vec<Vec<DevBuf>>,
    norm: DevBuf,
    head: DevBuf,
    heads: Vec<DevBuf>,
    api: &'static ffi::Api,
}

impl Model {
    pub fn load(gpu: &Arc<Gpu>, w: Weights, log: &mut dyn FnMut(String)) -> Result<Self> {
        let api = ffi::api()?;
        let upload = |v: Vec<u8>| -> Result<DevBuf> {
            let b = DevBuf::new(gpu, v.len())?;
            b.write(0, &v)?;
            Ok(b)
        };
        let get = |name: &str| upload(w.g.read(w.tensor(name)?).map_err(|e| Error(e.0))?);
        let mut layers = Vec::new();
        for i in 0..40 {
            // Argument order of ns_audio_drama3_backbone.
            let p = format!("model.language_model.layers.{i}.");
            let mut names = vec!["input_layernorm.weight"];
            if i % 4 == 3 {
                names.extend([
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                    "self_attn.o_proj.weight",
                ]);
            } else {
                names.extend([
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.conv1d.weight",
                    "linear_attn.A_log",
                    "linear_attn.dt_bias",
                    "linear_attn.norm.weight",
                    "linear_attn.out_proj.weight",
                ]);
            }
            names.extend([
                "post_attention_layernorm.weight",
                "mlp.gate.weight",
                "mlp.shared_expert_gate.weight",
                "mlp.experts.gate_proj.weight",
                "mlp.experts.up_proj.weight",
                "mlp.experts.down_proj.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj.weight",
            ]);
            layers.push(
                names
                    .iter()
                    .map(|n| get(&format!("{p}{n}")))
                    .collect::<Result<_>>()?,
            );
            if i % 10 == 9 {
                log(format!("Drama 3 backbone {}/40", i + 1));
            }
        }
        let mut tower = Vec::new();
        for i in 0..13 {
            let (part, j, emb) = if i < 4 {
                ("_shared", i, "semantic_embedding")
            } else {
                ("", i - 4, "codebook_embedding")
            };
            let p = format!("audio_decoder_mtp{part}.layers.{j}");
            // Argument order of ns_audio_drama3_tower.
            let names = [
                emb,
                "enorm",
                "hnorm",
                "eh_proj",
                "transformer_layer.attention_norm",
                "transformer_layer.attention.wqkv",
                "transformer_layer.attention.q_norm",
                "transformer_layer.attention.k_norm",
                "transformer_layer.attention.wo",
                "transformer_layer.ffn_norm",
                "transformer_layer.feed_forward.w1",
                "transformer_layer.feed_forward.w3",
                "transformer_layer.feed_forward.w2",
                "final_layernorm",
            ];
            tower.push(
                names
                    .iter()
                    .map(|n| get(&format!("{p}.{n}.weight")))
                    .collect::<Result<_>>()?,
            );
        }
        let norm = get("model.language_model.norm.weight")?;
        let heads = (0..9)
            .map(|i| get(&format!("audio_decoder_mtp.heads.{i}.weight")))
            .collect::<Result<_>>()?;
        // Keep only allowed output rows. Index 0 stops, 1..=4096 are acoustic.
        let mut raw = w.raw_rows("lm_head.weight", EOS, EOS + 1)?;
        raw.extend(w.raw_rows("lm_head.weight", SEMANTIC, SEMANTIC + 4096)?);
        let head = upload(raw)?;
        Ok(Self {
            gpu: gpu.clone(),
            w,
            layers,
            tower,
            norm,
            head,
            heads,
            api,
        })
    }
}

type Pick<'a> = &'a mut dyn FnMut(&[f32]) -> Result<i32>;

pub struct Session<'a> {
    model: &'a Model,
    state: Vec<DevBuf>,
    x: DevBuf,
    scratch: DevBuf,
    unseen: DevBuf,
    main: DevBuf,
    residual: DevBuf,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model) -> Result<Self> {
        let g = &model.gpu;
        let mut state = Vec::new();
        for i in 0..53 {
            let linear = i < 40 && i % 4 != 3;
            let b = DevBuf::f32(
                g,
                if linear {
                    3 * 8192 + 32 * 128 * 128
                } else {
                    CONTEXT * 1024
                },
            )?;
            if linear {
                b.fill(0)?;
            }
            state.push(b);
        }
        Ok(Self {
            model,
            state,
            x: DevBuf::f32(g, 2048)?,
            scratch: DevBuf::f32(g, 65536)?,
            unseen: DevBuf::f32(g, 2048)?,
            main: DevBuf::f32(g, 4097)?,
            residual: DevBuf::f32(g, 1024)?,
        })
    }

    pub fn backbone(&self, row: &Row, pos: usize, draw: bool) -> Result<Vec<f32>> {
        let m = self.model;
        let mut x = m.w.rows(EMB, row.token, row.token + 1)?;
        if let Some(codes) = &row.codes {
            let mut unseen = vec![0.; 2048];
            for (i, c) in codes.iter().enumerate().skip(1) {
                let idx = i * 4096 + *c as usize;
                let e = m.w.rows(BOOK, idx, idx + 1)?;
                if i == 1 {
                    for (a, b) in x.iter_mut().zip(e) {
                        *a = (*a + b) * std::f32::consts::FRAC_1_SQRT_2;
                    }
                } else {
                    for (a, b) in unseen.iter_mut().zip(e) {
                        *a += b;
                    }
                }
            }
            self.unseen.write(0, &bytes(&unseen))?;
        }
        self.x.write(0, &bytes(&x))?;
        for (i, layer) in m.layers.iter().enumerate() {
            let args = layer.iter().map(DevBuf::ptr).collect::<Vec<_>>();
            // SAFETY: the checked layout fixes every layer shape, the host
            // pointer table is consumed synchronously, and state lives through sync.
            ffi::check(
                unsafe {
                    (m.api.backbone)(
                        m.gpu.raw(),
                        args.as_ptr(),
                        self.x.fp(),
                        self.scratch.fp(),
                        self.state[i].fp(),
                        pos as i32,
                        (i % 4 == 3) as i32,
                    )
                },
                "Drama 3 backbone",
            )?;
        }
        let weight = if draw { m.head.ptr() } else { ptr::null_mut() };
        // SAFETY: final norm runs also on teacher-forced rows. The optional
        // projection has exactly the 4097 packed rows allocated above.
        ffi::check(
            unsafe {
                (m.api.head)(
                    m.gpu.raw(),
                    m.norm.fp(),
                    weight,
                    self.x.fp(),
                    self.main.fp(),
                    4097,
                )
            },
            "semantic head",
        )?;
        if draw {
            self.main.to_f32()
        } else {
            Ok(vec![])
        }
    }

    pub fn tower(
        &self,
        pos: usize,
        input_audio: bool,
        mut codes: Option<&mut [i32; 10]>,
        mut sample: Option<Pick<'_>>,
    ) -> Result<()> {
        let m = self.model;
        for (i, layer) in m.tower.iter().enumerate() {
            let code = codes.as_ref().map_or(-1, |c| c[i.saturating_sub(4)]);
            let extra = if input_audio && i == 0 {
                self.unseen.fp()
            } else {
                ptr::null_mut()
            };
            let args = layer.iter().map(DevBuf::ptr).collect::<Vec<_>>();
            // SAFETY: same layout/lifetime guarantees as backbone. A -1
            // label means a non-semantic prompt row and skips the lookup.
            ffi::check(
                unsafe {
                    (m.api.tower)(
                        m.gpu.raw(),
                        args.as_ptr(),
                        self.x.fp(),
                        self.scratch.fp(),
                        self.state[40 + i].fp(),
                        pos as i32,
                        code,
                        extra,
                    )
                },
                "Drama 3 tower",
            )?;
            if i >= 4 {
                if let (Some(pick), Some(c)) = (&mut sample, &mut codes) {
                    // SAFETY: only project the 1024 valid residual codec rows.
                    ffi::check(
                        unsafe {
                            (m.api.head)(
                                m.gpu.raw(),
                                ptr::null(),
                                m.heads[i - 4].ptr(),
                                self.x.fp(),
                                self.residual.fp(),
                                1024,
                            )
                        },
                        "residual head",
                    )?;
                    c[i - 3] = pick(&self.residual.to_f32()?)?;
                }
            }
        }
        Ok(())
    }
}
impl Drop for Session<'_> {
    fn drop(&mut self) {
        let _ = self.model.gpu.sync();
    }
}
