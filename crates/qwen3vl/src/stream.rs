//! Read the original Qwen3-VL 8B BF16 checkpoint for image conditioning.
//! The vision tower stays resident. Language matrices are expanded one
//! projection at a time so the image denoiser can stay on the same card.
use super::*;

const PREFIX: &str = "model.language_model.";
const LAYERS: usize = 36;
const WIDTH: usize = 4096;
const FF: usize = 12288;

fn validate(st: &SafeTensors) -> Result<()> {
    let size = std::fs::metadata(&st.path).map_err(|e| Error(e.to_string()))?.len();
    let tensor = |name: &str, shape: &[u64]| -> Result<()> {
        let t = st.need(name).map_err(ge)?;
        if t.dtype != "BF16"
            || t.shape != shape
            || t.bytes != 2 * shape.iter().product::<u64>()
            || t.offset.checked_add(t.bytes).is_none_or(|end| end > size)
        {
            return Err(Error(format!("{name}: expected BF16 {shape:?} inside Qwen3-VL 8B")));
        }
        Ok(())
    };
    let check = |name: &str, shape: &[u64]| tensor(&format!("{PREFIX}{name}"), shape);
    check("embed_tokens.weight", &[151936, 4096])?;
    check("norm.weight", &[4096])?;
    for i in 0..LAYERS {
        let layer = |name: &str, dims: &[u64]| check(&format!("layers.{i}.{name}.weight"), dims);
        for name in ["input_layernorm", "post_attention_layernorm"] {
            layer(name, &[4096])?;
        }
        for name in ["self_attn.q_norm", "self_attn.k_norm"] {
            layer(name, &[128])?;
        }
        for name in ["self_attn.q_proj", "self_attn.o_proj"] {
            layer(name, &[4096, 4096])?;
        }
        for name in ["self_attn.k_proj", "self_attn.v_proj"] {
            layer(name, &[1024, 4096])?;
        }
        for name in ["mlp.gate_proj", "mlp.up_proj"] {
            layer(name, &[12288, 4096])?;
        }
        layer("mlp.down_proj", &[4096, 12288])?;
    }
    let visual = |name: &str, shape: &[u64]| tensor(&format!("model.visual.{name}"), shape);
    let affine = |p: &str, dims: &[u64]| -> Result<()> {
        visual(&format!("{p}.weight"), dims)?;
        visual(&format!("{p}.bias"), &dims[..1])
    };
    visual("pos_embed.weight", &[2304, 1152])?;
    affine("patch_embed.proj", &[1152, 3, 2, 16, 16])?;
    for i in 0..27 {
        let block = |suffix: &str, dims: &[u64]| affine(&format!("blocks.{i}.{suffix}"), dims);
        block("norm1", &[1152])?;
        block("norm2", &[1152])?;
        block("attn.qkv", &[3456, 1152])?;
        block("attn.proj", &[1152, 1152])?;
        block("mlp.linear_fc1", &[4304, 1152])?;
        block("mlp.linear_fc2", &[1152, 4304])?;
    }
    for i in 0..4 {
        let p = if i == 3 {
            "merger".to_string()
        } else {
            format!("deepstack_merger_list.{i}")
        };
        affine(&format!("{p}.norm"), &[if i == 3 { 1152 } else { 4608 }])?;
        affine(&format!("{p}.linear_fc1"), &[4608, 4608])?;
        affine(&format!("{p}.linear_fc2"), &[4096, 4608])?;
    }
    if st.tensor("model.visual.blocks.27.norm1.weight").is_some()
        || st.tensor("model.visual.deepstack_merger_list.3.norm.weight").is_some()
    {
        return Err(Error("unexpected Qwen3-VL 8B vision depth".into()));
    }
    Ok(())
}

impl TextEncoder {
    /// Original Qwen3-VL 8B BF16 weights, for encoding only. The LM head
    /// and the token embedding matrix are never materialized on the card.
    pub fn load_bf16(file: &Path, tokenizer: &Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Self> {
        let st = SafeTensors::open(file).map_err(ge)?;
        validate(&st)?;
        let tok = Tokenizer::from_hf_json(tokenizer).map_err(Error)?;
        let norm = upload_f32(gpu, &st.f32(&format!("{PREFIX}norm.weight")).map_err(ge)?)?;
        let vision = vision::Vision::load(&st, gpu, log)?;
        log(format!(
            "qwen3vl: {LAYERS} BF16 layers streamed by projection on {}",
            gpu.name
        ));
        Ok(Self {
            vision: Some(vision),
            file: st,
            prefix: PREFIX,
            norm: Some(norm),
            tok,
            gpu: gpu.clone(),
            layers: Vec::new(),
            streamed: LAYERS,
            hidden: WIDTH,
            heads: 32,
            kv_heads: 8,
            ffn: FF,
            theta: 5_000_000.,
            hadamard: Vec::new(),
        })
    }
    pub(super) fn streamed_embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let t = self.file.need(&format!("{PREFIX}embed_tokens.weight")).map_err(ge)?;
        let mut out = Vec::with_capacity(ids.len() * WIDTH);
        let mut row = vec![0u8; WIDTH * 2];
        for &id in ids {
            self.file.read_into(t, id as u64 * (WIDTH * 2) as u64, &mut row).map_err(ge)?;
            out.extend(
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16)),
            );
        }
        Ok(out)
    }
}

pub(super) struct Projection<'a> {
    pub enc: &'a TextEncoder,
    pub nsd: &'a Nsd,
    pub index: usize,
    pub tokens: usize,
}

impl Projection<'_> {
    fn name(&self, suffix: &str) -> String {
        format!("{PREFIX}layers.{}.{suffix}.weight", self.index)
    }

    pub fn norms(&self) -> Result<[DevBuf; 4]> {
        let norm = |s| upload_f32(&self.enc.gpu, &self.enc.file.f32(&self.name(s)).map_err(ge)?);
        Ok([
            norm("input_layernorm")?,
            norm("post_attention_layernorm")?,
            norm("self_attn.q_norm")?,
            norm("self_attn.k_norm")?,
        ])
    }

    // The ordinary ConvRot path and the streamed BF16 path share attention,
    // M-RoPE, gated MLP, residual connections and deepstack in encode_taps.
    pub fn linear(&self, x: &DevBuf, out: &DevBuf, names: &[&str], quant: fn(&Layer) -> (&DevBuf, &DevBuf)) -> Result<()> {
        let k = x.floats() / self.tokens;
        let n = out.floats() / self.tokens;
        if let Some(l) = self.enc.layers.get(self.index) {
            let (w, s) = quant(l);
            return self.nsd.int8_linear(
                x.ptr(),
                Dt::F32,
                self.tokens,
                k,
                w.ptr(),
                n,
                s.ptr(),
                n,
                none(),
                out.ptr(),
                Dt::F32,
                GROUP,
            );
        }
        let gpu = &self.enc.gpu;
        let raw = DevBuf::new(gpu, n * k * 2)?;
        let mut offset = 0;
        for suffix in names {
            let t = self.enc.file.need(&self.name(suffix)).map_err(ge)?;
            if t.shape[1] != k as u64 {
                return Err(Error(format!("{}: wrong input width", t.name)));
            }
            raw.write(offset, &self.enc.file.read(t).map_err(ge)?)?;
            offset += t.bytes as usize;
        }
        if offset != raw.len {
            return Err(Error("wrong Qwen3-VL projection size".into()));
        }
        let w = DevBuf::f32(gpu, n * k)?;
        self.nsd.dequant(raw.ptr(), 30, n * k, w.ptr(), Dt::F32)?;
        self.nsd
            .linear(x.ptr(), Dt::F32, self.tokens, k, w.ptr(), n, none(), out.ptr(), Dt::F32)?;
        self.nsd.wait()
    }
}
