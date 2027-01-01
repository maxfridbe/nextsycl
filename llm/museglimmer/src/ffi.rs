//! The kernels this engine runs, bound from the language kind's kernel library by name: its own
//! (`kernels/llm/museglimmer/mg.h`) and the generic ones of the glm5next engine's (`kernels/llm/glm5next/glm.h`: the
//! products from the stored blocks, the norms, SwiGLU, the half GEMM).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
/// ns_mg_top16_scratch (T) and ns_mg_top16 (x, ids, vals, T, n, scratch)
type Top16Scratch = unsafe extern "C" fn(i64) -> usize;
type Top16 = unsafe extern "C" fn(G, *const f32, *mut i32, *mut f32, i64, i64, M) -> c_int;

#[allow(clippy::type_complexity)]
pub struct Api {
    // glm.h
    pub dequant: unsafe extern "C" fn(G, c_int, P, usize, *mut f32) -> c_int,
    pub gemm: unsafe extern "C" fn(G, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub swiglu_clamp: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, f32) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(G, *const f32, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int,
    // mg.h
    pub qk_norm_rope: unsafe extern "C" fn(G, *const f32, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, c_int, f32, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, c_int) -> i64,
    /// (q, kc, vc, T, Hq, Hkv, D, cap, p0, win, causal, out, scratch)
    pub attn: unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, c_int, *mut f32, *mut f32) -> c_int,
    pub put_cols: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub get_cols: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, *const f32, *mut i32, i64, i64) -> c_int,
    /// (logits, out, T, n, temperature, top_p, seed, pos0)
    pub sample: unsafe extern "C" fn(G, *const f32, *mut i32, i64, i64, f32, f32, u64, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub softcap: unsafe extern "C" fn(G, *mut f32, i64, f32, f32) -> c_int,
    pub gate_mul: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub rms_add: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub dconv: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64, i64, c_int) -> c_int,
    pub pick: unsafe extern "C" fn(G, *const f32, *const i32, *mut f32, i64, i64, i64) -> c_int,
    pub topk: unsafe extern "C" fn(G, *const f32, *mut i32, i64, i64, i64, i64) -> c_int,
    pub layer_norm: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub gemm_batch: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub gemm_batch_nn: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub gather: unsafe extern "C" fn(G, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    pub expand_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub expand_f32: unsafe extern "C" fn(G, c_int, P, i64, *mut f32) -> c_int,
    pub bias_act: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64, c_int) -> c_int,
    pub to_f16_rows: unsafe extern "C" fn(G, *const f32, *mut u16, *mut f32, i64, i64) -> c_int,
    pub vit_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, *const f32) -> c_int,
    pub vit_heads: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64, i64, c_int) -> c_int,
    pub softmax_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    pub vit_shuffle: unsafe extern "C" fn(G, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    // ink.h (the inkling2 engine's): n values of NVFP4 blocks (type 40) as float32 or half - a Basalt pack's plain path
    pub nvfp4_f32: unsafe extern "C" fn(G, c_int, P, i64, *mut f32) -> c_int,
    pub nvfp4_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub fn api() -> nextsycl_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuild it: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in glm.h / mg.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            dequant: sym!("ns_dequant"),
            gemm: sym!("ns_gemm"),
            rms_norm: sym!("ns_rms_norm"),
            swiglu_clamp: sym!("ns_swiglu_clamp"),
            dequant_f16: sym!("ns_dequant_f16"),
            to_f16: sym!("ns_to_f16"),
            gemm_f16: sym!("ns_gemm_f16"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            qk_norm_rope: sym!("ns_mg_qk_norm_rope"),
            kv_store: sym!("ns_mg_kv_store"),
            attn_scratch: sym!("ns_mg_attn_scratch"),
            attn: sym!("ns_mg_attn"),
            put_cols: sym!("ns_mg_put_cols"),
            get_cols: sym!("ns_mg_get_cols"),
            argmax: sym!("ns_mg_argmax"),
            sample: sym!("ns_mg_sample"),
            add: sym!("ns_add"),
            softcap: sym!("ns_mg_softcap"),
            gate_mul: sym!("ns_mg_gate_mul"),
            rms_add: sym!("ns_mg_rms_add"),
            dconv: sym!("ns_mg_dconv"),
            pick: sym!("ns_mg_pick"),
            topk: sym!("ns_topk"),
            layer_norm: sym!("ns_layer_norm"),
            gemm_batch: sym!("ns_gemm_batch"),
            gemm_batch_nn: sym!("ns_gemm_batch_nn"),
            nvfp4_f32: sym!("ns_ink2_dequant"),
            nvfp4_f16: sym!("ns_ink2_dequant_f16"),
            gather: sym!("ns_gather"),
            expand_f16: sym!("ns_mg_expand_f16"),
            expand_f32: sym!("ns_mg_expand_f32"),
            bias_act: sym!("ns_mg_bias_act"),
            to_f16_rows: sym!("ns_mg_to_f16_rows"),
            vit_rope: sym!("ns_mg_vit_rope"),
            vit_heads: sym!("ns_mg_vit_heads"),
            softmax_rows: sym!("ns_mg_softmax_rows"),
            vit_shuffle: sym!("ns_mg_vit_shuffle"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// A call's return code as a result (the reason from the library)
pub fn check(rc: c_int, what: &str) -> nextsycl_core::Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextsycl_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextsycl_core::Error(format!("{what}: {why}")))
}

/// The silo's kernels (kernels/llm/museglimmer/silo/silo.h, dist/silo/libnextsycl-museglimmer.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    pub q8r_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub q8r_scales_at: unsafe extern "C" fn(i64, i64) -> usize,
    pub q8r_pack: unsafe extern "C" fn(G, P, i64, i64, M) -> c_int,
    pub q8r_from_f32: unsafe extern "C" fn(G, *const f32, i64, i64, M) -> c_int,
    pub xq_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    /// (a, b, op: 0 a, 1 a sigmoid(b), 2 silu(a) b, xq, n_in, ncols)
    pub xq: unsafe extern "C" fn(G, *const f32, *const f32, c_int, M, i64, i64) -> c_int,
    pub rms_xq: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, M, i64, i64, f32) -> c_int,
    /// (out, post norm weight, its eps, x, next norm weight, its eps, xq, rows, C)
    pub post_rms_xq: unsafe extern "C" fn(G, *const f32, *const f32, f32, *mut f32, *const f32, f32, M, i64, i64) -> c_int,
    /// (quants, scales, xq, y, n_in, n_out, ncols)
    pub mmvq: unsafe extern "C" fn(G, P, P, P, *mut f32, i64, i64, i64) -> c_int,
    pub q8r_f16: unsafe extern "C" fn(G, P, P, i64, i64, *mut u16) -> c_int,
    /// K-quants (type: ggml's code; n_in)
    pub kr_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub kr_row_bytes: unsafe extern "C" fn(c_int, i64) -> usize,
    /// (type, raw blocks, rows, n_in, dst)
    pub kr_pack: unsafe extern "C" fn(G, c_int, P, i64, i64, M) -> c_int,
    /// (type, repacked, xq, y, n_in, n_out, ncols)
    pub kr_mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int,
    /// the reference kernels' products, the bits the defaults must give (`llm kernels` compares them; None: a silo
    /// without them)
    pub kr_mmvq_ref: Option<unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int>,
    pub mmvq_ref: Option<unsafe extern "C" fn(G, P, P, P, *mut f32, i64, i64, i64) -> c_int>,
    pub kr_f16: unsafe extern "C" fn(G, c_int, P, i64, i64, *mut u16) -> c_int,
    pub attn_prompt_supported: unsafe extern "C" fn(i64, i64, i64, i64) -> c_int,
    pub attn_prompt: unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub attn_decode_supported: unsafe extern "C" fn(i64, i64, i64, i64) -> c_int,
    pub attn_block_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64,
    pub attn_block: unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub attn_decode_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64,
    pub attn_decode: unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    // TurboQuant caches (tq.cpp)
    /// (d, bits)
    pub tq_row_bytes: unsafe extern "C" fn(i64, c_int) -> i64,
    /// (key bits, value bits)
    pub tq_supported: unsafe extern "C" fn(c_int, c_int) -> c_int,
    /// (kb, vb, k, v, kmu (nullable), T, Hkv, cap, p0, ktab, vtab, kc, vc)
    pub tq_store: unsafe extern "C" fn(G, c_int, c_int, *const f32, *const f32, *const f32, i64, i64, i64, i64, *const f32, *const f32, M, M) -> c_int,
    /// (x, n, tab, inverse)
    pub tq_rotate: unsafe extern "C" fn(G, *mut f32, i64, *const f32, c_int) -> c_int,
    /// (kb, vb, q, kc, vc, T, Hq, Hkv, D, cap, p0, win, out, ktab, vtab)
    pub tq_attn_prompt: unsafe extern "C" fn(G, c_int, c_int, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *const f32, *const f32) -> c_int,
    /// (kb, vb, q, kc, vc, T, Hq, Hkv, D, cap, p0, win, out, scratch, ktab, vtab)
    pub tq_attn_decode: unsafe extern "C" fn(G, c_int, c_int, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32, *const f32, *const f32)
                                             -> c_int,
    // draft trees (tree.cpp)
    /// (x, xs, y, ys, T, H, D, w, eps, rope, theta, p0, depths on the device)
    pub tree_rope: unsafe extern "C" fn(G, *const f32, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, c_int, f32, i64, *const i32) -> c_int,
    /// (T, Hq, Hkv, D, p0, win, depths in host memory)
    pub attn_tree_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, *const i32) -> i64,
    /// (q, kc, vc, T, Hq, Hkv, D, cap, p0, win, out, scratch, depths (host), table (device))
    pub attn_tree: unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32, *const i32, *const i32) -> c_int,
    /// (kb, vb, q, kc, vc, T, Hq, Hkv, D, cap, p0, win, out, scratch, ktab, vtab, depths (host), table (device))
    pub tq_attn_tree: unsafe extern "C" fn(G, c_int, c_int, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32, *const f32, *const f32,
                                           *const i32, *const i32) -> c_int,
    /// the two above as before round 4 (`llm kernels` checks the defaults' bits against them; None: a silo without them)
    #[allow(clippy::type_complexity)]
    pub attn_tree_ref: Option<unsafe extern "C" fn(G, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32, *const i32, *const i32) -> c_int>,
    #[allow(clippy::type_complexity)]
    pub tq_attn_tree_ref: Option<unsafe extern "C" fn(G, c_int, c_int, *const f32, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32, *const f32,
                                                      *const f32, *const i32, *const i32) -> c_int>,
    /// (kc, vc, heads, cap, key bytes, value bytes, p0, path (device), m)
    pub keep_path: unsafe extern "C" fn(G, M, M, i64, i64, i64, i64, i64, *const i32, i64) -> c_int,
    /// (x, ids, vals, T, n)
    pub top256: unsafe extern "C" fn(G, *const f32, *mut i32, *mut f32, i64, i64) -> c_int,
    /// joined (fuse.cpp): (y, ys, T, Hq, Hkv, D, q norm, k norm, eps, rope, theta, p0, depths (device; nullable), q out, k out, v out,
    /// kc, vc (nullable), cap)
    #[allow(clippy::type_complexity)]
    pub qkv_rope: Option<unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, i64, *const f32, *const f32, f32, c_int, f32, i64, *const i32, *mut f32, *mut f32,
                                               *mut f32, M, M, i64) -> c_int>,
    /// (a, a's row stride, b, b's row stride, op, xq, n_in, ncols)
    pub xq_s: Option<unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, c_int, M, i64, i64) -> c_int>,
    /// post_rms_xq's arguments (C at most 8192)
    pub post_rms_xq_r: Option<unsafe extern "C" fn(G, *const f32, *const f32, f32, *mut f32, *const f32, f32, M, i64, i64) -> c_int>,
    /// the drafter's 16 candidates a row and their values (x, ids, vals, T, n, scratch: top16_scratch(T) bytes)
    pub top16: Option<(Top16Scratch, Top16)>,
}

/// The silo's library: named after the engine's directory (the architecture's name has a dash)
pub const SILO: &str = "museglimmer";

/// The silo (None: the shared kernels for everything)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    static S: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    S.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo(SILO).map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in silo.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        // a symbol a silo may lack (None then)
        macro_rules! opt {
            ($name:literal) => {{
                let p = lib.symbol($name);
                // SAFETY: the symbol, when there, is declared in silo.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, _>(p) })
            }};
        }
        Ok(Some(Silo {
            path: lib.path.clone(),
            q8r_bytes: sym!("ns_mg_q8r_bytes"),
            q8r_scales_at: sym!("ns_mg_q8r_scales_at"),
            rms_xq: sym!("ns_mg_rms_xq"),
            post_rms_xq: sym!("ns_mg_post_rms_xq"),
            q8r_pack: sym!("ns_mg_q8r_pack"),
            q8r_from_f32: sym!("ns_mg_q8r_from_f32"),
            xq_bytes: sym!("ns_mg_xq_bytes"),
            xq: sym!("ns_mg_xq"),
            mmvq: sym!("ns_mg_mmvq"),
            q8r_f16: sym!("ns_mg_q8r_f16"),
            kr_supported: sym!("ns_mg_kr_supported"),
            kr_row_bytes: sym!("ns_mg_kr_row_bytes"),
            kr_pack: sym!("ns_mg_kr_pack"),
            kr_mmvq: sym!("ns_mg_kr_mmvq"),
            kr_mmvq_ref: opt!("ns_mg_kr_mmvq_ref"),
            mmvq_ref: opt!("ns_mg_mmvq_ref"),
            kr_f16: sym!("ns_mg_kr_f16"),
            attn_prompt_supported: sym!("ns_mg_attn_prompt_supported"),
            attn_prompt: sym!("ns_mg_attn_prompt"),
            attn_decode_supported: sym!("ns_mg_attn_decode_supported"),
            attn_block_scratch: sym!("ns_mg_attn_block_scratch"),
            attn_block: sym!("ns_mg_attn_block"),
            attn_decode_scratch: sym!("ns_mg_attn_decode_scratch"),
            attn_decode: sym!("ns_mg_attn_decode"),
            tq_row_bytes: sym!("ns_mg_tq_row_bytes"),
            tq_supported: sym!("ns_mg_tq_supported"),
            tq_store: sym!("ns_mg_tq_store"),
            tq_rotate: sym!("ns_mg_tq_rotate"),
            tq_attn_prompt: sym!("ns_mg_tq_attn_prompt"),
            tq_attn_decode: sym!("ns_mg_tq_attn_decode"),
            tree_rope: sym!("ns_mg_tree_rope"),
            attn_tree_scratch: sym!("ns_mg_attn_tree_scratch"),
            attn_tree: sym!("ns_mg_attn_tree"),
            tq_attn_tree: sym!("ns_mg_tq_attn_tree"),
            attn_tree_ref: opt!("ns_mg_attn_tree_ref"),
            tq_attn_tree_ref: opt!("ns_mg_tq_attn_tree_ref"),
            keep_path: sym!("ns_mg_keep_path"),
            top256: sym!("ns_mg_top256"),
            top16: opt!("ns_mg_top16_scratch").zip(opt!("ns_mg_top16")),
            qkv_rope: opt!("ns_mg_qkv_rope"),
            xq_s: opt!("ns_mg_xq_s"),
            post_rms_xq_r: opt!("ns_mg_post_rms_xq_r"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// The second silo: the products of Basalt's NVFP4 pack of this model (kernels/llm/museglimmernvfp4/silo/mgn.h,
/// dist/silo/libnextsycl-museglimmernvfp4.so; `pack.rs`)
pub const PACK_SILO: &str = "museglimmernvfp4";

/// The forms the products take activations in (mgn.h)
pub const TILES: c_int = 0;
pub const INT8: c_int = 1;
pub const HALF: c_int = 2;
/// the rows a few-row product takes (mgn.h's MGN_FEW)
pub const FEW: usize = 32;

pub struct PackFns {
    pub path: std::path::PathBuf,
    /// (rows, cols)
    pub supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub bytes: unsafe extern "C" fn(i64, i64) -> usize,
    /// (planes, their rows, cols, row map (device; nullable), rows, dst, dst's cols, the first of them)
    pub pack: unsafe extern "C" fn(G, P, i64, i64, *const i32, i64, M, i64, i64) -> c_int,
    /// (repacked, rows, cols, out)
    pub unpack_f32: unsafe extern "C" fn(G, P, i64, i64, *mut f32) -> c_int,
    pub decode_f32: unsafe extern "C" fn(G, P, i64, i64, *mut f32) -> c_int,
    pub f16: unsafe extern "C" fn(G, P, i64, i64, *mut u16) -> c_int,
    /// (form, cols, rows)
    pub x_bytes: unsafe extern "C" fn(c_int, i64, i64) -> usize,
    pub x_scales_at: unsafe extern "C" fn(i64, i64) -> usize,
    /// (form, a, a's row stride, b, b's row stride, op: 0 a, 1 a sigmoid(b), 2 silu(a) b, xa, cols, rows)
    pub x: unsafe extern "C" fn(G, c_int, *const f32, i64, *const f32, i64, c_int, M, i64, i64) -> c_int,
    /// (form, x, norm weight, eps, xa, rows, C)
    pub rms_x: unsafe extern "C" fn(G, c_int, *const f32, *const f32, f32, M, i64, i64) -> c_int,
    /// (form, out, post norm weight, its eps, x, next norm weight, its eps, xa, rows, C)
    pub post_rms_x: unsafe extern "C" fn(G, c_int, *const f32, *const f32, f32, *mut f32, *const f32, f32, M, i64, i64) -> c_int,
    /// (repacked, matrix scale, xa, y, cols, rows, activation rows, split)
    pub mv: unsafe extern "C" fn(G, P, f32, P, *mut f32, i64, i64, i64, c_int) -> c_int,
    /// (gate | up repacked, matrix scale, xa, the activation as tiles, cols, rows, activation rows, split)
    pub gu: unsafe extern "C" fn(G, P, f32, P, M, i64, i64, i64, c_int) -> c_int,
    /// (rows, cols)
    pub w8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub w8_scales_at: unsafe extern "C" fn(i64, i64) -> usize,
    /// (repacked, matrix scale, rows, cols, int8 form)
    pub w8: unsafe extern "C" fn(G, P, f32, i64, i64, M) -> c_int,
    /// (int8 form, xa, y, y's row stride, cols, rows, activation rows, act)
    pub gemm8: unsafe extern "C" fn(G, P, P, *mut f32, i64, i64, i64, i64, c_int) -> c_int,
    /// (T, Hq, Hkv, D)
    pub pattn_supported: unsafe extern "C" fn(i64, i64, i64, i64) -> c_int,
    /// (T, Hq, Hkv, p0, win): bytes
    pub pattn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    /// (q, kc, vc, key and value centroids (nullable: half caches), T, Hq, Hkv, cap, p0, win, out, scratch)
    #[allow(clippy::type_complexity)]
    pub pattn: unsafe extern "C" fn(G, *const f32, P, P, *const f32, *const f32, i64, i64, i64, i64, i64, i64, *mut f32, M) -> c_int,
}

/// The pack's silo (None: not built, or NS_SILO=0 - the plain path)
pub fn pack_silo() -> nextsycl_core::Result<Option<&'static PackFns>> {
    static S: OnceLock<std::result::Result<Option<PackFns>, String>> = OnceLock::new();
    S.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo(PACK_SILO).map_err(|e| e.0)? else { return Ok(None) };
        // (NS_SILO_NAME - a card's `silo:` - puts one library in every silo's place: another library is not this one)
        if lib.symbol("ns_mgn_mv").is_null() {
            return Ok(None);
        }
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in mgn.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(PackFns {
            path: lib.path.clone(),
            supported: sym!("ns_mgn_supported"),
            bytes: sym!("ns_mgn_bytes"),
            pack: sym!("ns_mgn_pack"),
            unpack_f32: sym!("ns_mgn_unpack_f32"),
            decode_f32: sym!("ns_mgn_decode_f32"),
            f16: sym!("ns_mgn_f16"),
            x_bytes: sym!("ns_mgn_x_bytes"),
            x_scales_at: sym!("ns_mgn_x_scales_at"),
            x: sym!("ns_mgn_x"),
            rms_x: sym!("ns_mgn_rms_x"),
            post_rms_x: sym!("ns_mgn_post_rms_x"),
            mv: sym!("ns_mgn_mv"),
            gu: sym!("ns_mgn_gu"),
            w8_bytes: sym!("ns_mgn_w8_bytes"),
            w8_scales_at: sym!("ns_mgn_w8_scales_at"),
            w8: sym!("ns_mgn_w8"),
            gemm8: sym!("ns_mgn_gemm8"),
            pattn_supported: sym!("ns_mgn_pattn_supported"),
            pattn_scratch: sym!("ns_mgn_pattn_scratch"),
            pattn: sym!("ns_mgn_pattn"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
