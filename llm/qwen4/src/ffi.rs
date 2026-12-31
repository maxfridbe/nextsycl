//! The kernels this engine runs, bound by name from the language kind's kernel library: its own
//! (`kernels/llm/qwen4/q4.h`), the generic ones of the glm5next engine's (`kernels/llm/glm5next/glm.h`: the dequantization,
//! the GEMMs, the DeltaNet convolution, L2 norm and scan, the top-k) and the qwen35 engine's (`kernels/llm/qwen35/q35.h`: the
//! rotary + norm, the cache store, the gate, DeltaNet's gates and head expansion), the decode products of
//! `kernels/llm/common/mmvq.cpp`.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

pub type Gpu = *mut c_void;

/// The silo's ops (kernels/llm/qwen4/silo/q4s.h), each behind its `_supported` check; None without the silo (NS_SILO=0)
pub struct SiloFns {
    pub sattn_split_supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub sattn_split_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> usize,
    #[allow(clippy::type_complexity)]
    pub sattn_split: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *mut f32, *mut c_void, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub sattn_tiered: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub experts_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub experts: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *const i32, *const c_void, i64, i64, *mut f32, i64, i64, i64) -> c_int,
    /// the prompt pass's grouped experts on XMX (pmoe.cpp; None in a silo without them)
    pub pmoe: Option<PMoe>,
    /// a few-row pass's experts over their union (moe.cpp: the table, then ns_q4s_experts(_pair) over it)
    #[allow(clippy::type_complexity)]
    pub union: Option<(
        unsafe extern "C" fn(Gpu, *const i32, i64, *mut i32) -> c_int,
        unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, i64, *const i32, *const c_void, i64, i64, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    )>,
    /// a wide verify pass's products (fuse.cpp, moe.cpp; None in a silo without them)
    pub wide: Option<Wide>,
    /// the position-free decode kernels (gdec.cpp, attn.cpp; a decode pass as a graph)
    pub gdec: Option<GDec>,
    /// the router, a sub-group a row (gdec.cpp; ns_q4_route's numbers)
    pub route: Option<unsafe extern "C" fn(Gpu, *const f32, *mut i32, *mut f32, i64, i64, i64) -> c_int>,
    /// the MTP block's input rows (gdec.cpp)
    pub cat_streams: Option<unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int>,
    /// the drafter's greedy token on the card (gdec.cpp): the first index of a row's largest value
    pub argmax: Option<unsafe extern "C" fn(Gpu, *const f32, i64, *mut i32) -> c_int>,
    /// the prompt pass's QSA attention on XMX a block of 4 rows over their pools' union (xattn.cpp; sattn_tiered's arguments)
    #[allow(clippy::type_complexity)]
    pub xattn_rb: Option<unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int>,
    /// a prompt pass's host-tier cells staged in VRAM, and the row-blocked attention reading them there (stage.cpp, xattn.cpp;
    /// NS_Q4_KV_STAGE_MIB)
    pub kv_stage: Option<KvStage>,
    /// a few-row pass's VRAM cache of a layer's picked host pools (dcache.cpp, attn.cpp; NS_Q4_KV_DCACHE)
    pub dcache: Option<DCache>,
    /// the indexer's scores of a decode / verify pass (idx.cpp; ns_q4_idx_score's numbers; the position by value or on the card)
    #[allow(clippy::type_complexity)]
    pub idx_dec: Option<unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, *const i64, i64, i64, f32) -> c_int>,
    /// the same scores, a work-item several pools (idx.cpp ns_q4s_idx_score_dec2: the last argument the pools an item, 0 by
    /// the rows; bit for bit)
    #[allow(clippy::type_complexity)]
    pub idx_dec2: Option<unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, *const i64, i64, i64, f32, i64) -> c_int>,
    /// the same, the keys staged in local memory in whole lines (ns_q4s_idx_score_dec3)
    #[allow(clippy::type_complexity)]
    pub idx_dec3: Option<unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, *const i64, i64, i64, f32, i64) -> c_int>,
    /// dec3 with the query values in registers (ns_q4s_idx_score_dec4)
    #[allow(clippy::type_complexity)]
    pub idx_dec4: Option<unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, *const i64, i64, i64, f32, i64) -> c_int>,
    /// the indexer's top-k (idx.cpp; ns_topk's arguments and selection)
    pub topk: Option<unsafe extern "C" fn(Gpu, *const f32, *mut i32, i64, i64, i64, i64) -> c_int>,
    /// the top-k of a few rows over many work-groups (idx.cpp ns_q4s_topk_dec: its scratch bytes, the kernel; the same selection)
    #[allow(clippy::type_complexity)]
    pub topk_dec: Option<(unsafe extern "C" fn(i64, i64, i64) -> usize, unsafe extern "C" fn(Gpu, *const f32, *mut i32, i64, i64, i64, i64, *mut c_void, i64) -> c_int)>,
    /// the fused decode kernels (fuse.cpp; None in a silo without them)
    pub fuse: Option<Fuse>,
    /// the DFlash2 block drafter's kernels (dflash.cpp; None in a silo without them)
    pub dflash: Option<DFlash>,
    /// the prompt pass's indexer scores, blocked (idx.cpp; ns_q4_idx_score's arguments and numbers): supported (heads, dim), the call
    #[allow(clippy::type_complexity)]
    pub idx_score: Option<(unsafe extern "C" fn(i64, i64) -> c_int, unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, i64, i64, f32) -> c_int)>,
    /// the blocked scores with the query values in registers (idx.cpp ns_q4s_idx_score_tiled2; the same arguments and scores)
    #[allow(clippy::type_complexity)]
    pub idx_score2: Option<unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, i64, i64, f32) -> c_int>,
    /// the prompt pass's QSA attention on XMX (xattn.cpp): supported, the call (sattn_tiered's arguments)
    #[allow(clippy::type_complexity)]
    pub xattn: Option<(
        unsafe extern "C" fn(i64, i64, i64) -> c_int,
        unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    )>,
}

/// The silo's staging of a prompt pass's host-tier cells (q4s.h: ns_q4s_kv_stage, ns_q4s_sattn_xmx_rb_staged)
#[allow(clippy::type_complexity)]
pub struct KvStage {
    pub stage: unsafe extern "C" fn(Gpu, *const i32, i64, i64, i64, i64, *const c_void, *const c_void, i64, i64, i64, *mut i32, i64, *mut i32, *mut i32, *mut c_void, *mut c_void, i64, i64) -> c_int,
    pub attn: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *mut f32, *const i32, *const c_void, *const c_void, i64) -> c_int,
}

/// The silo's VRAM cache of picked host pools for few-row passes (q4s.h: ns_q4s_dc_prepare, ns_q4s_dc_copy, ns_q4s_sattn_split_dc)
#[allow(clippy::type_complexity)]
pub struct DCache {
    pub prepare: unsafe extern "C" fn(Gpu, *const i32, i64, i64, i64, *const i64, i64, *mut i32, i64, *mut i32, *mut u32, *mut u32, i64, *mut i32, *mut i32) -> c_int,
    pub copy: unsafe extern "C" fn(Gpu, *const c_void, *const c_void, i64, i64, i64, *mut c_void, *mut c_void, i64, *const i32, *const u32, i64) -> c_int,
    pub attn: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, i64, *const i64, *mut f32, *mut c_void, i64, *const c_void, *const c_void, i64) -> c_int,
}

/// The silo's DFlash2 drafter kernels (q4s.h, dflash.cpp)
#[allow(clippy::type_complexity)]
pub struct DFlash {
    pub tap: unsafe extern "C" fn(Gpu, *const f32, i64, i64, i64, *mut f32, i64, i64) -> c_int,
    pub conv: unsafe extern "C" fn(Gpu, *const f32, *const f32, i64, *const f32, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    pub swiglu: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64) -> c_int,
    pub ring: unsafe extern "C" fn(Gpu, *const f32, *const f32, i64, i64, i64, *mut f32, *mut f32, i64) -> c_int,
    pub attn: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, i64, *const f32, *const f32, i64, i64, i64, i64, i64, c_int, *mut f32) -> c_int,
    pub topk: unsafe extern "C" fn(Gpu, *const f32, i64, i64, *mut c_void, *mut f32, *mut i32) -> c_int,
    pub select: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const i32, *const i32, *const c_void, *const c_void, i64, i32, *mut i32, *mut f32) -> c_int,
}

/// The silo's products for a wide verify pass (q4s.h): Q8_0 (ns_q4s_q80_multi) and Q6_K (ns_q4s_q6k_cols) products of up to
/// `cols` columns a launch, the routed experts over a table of up to 32 rows' distinct experts (entries of 16 slots) - each
/// column / slot the one-column kernel's bit for bit
#[allow(clippy::type_complexity)]
pub struct Wide {
    pub cols: usize,
    pub q6k_cols: unsafe extern "C" fn(Gpu, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub union_index: unsafe extern "C" fn(Gpu, *const i32, i64, *mut i32) -> c_int,
    pub union: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, i64, *const i32, *const c_void, i64, i64, *mut f32, *mut f32, i64, i64, i64) -> c_int,
}

/// The silo's fused decode kernels (q4s.h, fuse.cpp): the plain launches' numbers bit for bit
#[allow(clippy::type_complexity)]
pub struct Fuse {
    pub q80_multi: unsafe extern "C" fn(Gpu, c_int, *const *const c_void, *const *mut f32, *const i64, *const c_void, i64, i64) -> c_int,
    pub experts_pair: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, i64, *const i32, *const c_void, i64, i64, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    pub gate_mul_q: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64, *mut c_void, i64, i64, i64) -> c_int,
    pub ffn_tail: unsafe extern "C" fn(Gpu, *const f32, *const f32, i64, *const f32, *const f32, *mut f32, i64, i64) -> c_int,
    pub combine_norm: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, *const f32, *mut f32, *mut c_void, i64, i64, i64, f32) -> c_int,
    pub lo_q: unsafe extern "C" fn(Gpu, *const f32, i64, *mut f32, *mut f32, *mut c_void, i64, i64, i64) -> c_int,
    pub mix_q: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, *mut c_void, i64, i64, i64) -> c_int,
    pub swiglu_q: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *mut c_void, i64) -> c_int,
    pub gdn_out_q: unsafe extern "C" fn(Gpu, *const f32, *const f32, i64, *const f32, *mut f32, *mut c_void, i64, i64, i64, f32) -> c_int,
    pub gdn_prep: unsafe extern "C" fn(Gpu, *const f32, i64, *mut f32, *mut f32, *mut f32, i64, i64, i64, i64, f32) -> c_int,
}

/// The silo's decode kernels that read the first position from device memory (q4s.h, gdec.cpp)
#[allow(clippy::type_complexity)]
pub struct GDec {
    pub kv_store_pos: unsafe extern "C" fn(Gpu, *const f32, i64, *const f32, i64, i64, i64, i64, *const i64, *mut c_void, *mut c_void, i64, *mut c_void, *mut c_void, i64) -> c_int,
    pub idx_pool_pos: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut c_void, i64, *const i64, i64, f32, i64, f32) -> c_int,
    pub idx_ring_pos: unsafe extern "C" fn(Gpu, *const f32, *mut f32, i64, *const i64, i64) -> c_int,
    pub idx_score_pos: unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, *const i64, i64, i64, f32) -> c_int,
    pub sattn_split_pos: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, i64, *const c_void, *const c_void, i64, *const i32, i64, i64, i64, i64, i64, *const i64, *mut f32, *mut c_void, i64) -> c_int,
}

/// The silo's grouped prompt experts (q4s.h, pmoe.cpp)
pub struct PMoe {
    pub tile_rows: unsafe extern "C" fn() -> c_int,
    pub supported: unsafe extern "C" fn(c_int, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub gemm: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *const i32, i64, *const c_void, i64, i64, *mut f32, *const i32) -> c_int,
    pub gather_f16: unsafe extern "C" fn(Gpu, *const f32, *const i32, i64, i64, i64, *mut c_void) -> c_int,
}

pub struct Api {
    // glm.h
    pub dequant: unsafe extern "C" fn(Gpu, c_int, *const c_void, usize, *mut f32) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut u16) -> c_int,
    pub gemm: unsafe extern "C" fn(Gpu, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(Gpu, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub to_f16: unsafe extern "C" fn(Gpu, *const f32, *mut u16, i64) -> c_int,
    pub gather: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    pub scatter_add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const i32, *const f32, i64, i64) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub conv_silu: unsafe extern "C" fn(Gpu, *const f32, *mut f32, *const f32, *mut f32, i64, i64, c_int, *mut f32) -> c_int,
    pub l2_norm: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, f32) -> c_int,
    pub kda_scan: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64, *mut f32) -> c_int,
    pub topk: unsafe extern "C" fn(Gpu, *const f32, *mut i32, i64, i64, i64, i64) -> c_int,
    // q35.h
    pub qk_norm_rope: unsafe extern "C" fn(Gpu, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, i64, f32, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(Gpu, *const f32, i64, *const f32, i64, i64, i64, i64, i64, i64, *mut c_void, *mut c_void) -> c_int,
    pub gate_mul: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64, i64, i64, i64) -> c_int,
    pub gdn_gates: unsafe extern "C" fn(Gpu, *const f32, *mut f32, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub expand: unsafe extern "C" fn(Gpu, *const f32, i64, *mut f32, i64, i64, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub qk_norm_rope_pos: unsafe extern "C" fn(Gpu, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, i64, f32, *const i32, i64, i64, i64) -> c_int,
    // the vision tower's (q35.h, glm.h): the layer norm, bias + activation, 2D rotary, head gather; the batched products, the softmax
    pub vit_ln: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub vit_bias_act: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64, i64, c_int) -> c_int,
    pub vit_rope: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    pub vit_heads: unsafe extern "C" fn(Gpu, *const f32, i64, i64, i64, *mut f32) -> c_int,
    #[allow(clippy::type_complexity)]
    pub gemm_batch: unsafe extern "C" fn(Gpu, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    pub gemm_batch_nn: unsafe extern "C" fn(Gpu, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub softmax_rows: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, f32) -> c_int,
    pub graph_begin: unsafe extern "C" fn(Gpu, *mut *mut c_void) -> c_int,
    pub graph_end: unsafe extern "C" fn(Gpu, *mut c_void) -> c_int,
    pub graph_launch: unsafe extern "C" fn(Gpu, *mut c_void) -> c_int,
    pub graph_free: unsafe extern "C" fn(*mut c_void),
    // q4.h
    pub hc_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub hc_lo: unsafe extern "C" fn(Gpu, *const f32, i64, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    pub hc_mix: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub hc_combine: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64, i64) -> c_int,
    pub bcast: unsafe extern "C" fn(Gpu, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub gdn_out: unsafe extern "C" fn(Gpu, *const f32, *const f32, i64, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub route: unsafe extern "C" fn(Gpu, *const f32, *mut i32, *mut f32, i64, i64, i64) -> c_int,
    pub swiglu: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64) -> c_int,
    pub moe_combine: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64, i64) -> c_int,
    pub dot_rows: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64) -> c_int,
    pub shared_add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64) -> c_int,
    pub add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64) -> c_int,
    pub round: unsafe extern "C" fn(Gpu, *const f32, *mut f32, i64, c_int) -> c_int,
    pub ple_gate: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub ple_gated: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub ple_conv: unsafe extern "C" fn(Gpu, *const f32, *mut f32, *mut f32, *const f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub ple_add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64) -> c_int,
    pub idx_pool: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut c_void, i64, i64, i64, f32, i64, f32) -> c_int,
    #[allow(clippy::type_complexity)]
    pub idx_pool_rows: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut c_void, i64, i64, i64, f32, i64, f32, *const i32, i64, i64, i64) -> c_int,
    pub idx_ring: unsafe extern "C" fn(Gpu, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub idx_score: unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, i64, i64, f32) -> c_int,
    pub sattn: unsafe extern "C" fn(Gpu, *const f32, i64, *const c_void, *const c_void, *const i32, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    /// a Basalt pack's stored values expanded, its scales applied (the plain path, engine/pack.rs)
    pub pack_expand: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut c_void, c_int) -> c_int,
    pub scale_rows: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, *const f32, c_int) -> c_int,
    pub silo: Option<SiloFns>,
}

/// A matrix of a pack's product (q4n.h's ns_q4n_seg)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Seg {
    pub w: *const c_void,
    pub s: *const f32,
    pub y: *mut f32,
    pub ys: i64,
    pub form: c_int,
    pub rows: c_int,
    pub post: c_int,
    pub pad: c_int,
}

/// The products of a Basalt NVFP4 pack (kernels/llm/qwen4nvfp4/silo/q4n.h)
#[allow(clippy::type_complexity)]
pub struct PackFns {
    pub supported: unsafe extern "C" fn(c_int, i64, i64) -> c_int,
    pub packed_bytes: unsafe extern "C" fn(c_int, i64, i64) -> usize,
    pub pack: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, i64, *mut c_void, i64, i64) -> c_int,
    pub unpack_f32: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *mut f32) -> c_int,
    pub decode_f32: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *mut f32) -> c_int,
    pub mv: unsafe extern "C" fn(Gpu, c_int, *const Seg, *const f32, i64, *const c_void, i64, i64) -> c_int,
    pub hc_upmix: unsafe extern "C" fn(Gpu, *const c_void, *const f32, *const f32, *const c_void, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub experts_index: unsafe extern "C" fn(Gpu, *const i32, i64, *mut i32) -> c_int,
    pub experts_gu: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *const f32, *const i32, *const i32, *const f32, i64, *mut c_void, i64, i64, i64) -> c_int,
    pub experts_down: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *const f32, *const i32, *const i32, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub rowtiles: unsafe extern "C" fn(Gpu, *const f32, i64, *const i32, i64, i64, *mut c_void) -> c_int,
    pub gemm: unsafe extern "C" fn(Gpu, c_int, *const Seg, *const c_void, i64, i64) -> c_int,
    pub rowtiles_i8: unsafe extern "C" fn(Gpu, *const f32, i64, i64, i64, *mut c_void, *mut f32) -> c_int,
    pub gemm_i8: unsafe extern "C" fn(Gpu, c_int, *const Seg, *const c_void, *const f32, i64, i64) -> c_int,
    pub phc_norm: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, *const f32, *mut c_void, i64, i64, i64, f32) -> c_int,
    pub phc_mix: unsafe extern "C" fn(Gpu, *const Seg, *const Seg, *const Seg, *const c_void, *mut c_void, *mut f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub tile_rows: unsafe extern "C" fn() -> c_int,
    pub pexperts_gu: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *const f32, *const i32, i64, *const c_void, *mut c_void, i64, i64) -> c_int,
    pub pexperts_down: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, i64, *const f32, *const i32, i64, *const c_void, *const i32, *mut c_void, i64, i64) -> c_int,
    pub pcombine: unsafe extern "C" fn(Gpu, *const c_void, *const f32, *mut f32, i64, i64, i64) -> c_int,
}

/// The pack's silo, opened on the first ask (None: no such library, NS_SILO=0, or an older one without a symbol)
pub fn pack_silo() -> Option<&'static PackFns> {
    static P: OnceLock<Option<PackFns>> = OnceLock::new();
    P.get_or_init(|| {
        let s = nextsycl_core::silo(crate::PACK_SILO).ok().flatten()?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = s.symbol($name);
                if p.is_null() {
                    return None;
                }
                // SAFETY: the symbol is declared in q4n.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Some(PackFns {
            supported: sym!("ns_q4n_supported"),
            packed_bytes: sym!("ns_q4n_packed_bytes"),
            pack: sym!("ns_q4n_pack"),
            unpack_f32: sym!("ns_q4n_unpack_f32"),
            decode_f32: sym!("ns_q4n_decode_f32"),
            mv: sym!("ns_q4n_mv"),
            hc_upmix: sym!("ns_q4n_hc_upmix"),
            experts_index: sym!("ns_q4n_experts_index"),
            experts_gu: sym!("ns_q4n_experts_gu"),
            experts_down: sym!("ns_q4n_experts_down"),
            rowtiles: sym!("ns_q4n_rowtiles"),
            gemm: sym!("ns_q4n_gemm"),
            rowtiles_i8: sym!("ns_q4n_rowtiles_i8"),
            gemm_i8: sym!("ns_q4n_gemm_i8"),
            phc_norm: sym!("ns_q4n_phc_norm"),
            phc_mix: sym!("ns_q4n_phc_mix"),
            tile_rows: sym!("ns_q4n_tile_rows"),
            pexperts_gu: sym!("ns_q4n_pexperts_gu"),
            pexperts_down: sym!("ns_q4n_pexperts_down"),
            pcombine: sym!("ns_q4n_pcombine"),
        })
    })
    .as_ref()
}

/// The table, bound once (an error when the library lacks a symbol: an older build)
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
                // SAFETY: the symbol is declared in glm.h / q35.h / q4.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            dequant: sym!("ns_dequant"),
            dequant_f16: sym!("ns_dequant_f16"),
            gemm: sym!("ns_gemm"),
            gemm_f16: sym!("ns_gemm_f16"),
            to_f16: sym!("ns_to_f16"),
            gather: sym!("ns_gather"),
            scatter_add: sym!("ns_scatter_add"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            conv_silu: sym!("ns_conv_silu"),
            l2_norm: sym!("ns_l2_norm"),
            kda_scan: sym!("ns_kda_scan"),
            topk: sym!("ns_topk"),
            qk_norm_rope: sym!("ns_q35_qk_norm_rope"),
            kv_store: sym!("ns_q35_kv_store"),
            gate_mul: sym!("ns_q35_gate_mul"),
            gdn_gates: sym!("ns_q35_gdn_gates"),
            expand: sym!("ns_q35_expand"),
            qk_norm_rope_pos: sym!("ns_q35_qk_norm_rope_pos"),
            vit_ln: sym!("ns_q35_vit_ln"),
            vit_bias_act: sym!("ns_q35_vit_bias_act"),
            vit_rope: sym!("ns_q35_vit_rope"),
            vit_heads: sym!("ns_q35_vit_heads"),
            gemm_batch: sym!("ns_gemm_batch"),
            gemm_batch_nn: sym!("ns_gemm_batch_nn"),
            softmax_rows: sym!("ns_q35_softmax_rows"),
            graph_begin: sym!("ns_q35_graph_begin"),
            graph_end: sym!("ns_q35_graph_end"),
            graph_launch: sym!("ns_q35_graph_launch"),
            graph_free: sym!("ns_q35_graph_free"),
            hc_norm: sym!("ns_q4_hc_norm"),
            hc_lo: sym!("ns_q4_hc_lo"),
            hc_mix: sym!("ns_q4_hc_mix"),
            hc_combine: sym!("ns_q4_hc_combine"),
            bcast: sym!("ns_q4_bcast"),
            gdn_out: sym!("ns_q4_gdn_out"),
            route: sym!("ns_q4_route"),
            swiglu: sym!("ns_q4_swiglu"),
            moe_combine: sym!("ns_q4_moe_combine"),
            dot_rows: sym!("ns_q4_dot_rows"),
            shared_add: sym!("ns_q4_shared_add"),
            add: sym!("ns_q4_add"),
            round: sym!("ns_q4_round"),
            ple_gate: sym!("ns_q4_ple_gate"),
            ple_gated: sym!("ns_q4_ple_gated"),
            ple_conv: sym!("ns_q4_ple_conv"),
            ple_add: sym!("ns_q4_ple_add"),
            idx_pool: sym!("ns_q4_idx_pool"),
            idx_pool_rows: sym!("ns_q4_idx_pool_rows"),
            idx_ring: sym!("ns_q4_idx_ring"),
            idx_score: sym!("ns_q4_idx_score"),
            sattn: sym!("ns_q4_sattn"),
            pack_expand: sym!("ns_q4_pack_expand"),
            scale_rows: sym!("ns_q4_scale_rows"),
            silo: nextsycl_core::silo(crate::SILO).ok().flatten().and_then(|s| {
                let (a, b, c) = (s.symbol("ns_q4s_sattn_split_supported"), s.symbol("ns_q4s_sattn_split_scratch"), s.symbol("ns_q4s_sattn_split"));
                let (d, f, t) = (s.symbol("ns_q4s_experts_supported"), s.symbol("ns_q4s_experts"), s.symbol("ns_q4s_sattn_tiered"));
                // SAFETY: the symbols are declared in q4s.h with SiloFns's signatures.
                #[allow(clippy::missing_transmute_annotations)]
                [a, b, c, d, f, t].iter().all(|p| !p.is_null()).then(|| unsafe {
                    SiloFns {
                        sattn_split_supported: std::mem::transmute::<*mut c_void, _>(a),
                        sattn_split_scratch: std::mem::transmute::<*mut c_void, _>(b),
                        sattn_split: std::mem::transmute::<*mut c_void, _>(c),
                        sattn_tiered: std::mem::transmute::<*mut c_void, _>(t),
                        experts_supported: std::mem::transmute::<*mut c_void, _>(d),
                        experts: std::mem::transmute::<*mut c_void, _>(f),
                        xattn: {
                            let (a, b) = (s.symbol("ns_q4s_sattn_xmx_supported"), s.symbol("ns_q4s_sattn_xmx"));
                            (!a.is_null() && !b.is_null()).then(|| (std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b)))
                        },
                        xattn_rb: {
                            let p = s.symbol("ns_q4s_sattn_xmx_rb");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        kv_stage: {
                            let (a, b) = (s.symbol("ns_q4s_kv_stage"), s.symbol("ns_q4s_sattn_xmx_rb_staged"));
                            (!a.is_null() && !b.is_null()).then(|| KvStage { stage: std::mem::transmute::<*mut c_void, _>(a), attn: std::mem::transmute::<*mut c_void, _>(b) })
                        },
                        dcache: {
                            let (a, b, c) = (s.symbol("ns_q4s_dc_prepare"), s.symbol("ns_q4s_dc_copy"), s.symbol("ns_q4s_sattn_split_dc"));
                            (!a.is_null() && !b.is_null() && !c.is_null()).then(|| DCache {
                                prepare: std::mem::transmute::<*mut c_void, _>(a),
                                copy: std::mem::transmute::<*mut c_void, _>(b),
                                attn: std::mem::transmute::<*mut c_void, _>(c),
                            })
                        },
                        idx_dec: {
                            let p = s.symbol("ns_q4s_idx_score_dec");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        idx_dec2: {
                            let p = s.symbol("ns_q4s_idx_score_dec2");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        idx_dec3: {
                            let p = s.symbol("ns_q4s_idx_score_dec3");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        idx_dec4: {
                            let p = s.symbol("ns_q4s_idx_score_dec4");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        topk: {
                            let p = s.symbol("ns_q4s_topk");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        topk_dec: {
                            let (a, b) = (s.symbol("ns_q4s_topk_dec_scratch"), s.symbol("ns_q4s_topk_dec"));
                            (!a.is_null() && !b.is_null()).then(|| (std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b)))
                        },
                        fuse: {
                            let p = [
                                s.symbol("ns_q4s_q80_multi"),
                                s.symbol("ns_q4s_combine_norm"),
                                s.symbol("ns_q4s_lo_q"),
                                s.symbol("ns_q4s_mix_q"),
                                s.symbol("ns_q4s_swiglu_q"),
                                s.symbol("ns_q4s_gdn_out_q"),
                                s.symbol("ns_q4s_gdn_prep"),
                                s.symbol("ns_q4s_ffn_tail"),
                                s.symbol("ns_q4s_experts_pair"),
                                s.symbol("ns_q4s_gate_mul_q"),
                            ];
                            p.iter().all(|x| !x.is_null()).then(|| Fuse {
                                q80_multi: std::mem::transmute::<*mut c_void, _>(p[0]),
                                combine_norm: std::mem::transmute::<*mut c_void, _>(p[1]),
                                lo_q: std::mem::transmute::<*mut c_void, _>(p[2]),
                                mix_q: std::mem::transmute::<*mut c_void, _>(p[3]),
                                swiglu_q: std::mem::transmute::<*mut c_void, _>(p[4]),
                                gdn_out_q: std::mem::transmute::<*mut c_void, _>(p[5]),
                                gdn_prep: std::mem::transmute::<*mut c_void, _>(p[6]),
                                ffn_tail: std::mem::transmute::<*mut c_void, _>(p[7]),
                                experts_pair: std::mem::transmute::<*mut c_void, _>(p[8]),
                                gate_mul_q: std::mem::transmute::<*mut c_void, _>(p[9]),
                            })
                        },
                        dflash: {
                            let p = [
                                s.symbol("ns_q4s_df_tap"),
                                s.symbol("ns_q4s_df_conv"),
                                s.symbol("ns_q4s_df_swiglu"),
                                s.symbol("ns_q4s_df_ring"),
                                s.symbol("ns_q4s_df_attn"),
                                s.symbol("ns_q4s_df_topk"),
                                s.symbol("ns_q4s_df_select"),
                            ];
                            p.iter().all(|x| !x.is_null()).then(|| DFlash {
                                tap: std::mem::transmute::<*mut c_void, _>(p[0]),
                                conv: std::mem::transmute::<*mut c_void, _>(p[1]),
                                swiglu: std::mem::transmute::<*mut c_void, _>(p[2]),
                                ring: std::mem::transmute::<*mut c_void, _>(p[3]),
                                attn: std::mem::transmute::<*mut c_void, _>(p[4]),
                                topk: std::mem::transmute::<*mut c_void, _>(p[5]),
                                select: std::mem::transmute::<*mut c_void, _>(p[6]),
                            })
                        },
                        idx_score: {
                            let (a, b) = (s.symbol("ns_q4s_idx_score_tiled_supported"), s.symbol("ns_q4s_idx_score_tiled"));
                            (!a.is_null() && !b.is_null()).then(|| (std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b)))
                        },
                        idx_score2: {
                            let p = s.symbol("ns_q4s_idx_score_tiled2");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        route: {
                            let p = s.symbol("ns_q4s_route");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        cat_streams: {
                            let p = s.symbol("ns_q4s_cat_streams");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        union: {
                            let (a, b) = (s.symbol("ns_q4s_experts_union_index"), s.symbol("ns_q4s_experts_union"));
                            (!a.is_null() && !b.is_null()).then(|| (std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b)))
                        },
                        argmax: {
                            let p = s.symbol("ns_q4s_argmax");
                            (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
                        },
                        wide: {
                            let p = [s.symbol("ns_q4s_wide_cols"), s.symbol("ns_q4s_q6k_cols"), s.symbol("ns_q4s_experts_union_index_w"), s.symbol("ns_q4s_experts_union_w")];
                            p.iter().all(|x| !x.is_null()).then(|| {
                                let cols: unsafe extern "C" fn() -> c_int = std::mem::transmute::<*mut c_void, _>(p[0]);
                                Wide {
                                    cols: cols().max(1) as usize,
                                    q6k_cols: std::mem::transmute::<*mut c_void, _>(p[1]),
                                    union_index: std::mem::transmute::<*mut c_void, _>(p[2]),
                                    union: std::mem::transmute::<*mut c_void, _>(p[3]),
                                }
                            })
                        },
                        gdec: {
                            let p = [s.symbol("ns_q4s_kv_store_pos"), s.symbol("ns_q4s_idx_pool_pos"), s.symbol("ns_q4s_idx_ring_pos"), s.symbol("ns_q4s_idx_score_pos"), s.symbol("ns_q4s_sattn_split_pos")];
                            p.iter().all(|x| !x.is_null()).then(|| GDec {
                                kv_store_pos: std::mem::transmute::<*mut c_void, _>(p[0]),
                                idx_pool_pos: std::mem::transmute::<*mut c_void, _>(p[1]),
                                idx_ring_pos: std::mem::transmute::<*mut c_void, _>(p[2]),
                                idx_score_pos: std::mem::transmute::<*mut c_void, _>(p[3]),
                                sattn_split_pos: std::mem::transmute::<*mut c_void, _>(p[4]),
                            })
                        },
                        pmoe: {
                            let p = [s.symbol("ns_q4s_moe_tile_rows"), s.symbol("ns_q4s_moe_gemm_supported"), s.symbol("ns_q4s_moe_gemm"), s.symbol("ns_q4s_gather_f16")];
                            p.iter().all(|x| !x.is_null()).then(|| PMoe {
                                tile_rows: std::mem::transmute::<*mut c_void, _>(p[0]),
                                supported: std::mem::transmute::<*mut c_void, _>(p[1]),
                                gemm: std::mem::transmute::<*mut c_void, _>(p[2]),
                                gather_f16: std::mem::transmute::<*mut c_void, _>(p[3]),
                            })
                        },
                    }
                })
            }),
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
