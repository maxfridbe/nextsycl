//! The silo's kernels (kernels/audio/ming3/silo/mgs.h, dist/silo/libnextsycl-ming3.so), when it is there: a frame's kernels
//! fused, the decode step and the sampler recorded as command graphs. Without the file (or with NS_SILO=0) the engine runs
//! on the shared kernels a launch each.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, i64, *const f32, *mut f32, i64, c_int, *const f32, f32) -> c_int,
    pub xsupported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub xgemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, *const f32, i64, *const f32, *mut f32, i64, c_int, *const f32, f32, *mut c_void) -> c_int,
    pub quant8: unsafe extern "C" fn(G, P, i64, i64, *mut c_void, *mut f32) -> c_int,
    pub gemm_f32: unsafe extern "C" fn(G, *const f32, i64, i64, P, i64, *mut f32, c_int) -> c_int,
    pub rms: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, f32, *mut f32) -> c_int,
    pub rope_store: unsafe extern "C" fn(G, *const f32, *const i32, i64, i64, *const f32, *mut f32, *mut f32, *mut f32, i64) -> c_int,
    pub attn1: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, *const i32, *mut f32) -> c_int,
    pub dit_attn: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    pub flow_in: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, *const f32, P, *const f32, *mut f32) -> c_int,
    pub flow_out: unsafe extern "C" fn(G, *const f32, *const f32, f32, P, *const f32, *const f32, *mut f32, f32, f32) -> c_int,
    pub agg_in: unsafe extern "C" fn(G, *const f32, *const f32, P, *const f32, *mut f32) -> c_int,
    pub finish: unsafe extern "C" fn(G, *const f32, *mut f32, *mut f32) -> c_int,
    pub graph_begin: unsafe extern "C" fn(G, *mut *mut c_void) -> c_int,
    pub graph_end: unsafe extern "C" fn(G, *mut c_void, *mut *mut c_void) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub graph_free: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// gemv flags (mgs.h)
pub const ACC: i32 = 1;
pub const NORM: i32 = 2;
pub const SWIGLU: i32 = 4;
pub const GELU: i32 = 8;

/// The silo (None: no silo, or NS_SILO=0)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    static SILO: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    SILO.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo("ming3").map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in mgs.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            supported: sym!("ns_mgs_supported"),
            gemv: sym!("ns_mgs_gemv"),
            xsupported: sym!("ns_mgs_xsupported"),
            xgemv: sym!("ns_mgs_xgemv"),
            quant8: sym!("ns_mgs_quant8"),
            gemm_f32: sym!("ns_mgs_gemm_f32"),
            rms: sym!("ns_mgs_rms"),
            rope_store: sym!("ns_mgs_rope_store"),
            attn1: sym!("ns_mgs_attn1"),
            dit_attn: sym!("ns_mgs_dit_attn"),
            flow_in: sym!("ns_mgs_flow_in"),
            flow_out: sym!("ns_mgs_flow_out"),
            agg_in: sym!("ns_mgs_agg_in"),
            finish: sym!("ns_mgs_finish"),
            graph_begin: sym!("ns_mgs_graph_begin"),
            graph_end: sym!("ns_mgs_graph_end"),
            graph_launch: sym!("ns_mgs_graph_launch"),
            graph_free: sym!("ns_mgs_graph_free"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
