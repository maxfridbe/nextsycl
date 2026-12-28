//! Validate the interactive path before any kernel runs. The tracker and text detector
//! share this checkpoint but have no role in an independent point prompt.
use super::*;

pub(super) fn validate_file(w: &Pth) -> Result<()> {
    let check = |key: &str, shape: &[usize]| -> Result<()> {
        let t = w.need(key).map_err(err)?;
        if t.dtype != PtType::F32 || t.shape != shape {
            return Err(Error(format!(
                "{key}: expected FP32 {shape:?}, got {:?} {:?}",
                t.dtype, t.shape
            )));
        }
        Ok(())
    };
    let pair = |p: &str, shape: &[usize]| {
        check(&format!("{p}.weight"), shape)?;
        let bias = if shape.ends_with(&[2, 2]) {
            shape[1]
        } else {
            shape[0]
        };
        check(&format!("{p}.bias"), &[bias])
    };
    let trunk = format!("{V}.trunk");
    check(&format!("{trunk}.pos_embed"), &[1, 577, 1024])?;
    check(
        &format!("{trunk}.patch_embed.proj.weight"),
        &[1024, 3, 14, 14],
    )?;
    pair(&format!("{trunk}.ln_pre"), &[1024])?;
    for i in 0..32 {
        let l = format!("{trunk}.blocks.{i}");
        for j in 1..=2 {
            pair(&format!("{l}.norm{j}"), &[1024])?;
        }
        pair(&format!("{l}.attn.qkv"), &[3072, 1024])?;
        pair(&format!("{l}.attn.proj"), &[1024, 1024])?;
        pair(&format!("{l}.mlp.fc1"), &[4736, 1024])?;
        pair(&format!("{l}.mlp.fc2"), &[1024, 4736])?;
    }
    let neck = format!("{V}.interactive_convs");
    pair(&format!("{neck}.0.dconv_2x2_0"), &[1024, 512, 2, 2])?;
    pair(&format!("{neck}.0.dconv_2x2_1"), &[512, 256, 2, 2])?;
    pair(&format!("{neck}.1.dconv_2x2"), &[1024, 512, 2, 2])?;
    for i in 0..3 {
        pair(&format!("{neck}.{i}.conv_1x1"), &[256, 256 << i, 1, 1])?;
        pair(&format!("{neck}.{i}.conv_3x3"), &[256, 256, 3, 3])?;
    }
    check("tracker.model.interactivity_no_mem_embed", &[1, 1, 256])?;
    check(
        &format!("{P}.pe_layer.positional_encoding_gaussian_matrix"),
        &[2, 128],
    )?;
    for k in [
        "point_embeddings.0",
        "point_embeddings.1",
        "no_mask_embed",
        "not_a_point_embed",
    ] {
        check(&format!("{P}.{k}.weight"), &[1, 256])?;
    }
    for k in ["obj_score_token", "iou_token"] {
        check(&format!("{D}.{k}.weight"), &[1, 256])?;
    }
    check(&format!("{D}.mask_tokens.weight"), &[4, 256])?;
    let attention = |p: &str, c: usize| {
        for a in ["q", "k", "v"] {
            pair(&format!("{p}.{a}_proj"), &[c, 256])?;
        }
        pair(&format!("{p}.out_proj"), &[256, c])
    };
    let tr = format!("{D}.transformer");
    for i in 0..2 {
        let l = format!("{tr}.layers.{i}");
        for j in 1..=4 {
            pair(&format!("{l}.norm{j}"), &[256])?;
        }
        attention(&format!("{l}.self_attn"), 256)?;
        attention(&format!("{l}.cross_attn_token_to_image"), 128)?;
        attention(&format!("{l}.cross_attn_image_to_token"), 128)?;
        pair(&format!("{l}.mlp.lin1"), &[2048, 256])?;
        pair(&format!("{l}.mlp.lin2"), &[256, 2048])?;
        pair(&format!("{D}.conv_s{i}"), &[32 << i, 256, 1, 1])?;
    }
    attention(&format!("{tr}.final_attn_token_to_image"), 128)?;
    pair(&format!("{tr}.norm_final_attn"), &[256])?;
    pair(&format!("{D}.output_upscaling.0"), &[256, 64, 2, 2])?;
    pair(&format!("{D}.output_upscaling.1"), &[64])?;
    pair(&format!("{D}.output_upscaling.3"), &[64, 32, 2, 2])?;
    let head = |p: &str, n: usize| {
        for i in 0..3 {
            pair(
                &format!("{D}.{p}.layers.{i}"),
                &[if i == 2 { n } else { 256 }, 256],
            )?;
        }
        Ok(())
    };
    for i in 0..4 {
        head(&format!("output_hypernetworks_mlps.{i}"), 32)?;
    }
    head("iou_prediction_head", 4)?;
    head("pred_obj_score_head", 1)
}
