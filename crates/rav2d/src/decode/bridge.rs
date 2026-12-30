//! AV2 v1.0.0 §§5.18.2, 5.18.4.2, 5.20.5.2, 7.23. A bridge has
//! its own inter coding state and inherits the source's order hint.

use std::sync::Arc;

use super::{ScaledDst, inter_mc_plane_scaled, reconstruct_and_store};
use crate::{
    FrameHeader, Picture, PixelLayout, Rav2dError,
    headers::{
        FhQuant, FilterMode, FrameType, ObuType, PRIMARY_REF_NONE, REFS_PER_FRAME, SequenceHeader,
    },
    internal::{DecoderContext, FrameContext},
    pixel::{BitDepth, BitDepth8, BitDepth16},
    tables::DEFAULT_WM_PARAMS,
};

pub(crate) fn reconstruct(
    ctx: &mut DecoderContext,
    source: u8,
    producer: &Arc<FrameHeader>,
    (width, height): (u32, u32),
    refresh: u16,
    (tlayer_id, mlayer_id, xlayer_id): (u8, u8, u8),
    first_in_tu: bool,
) -> Result<Arc<Picture>, Rav2dError> {
    let seq = ctx.hls.seq_hdr.as_ref().ok_or(Rav2dError::InvalidData)?;
    let source_slot = ctx
        .refs
        .get(usize::from(source))
        .ok_or(Rav2dError::InvalidParam)?;
    let hdr = header(
        seq,
        source,
        producer,
        source_slot.restricted,
        (width, height),
        refresh,
        (tlayer_id, mlayer_id, xlayer_id),
    )?;
    ctx.entry
        .check(&hdr, first_in_tu || ctx.first_in_tu, u16::MAX)?;
    let slot = &source_slot.p;
    let pic = slot.pic.as_ref().ok_or(Rav2dError::InvalidData)?;
    if slot
        .frame_hdr
        .as_ref()
        .is_none_or(|h| !Arc::ptr_eq(h, producer))
        || pic
            .frame_hdr
            .as_ref()
            .is_none_or(|h| !Arc::ptr_eq(h, producer))
        || pic.seq_hdr.as_deref() != Some(seq.as_ref())
        || (producer.width, producer.height) != (pic.p.w, pic.p.h)
        || ctx
            .open_key
            .is_some_and(|window| window.survivors(&ctx.refs) & (1 << source) == 0)
    {
        return Err(Rav2dError::InvalidData);
    }
    if ctx.frame_size_limit != 0
        && u64::from(width) * u64::from(height) > u64::from(ctx.frame_size_limit)
    {
        return Err(Rav2dError::FrameTooLarge);
    }

    let mut layers = ctx.hls.coded_layers;
    layers.observe(tlayer_id, mlayer_id)?;
    layers.activate(seq, false)?;
    let picture = reconstruct_and_store(
        ctx,
        1,
        None,
        None,
        Arc::new(hdr),
        first_in_tu || ctx.first_in_tu,
    )?;
    if first_in_tu {
        ctx.hls.fgm.begin_unit();
    }
    ctx.hls
        .fgm
        .commit(Some(ObuType::Bridge), ctx.strict_std_compliance);
    ctx.hls.coded_layers = layers;
    Ok(picture)
}

// Both submission paths create exactly the same prediction and refresh state.
pub(crate) fn header(
    seq: &SequenceHeader,
    source: u8,
    producer: &FrameHeader,
    restricted: bool,
    (width, height): (u32, u32),
    refresh: u16,
    (tlayer_id, mlayer_id, xlayer_id): (u8, u8, u8),
) -> Result<FrameHeader, Rav2dError> {
    let valid = |size: u32, reference: i32| {
        reference > 0 && (reference as u32).div_ceil(2) <= size && size <= reference as u32
    };
    if source >= seq.ref_frames
        || refresh == 0
        || (u32::from(refresh) >> seq.ref_frames) != 0
        || tlayer_id > seq.max_tlayer_id
        || mlayer_id > seq.max_mlayer_id
        || i32::from(xlayer_id) >= crate::obu::GLOBAL_XLAYER_ID
        || seq.hbd > 1
        || !valid(width, producer.width)
        || !valid(height, producer.height)
    {
        return Err(Rav2dError::InvalidParam);
    }
    if producer.refresh_frame_flags & (1 << source) == 0
        || producer.invalidated_alias(usize::from(source))
    {
        return Err(Rav2dError::InvalidData);
    }

    // Bridge implies PRIMARY_REF_NONE even for an inter source. Initial CDFs
    // use the source's base quantizer. Filters, segmentation and grain reset.
    let mut hdr = FrameHeader {
        obu_type: Some(ObuType::Bridge),
        frame_type: FrameType::Inter,
        frame_offset: producer.frame_offset,
        // §5.18.2. A switch restricts the slot after its original header
        // was committed. The bridge inherits both order variables separately.
        display_order_hint: if restricted {
            crate::env::RESTRICTED_OH
        } else {
            producer.display_order_hint
        },
        restricted_references: u8::from(restricted),
        xlayer_id,
        tlayer_id,
        mlayer_id,
        ltr_id: -1,
        width: width as i32,
        height: height as i32,
        frame_size_override: 1,
        sb128: seq.sb128,
        n_ref_frames: 1,
        refidx: [source as i8; REFS_PER_FRAME],
        refresh_frame_flags: refresh,
        primary_ref_frame: PRIMARY_REF_NONE,
        secondary_ref_frame: PRIMARY_REF_NONE,
        disable_cdf_update: 1,
        no_cross_frame_context: 1,
        subpel_filter_mode: FilterMode::Sharp8Tap,
        quant: FhQuant {
            yac: producer.quant.yac,
            uac_delta: producer.quant.uac_delta,
            vac_delta: producer.quant.vac_delta,
            ..Default::default()
        },
        ..Default::default()
    };
    if !seq.allows_reference(&hdr, producer) {
        return Err(Rav2dError::InvalidParam);
    }
    hdr.gmv.m.fill(DEFAULT_WM_PARAMS);
    Ok(hdr)
}

pub(super) fn predict(fc: &mut FrameContext) -> Result<(), ()> {
    match fc.cur_pic.p.bpc {
        8 => predict_planes(fc, BitDepth8),
        10 => predict_planes(fc, BitDepth16::new(10)),
        _ => Err(()),
    }
}

// §§5.20.3.2, 9.2. Inactive blocks stop after the implied boundary
// partition and the single-allowed-partition case. Coordinates are in MI.
fn blocks(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    bounds: (i32, i32),
    layout: PixelLayout,
    leaf: &mut impl FnMut(i32, i32, i32, i32),
) {
    let (cols, rows) = bounds;
    if x >= cols || y >= rows {
        return;
    }
    let has_cols = x + w / 2 < cols;
    let has_rows = y + h / 2 < rows;
    if !has_cols || !has_rows {
        let horizontal = if w == h {
            !has_rows
        } else {
            h > w && (!has_rows || h >= 32 || (w >= 4 && x + w / 4 >= cols))
        };
        let vertical = if w == h {
            has_rows && super::square_allows_vertical_partition(layout, w)
        } else {
            w > h && (!has_cols || w >= 32 || (h >= 4 && y + h / 4 >= rows))
        };
        if horizontal || vertical {
            let dw = if vertical { w / 2 } else { w };
            let dh = if horizontal { h / 2 } else { h };
            blocks(x, y, dw, dh, bounds, layout, leaf);
            blocks(x + w - dw, y + h - dh, dw, dh, bounds, layout, leaf);
            return;
        }
    }
    leaf(x, y, w, h);
}

fn predict_planes<BD: BitDepth>(fc: &mut FrameContext, bd: BD) -> Result<(), ()> {
    let src = fc.refp[0].pic.as_deref().ok_or(())?;
    let dst = &mut fc.cur_pic;
    let mut svc = fc.svc[0];
    // An unscaled zero vector is exactly the integer phase of the same
    // filter. This also copies the reconstructed samples outside the crop.
    for axis in &mut svc {
        if axis.scale == 0 {
            axis.scale = 1 << 14;
            axis.step = 1 << 10;
        }
    }
    let sb = fc.sb_step;
    let bounds = (fc.bw, fc.bh);
    let mut scratch = vec![BD::Pixel::default(); (sb * sb * 16) as usize];
    let planes = if dst.p.layout == PixelLayout::I400 {
        1
    } else {
        3
    };
    for pl in 0..planes {
        let x_mul = if pl == 0 { 4 } else { 4 >> fc.ss_hor };
        let y_mul = if pl == 0 { 4 } else { 4 >> fc.ss_ver };
        let stride = dst.stride_px(pl);
        if dst.plane_stride_bytes(pl) <= 0
            || src.plane_stride_bytes(pl) <= 0
            || stride < (fc.bw * x_mul) as usize
        {
            return Err(());
        }
        let ptr = dst.plane_ptr(pl).ok_or(())?;
        // SAFETY: as in decode_frame, the decoder allocator pads through
        // the last 8x8 region. The newly allocated plane is exclusively
        // owned by fc.cur_pic and BD matches its sample width.
        let samples = unsafe {
            std::slice::from_raw_parts_mut(
                ptr.as_ptr().cast::<BD::Pixel>(),
                stride * (fc.bh * y_mul) as usize,
            )
        };
        for y in (0..fc.bh).step_by(sb as usize) {
            for x in (0..fc.bw).step_by(sb as usize) {
                blocks(x, y, sb, sb, bounds, dst.p.layout, &mut |bx, by, bw, bh| {
                    let pitch = (bw * x_mul) as usize;
                    inter_mc_plane_scaled(
                        bd,
                        ScaledDst::Put(&mut scratch, pitch),
                        src,
                        pl,
                        bx,
                        by,
                        [bx, by],
                        bw,
                        bh,
                        0,
                        0,
                        FilterMode::Sharp8Tap as u8,
                        fc.ss_hor,
                        fc.ss_ver,
                        svc,
                    );
                    let count = (bw.min(fc.bw - bx) * x_mul) as usize;
                    for row in 0..(bh.min(fc.bh - by) * y_mul) as usize {
                        let offset = ((by * y_mul) as usize + row) * stride + (bx * x_mul) as usize;
                        samples[offset..offset + count]
                            .copy_from_slice(&scratch[row * pitch..row * pitch + count]);
                    }
                });
            }
        }
    }
    Ok(())
}
