//! AV2 v1.0.0 §§7.21.4–7.21.6 and 7.23. Pending pictures live only in
//! reference slots. Showing one consumes the pending output of all its
//! aliases, without dropping any of the references used for prediction.

use std::sync::Arc;

use crate::{
    headers::{FrameHeader, ObuType},
    internal::DecoderContext,
    picture::Picture,
};

use super::clone_picture_mt;

// Lexicographic order implements output_ordering without multiplying
// a 29-bit display hint by up to eight in a signed integer.
type Position = (i32, u8);

fn pending(c: &DecoderContext, index: usize) -> Option<Position> {
    let slot = &c.refs[index];
    let hdr = slot.p.frame_hdr.as_ref()?;
    (slot.p.showable
        && hdr.show_implicit != 0
        && !slot.restricted
        && !hdr.invalidated_alias(index)
        && slot.p.pic.as_ref()?.has_data())
    .then_some((hdr.display_order_hint, hdr.mlayer_id))
}

fn mark_shown(c: &mut DecoderContext, source: &Arc<Picture>) {
    for slot in &mut c.refs {
        if slot.p.pic.as_ref().is_some_and(|p| Arc::ptr_eq(p, source)) {
            slot.p.showable = false;
        }
    }
}

fn emit(c: &mut DecoderContext, index: usize) {
    let pic = c.refs[index].p.pic.clone().expect("eligible picture");
    mark_shown(c, &pic);
    c.frame_out
        .push_back(clone_picture_mt(&pic, c.n_tc, c.allocator.clone()));
}

fn release_while(c: &mut DecoderContext, due: impl Fn(Position) -> bool) {
    while let Some((_, index)) = (0..c.refs.len())
        .filter_map(|i| Some((pending(c, i)?, i)))
        .filter(|&(pos, _)| due(pos))
        .min()
    {
        emit(c, index);
    }
}

fn successive(c: &mut DecoderContext, (mut hint, mut layer): Position) {
    let max_m = c
        .hls
        .seq_hdr
        .as_ref()
        .expect("active sequence")
        .max_mlayer_id;
    loop {
        if layer == max_m {
            hint += 1;
            layer = 0;
        } else {
            layer += 1;
        }
        let Some(i) = (0..c.refs.len()).find(|&i| pending(c, i) == Some((hint, layer))) else {
            break;
        };
        emit(c, i);
    }
}

pub(super) fn before_refresh(c: &mut DecoderContext, index: usize) {
    if !c.output_invisible_frames
        && let Some(target) = pending(c, index)
    {
        release_while(c, |p| p <= target);
        successive(c, target);
    }
}

/// Apply temporal-unit and switch boundaries to the old slot contents
/// only after successful reconstruction. A failed frame cannot release them.
pub(super) fn begin(c: &mut DecoderContext, hdr: &FrameHeader, first: bool) {
    if c.entry.completes_imports(hdr) {
        // An imported OLK supplied pixels and never opened a leading
        // interval. Only the actual access point may open one.
        c.open_key = None;
    }
    c.entry.commit(hdr, first);
    c.first_in_tu = false;
    let leading = hdr.obu_type.is_some_and(ObuType::leading);
    let closed = hdr.obu_type == Some(ObuType::ClosedLoopKf);
    let open = hdr.obu_type == Some(ObuType::OpenLoopKf);
    let keep = if first && closed {
        flush(c);
        c.open_key = None;
        0
    } else if first
        && !leading
        && let Some(window) = c.open_key.take()
    {
        if !c.output_invisible_frames {
            release_while(c, |(hint, _)| hint < window.limit);
        }
        window.survivors(&c.refs)
    } else {
        u16::MAX
    };
    if keep != u16::MAX {
        for (i, slot) in c.refs.iter_mut().enumerate() {
            if keep & (1 << i) == 0 && slot.p.frame_hdr.is_some() {
                *slot = Default::default();
            }
        }
    }
    if open {
        let window = c.open_key.get_or_insert_default();
        window.long_term_ids |= hdr.long_term_ids;
        window.limit = hdr.display_order_hint;
        window.refreshed |= hdr.refresh_frame_flags;
    } else if !first
        && !leading
        && let Some(window) = &mut c.open_key
    {
        // §7.3.9.1: the RAS can import a CLK supplied before a hidden
        // OLK in this TU. Preserve that slot at the next TU boundary.
        if hdr.obu_type == Some(ObuType::Ras) {
            window.long_term_ids |= hdr.long_term_ids;
        }
        window.refreshed |= hdr.refresh_frame_flags;
        if hdr.show_immediate != 0 || hdr.show_implicit != 0 || hdr.show_existing_frame != 0 {
            window.limit = hdr.display_order_hint;
        }
    }
    if c.output_invisible_frames {
        return;
    }
    if hdr.restricted_prediction_switch {
        for i in 0..c.refs.len() {
            if c.refs[i].p.frame_hdr.as_ref().is_some_and(|source| {
                c.hls
                    .seq_hdr
                    .as_ref()
                    .expect("active sequence")
                    .affected_by_switch(source.mlayer_id, hdr.mlayer_id)
            }) {
                before_refresh(c, i);
            }
        }
    }
}

pub(super) fn immediate(c: &mut DecoderContext, pic: Picture, hdr: &FrameHeader) {
    if c.output_invisible_frames {
        c.frame_out.push_back(pic);
        return;
    }
    let position = (hdr.display_order_hint, hdr.mlayer_id);
    release_while(c, |p| p < position);
    c.frame_out.push_back(pic);
    successive(c, position);
}

/// A redisplay uses a fresh display copy with the SEF's own grain. It
/// never overwrites prediction slots, even when showing a key frame.
pub(crate) fn redisplay(
    c: &mut DecoderContext,
    source: Arc<Picture>,
    hdr: &FrameHeader,
    grain: Option<crate::headers::FilmGrainData>,
) {
    begin(c, hdr, c.first_in_tu);
    if hdr.derive_sef_order_hint {
        mark_shown(c, &source);
    }
    let mut copy = clone_picture_mt(&source, c.n_tc, c.allocator.clone());
    let out = Arc::make_mut(copy.frame_hdr.as_mut().expect("stored picture header"));
    out.film_grain = hdr.film_grain;
    out.display_order_hint = hdr.display_order_hint;
    out.frame_offset = hdr.frame_offset;
    out.mlayer_id = hdr.mlayer_id;
    out.tlayer_id = hdr.tlayer_id;
    out.show_existing_frame = 1;
    out.derive_sef_order_hint = hdr.derive_sef_order_hint;
    out.existing_frame_idx = hdr.existing_frame_idx;
    out.obu_type = hdr.obu_type;
    out.refresh_frame_flags = 0;
    copy.fgm = grain;
    immediate(c, copy, hdr);
}

/// Coded-order callers have already received every reconstruction.
pub(crate) fn flush(c: &mut DecoderContext) {
    if !c.output_invisible_frames {
        release_while(c, |_| true);
    }
}
