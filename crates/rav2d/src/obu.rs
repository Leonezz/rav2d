use std::sync::Arc;

use crate::env::get_poc_diff;
use crate::error::Rav2dError;
use crate::getbits::GetBits;
use crate::headers::*;
use crate::internal::{DecoderContext, Entry, Headers, RefState, TileGroup};
use crate::intops::{iclip, imax, imin, ulog2};
use crate::warpmv::resolve_divisor_32;

type Result<T> = std::result::Result<T, Rav2dError>;

/// Resolve a reference-bank slot by index, rejecting out-of-range indices.
///
/// `hdr.refidx` holds physical indices, not long-term IDs. Unused
/// prediction positions may carry a negative sentinel.
#[inline]
fn ref_slot(refs: &[RefState; crate::headers::NUM_REF_FRAMES], idx: i32) -> Result<&RefState> {
    usize::try_from(idx)
        .ok()
        .and_then(|i| refs.get(i))
        .ok_or(Rav2dError::InvalidData)
}

static LAYOUTS: [PixelLayout; 4] = [
    PixelLayout::I420,
    PixelLayout::I400,
    PixelLayout::I444,
    PixelLayout::I422,
];

fn check_trailing_bits(gb: &mut GetBits, strict: bool) -> Result<()> {
    let trailing_one = gb.get_bit();

    if gb.has_error() {
        return Err(Rav2dError::InvalidData);
    }

    if !strict {
        return Ok(());
    }

    if trailing_one == 0 {
        return Err(Rav2dError::InvalidData);
    }

    Ok(())
}

#[inline]
fn tile_log2(sz: i32, tgt: i32) -> i32 {
    let mut k = 0;
    while (sz << k) < tgt {
        k += 1;
    }
    k
}

fn parse_seg_info(seg: &mut SegmentationDataSet, gb: &mut GetBits, n_seg: usize) {
    let mut m: u16 = 1;
    for n in 0..n_seg {
        if gb.get_bit() != 0 {
            seg.delta_q_mask |= m;
            seg.delta_q[n] = gb.get_sbits(10).clamp(-351, 351) as i16;
        }
        seg.skip_mask |= m * gb.get_bit() as u16;
        seg.globalmv_mask |= m * gb.get_bit() as u16;
        m <<= 1;
    }
}

/// §§5.18.7.3–5. Complete sequence superblocks determine each base
/// width. The final partial superblock can constitute a tile on its own
/// when the base width is zero. Store starts in frame superblocks.
fn uniform_axis(starts: &mut [u16], log2: u8, pixels: i32, sb128: u8, seq_sb128: u8) -> (u8, u8) {
    let seq_sb = 64 << seq_sb128;
    let total = (pixels + seq_sb - 1) / seq_sb;
    let full = (pixels + 7) / seq_sb;
    let count = total.min(1 << log2);
    let base = full >> log2;
    let extra = if base == 0 {
        total
    } else {
        full - (base << log2)
    };
    let scale = seq_sb128 - sb128;
    for i in 0..count {
        starts[i as usize] = ((i * base + i.min(extra)) << scale) as u16;
    }
    starts[count as usize] = ((pixels + (64 << sb128) - 1) >> (6 + sb128)) as u16;
    (count as u8, tile_log2(1, count) as u8)
}

fn parse_tile_info(
    thdr: &mut TileInfo,
    gb: &mut GetBits,
    sb128: u8,
    seq_sb128: u8,
    w: i32,
    h: i32,
    level: u8,
    tier: u8,
) {
    thdr.uniform = gb.get_bit() != 0;

    let sbsz_log2 = 6 + sb128 as i32;
    let sbsz_min1 = (64 << sb128) - 1;
    let sbw = (w + sbsz_min1) >> sbsz_log2;
    let sbh = (h + sbsz_min1) >> sbsz_log2;
    const LEVEL_MAX_PARAMETERS: u8 = 31;
    let (max_tile_width_sb, max_tile_area_sb) = if level == LEVEL_MAX_PARAMETERS {
        (sbw, sbw * sbh)
    } else {
        let w_adj = (level >= 18) as i32 + ((level >= 14 && tier != 0) as i32);
        let sz_adj = w_adj + (level >= 14) as i32;
        (
            4096 >> (sbsz_log2 - w_adj),
            (4096 * 2304) >> (2 * sbsz_log2 - sz_adj),
        )
    };
    thdr.min_log2_cols = tile_log2(max_tile_width_sb, sbw) as u8;
    thdr.max_log2_cols = tile_log2(1, imin(sbw, MAX_TILE_COLS as i32)) as u8;
    thdr.max_log2_rows = tile_log2(1, imin(sbh, MAX_TILE_ROWS as i32)) as u8;
    let min_log2_tiles = imax(
        tile_log2(max_tile_area_sb, sbw * sbh),
        thdr.min_log2_cols as i32,
    );

    if thdr.uniform {
        thdr.log2_cols = thdr.min_log2_cols;
        while thdr.log2_cols < thdr.max_log2_cols && gb.get_bit() != 0 {
            thdr.log2_cols += 1;
        }
        (thdr.cols, thdr.log2_cols) = uniform_axis(
            &mut thdr.col_start_sb[..],
            thdr.log2_cols,
            w,
            sb128,
            seq_sb128,
        );

        thdr.min_log2_rows = imax(min_log2_tiles - thdr.log2_cols as i32, 0) as u8;
        thdr.log2_rows = thdr.min_log2_rows;
        while thdr.log2_rows < thdr.max_log2_rows && gb.get_bit() != 0 {
            thdr.log2_rows += 1;
        }
        (thdr.rows, thdr.log2_rows) = uniform_axis(
            &mut thdr.row_start_sb[..],
            thdr.log2_rows,
            h,
            sb128,
            seq_sb128,
        );
    } else {
        let mut widest_tile = 0;
        thdr.cols = 0;
        let mut sbx = 0;
        // Bound the tile count to MAX_TILE_COLS (dav2d obu.c:141); without this a
        // malformed frame size lets the loop run past the col_start_sb array.
        while sbx < sbw && (thdr.cols as usize) < crate::headers::MAX_TILE_COLS {
            thdr.col_start_sb[thdr.cols as usize] = sbx as u16;
            let max_width = imin(sbw - sbx, max_tile_width_sb);
            let w_tile = if max_width > 1 {
                gb.get_uniform(max_width as u32) as i32 + 1
            } else {
                1
            };
            widest_tile = imax(widest_tile, w_tile);
            sbx += w_tile;
            thdr.cols += 1;
        }
        thdr.log2_cols = tile_log2(1, thdr.cols as i32) as u8;

        let max_tile_area_sb_here = if min_log2_tiles > 0 {
            (sbw * sbh) >> (min_log2_tiles + 1)
        } else {
            sbw * sbh
        };
        let max_tile_height_sb = imax(max_tile_area_sb_here / widest_tile, 1);

        thdr.rows = 0;
        let mut sby = 0;
        // Bound the tile count to MAX_TILE_ROWS (dav2d obu.c:153).
        while sby < sbh && (thdr.rows as usize) < crate::headers::MAX_TILE_ROWS {
            thdr.row_start_sb[thdr.rows as usize] = sby as u16;
            let max_height = imin(sbh - sby, max_tile_height_sb);
            let h_tile = if max_height > 1 {
                gb.get_uniform(max_height as u32) as i32 + 1
            } else {
                1
            };
            sby += h_tile;
            thdr.rows += 1;
        }
        thdr.log2_rows = tile_log2(1, thdr.rows as i32) as u8;
        thdr.col_start_sb[thdr.cols as usize] = sbw as u16;
        thdr.row_start_sb[thdr.rows as usize] = sbh as u16;
    }
}

/// Number of GDF units in the frame, as avm's `init_gdf` counts them: units
/// restart at each tile, so every tile row and column adds at least one.
fn gdf_unit_count(hdr: &FrameHeader) -> i32 {
    let t = &hdr.tiling.t;
    let unit = 64 * hdr.gdf.b64size as i32;
    let sb = 64 << hdr.sb128;
    let count = |starts: &[u16], n: usize, size: i32| {
        // avm measures in whole 4x4 units (mi_cols * MI_SIZE).
        let size = (size + 3) & !3;
        (0..n)
            .map(|i| {
                let a = imin(starts[i] as i32 * sb, size);
                let b = imin(starts[i + 1] as i32 * sb, size);
                if b > a { 1 + (b - a - 1) / unit } else { 0 }
            })
            .sum::<i32>()
    };
    count(&t.col_start_sb[..], t.cols as usize, hdr.width)
        * count(&t.row_start_sb[..], t.rows as usize, hdr.height)
}

/// OR of the inner tile start positions in superblocks; a set low bit means
/// some tile starts mid-way through a larger CCSO/GDF unit. avm tests the
/// parity of every tile size but the last (`col_start_sb[i + 1] -
/// col_start_sb[i]`), which is the parity of the starts 1..cols. dav2d ORs the
/// starts 0..cols-1 instead, skips the last inner start and so keeps 128px
/// units for two 64px-wide tiles.
fn tile_start_mask(hdr: &FrameHeader) -> u16 {
    let t = &hdr.tiling.t;
    let inner = |starts: &[u16], n: usize| starts[1.min(n)..n].iter().fold(0, |m, &s| m | s);
    inner(&t.col_start_sb[..], t.cols as usize) | inner(&t.row_start_sb[..], t.rows as usize)
}

// AV2 §6.17.7.8: only reuse of the block flags requires matching
// reconstructed MI dimensions and 256-sample CCSO units. Coefficients
// alone may be inherited across different picture sizes.
fn ccso_reference_valid(current: &FrameHeader, reference: &FrameHeader, plane: usize) -> bool {
    const UNIT_256: u8 = 4; // in 64-sample units
    let grid = |hdr: &FrameHeader| ((hdr.width + 7) >> 3, (hdr.height + 7) >> 3);
    reference.ccso.p[plane].enabled != 0
        && (current.ccso.p[plane].sb_reuse == 0
            || (grid(current) == grid(reference)
                && current.ccso.b64size == UNIT_256
                && reference.ccso.b64size == UNIT_256))
}

pub fn parse_tile_info_frmhdr(hdr: &mut FrameHeader, seqhdr: &SequenceHeader, gb: &mut GetBits) {
    hdr.sb128 = if hdr.is_inter_or_switch() {
        seqhdr.sb128
    } else {
        if seqhdr.sb128 != 0 { 1 } else { 0 }
    };

    let blocks = |pixels: i32, sb: u8| (pixels + (64 << sb) - 1) >> (6 + sb);
    let sbw = blocks(hdr.width, hdr.sb128);
    let sbh = blocks(hdr.height, hdr.sb128);
    let seq_tiles = &seqhdr.tiling.t;
    let eligible = |n: i32, log2: u8| {
        let count = 1 << log2;
        n > (count - 1) * ((n + count - 1) >> log2)
    };
    let allowed = if seq_tiles.uniform {
        eligible(sbw, seq_tiles.log2_cols) && eligible(sbh, seq_tiles.log2_rows)
    } else {
        blocks(seqhdr.max_width, seqhdr.sb128) == sbw
            && blocks(seqhdr.max_height, seqhdr.sb128) == sbh
    };
    let tiles = &mut hdr.tiling.t;
    if allowed
        && (seqhdr.tiling.present == AdaptiveBoolean::On
            || (seqhdr.tiling.present == AdaptiveBoolean::Adaptive && gb.get_bit() != 0))
    {
        // §5.18.7.4. Only explicit widths and heights can be copied.
        // Uniform boundaries are derived at the current frame size.
        tiles.clone_from(seq_tiles);
        if tiles.uniform {
            (tiles.cols, tiles.log2_cols) = uniform_axis(
                &mut tiles.col_start_sb[..],
                seq_tiles.log2_cols,
                hdr.width,
                hdr.sb128,
                seqhdr.sb128,
            );
            (tiles.rows, tiles.log2_rows) = uniform_axis(
                &mut tiles.row_start_sb[..],
                seq_tiles.log2_rows,
                hdr.height,
                hdr.sb128,
                seqhdr.sb128,
            );
        }
    } else {
        parse_tile_info(
            tiles,
            gb,
            hdr.sb128,
            seqhdr.sb128,
            hdr.width,
            hdr.height,
            seqhdr.level,
            seqhdr.tier,
        );
    }
}

pub fn parse_film_grain_data(gb: &mut GetBits, layout: PixelLayout) -> Result<FilmGrainData> {
    let mut fgd = FilmGrainData::default();

    let mut num_pl = 1;
    if layout != PixelLayout::I400 {
        fgd.chroma_scaling_from_luma = gb.get_bit() != 0;
        if !fgd.chroma_scaling_from_luma {
            num_pl = 3;
        }
    }

    for pl in 0..num_pl {
        fgd.num_points[pl] = gb.get_bits(4) as i32;
        if fgd.num_points[pl] > 14 {
            return Err(Rav2dError::InvalidData);
        }
        if fgd.num_points[pl] == 0 {
            continue;
        }
        let index_bits = 1 + gb.get_bits(3) as i32;
        let scaling_bits = 5 + gb.get_bits(2) as i32;
        let mut base = 0u32;
        for i in 0..fgd.num_points[pl] as usize {
            let delta = gb.get_bits(index_bits);
            base += delta;
            // §6.17.10.2: only the first point may have a zero increment.
            if base > 255 || (i != 0 && delta == 0) {
                return Err(Rav2dError::InvalidData);
            }
            fgd.points[pl][i][0] = base as u8;
            fgd.points[pl][i][1] = gb.get_bits(scaling_bits) as u8;
        }
    }

    if layout == PixelLayout::I420 && (fgd.num_points[1] != 0) != (fgd.num_points[2] != 0) {
        return Err(Rav2dError::InvalidData);
    }

    fgd.scaling_shift = gb.get_bits(2) as i32 + 8;
    fgd.ar_coeff_lag = gb.get_bits(2) as i32;
    let num_pos = 2 * fgd.ar_coeff_lag * (fgd.ar_coeff_lag + 1);
    for pl in 0..3 {
        if fgd.num_points[pl] == 0 && (pl == 0 || !fgd.chroma_scaling_from_luma) {
            continue;
        }
        let num_pl_pos = num_pos + (pl != 0 && fgd.num_points[0] != 0) as i32;
        let coef_bits = 5 + gb.get_bits(2) as i32;
        // The coefficients are coded unsigned over `coef_bits` bits and centred
        // on the middle of that range, not on 128 — which is only the same
        // thing when `coef_bits` happens to be 8 (dav2d obu.c, "filmgrain:
        // normalize ar coefficients correctly for nbits").
        let half = 1 << (coef_bits - 1);
        for i in 0..num_pl_pos as usize {
            fgd.ar_coeffs[pl][i] = (gb.get_bits(coef_bits) as i32 - half) as i8;
        }
    }
    fgd.ar_coeff_shift = gb.get_bits(2) as u64 + 6;
    fgd.grain_scale_shift = gb.get_bits(2) as i32;
    for pl in 0..2 {
        if fgd.num_points[1 + pl] == 0 {
            continue;
        }
        fgd.uv_mult[pl] = gb.get_bits(8) as i32 - 128;
        fgd.uv_luma_mult[pl] = gb.get_bits(8) as i32 - 128;
        fgd.uv_offset[pl] = gb.get_bits(9) as i32 - 256;
    }
    fgd.overlap_flag = gb.get_bit() != 0;
    fgd.clip_to_restricted_range = gb.get_bit() != 0;
    if fgd.clip_to_restricted_range {
        fgd.mc_identity = gb.get_bit() != 0;
    }
    fgd.block_size = gb.get_bit() as i32;

    Ok(fgd)
}

pub fn rescale_matrix(dm: &mut [i32; 6], sm: &[i32; 6], in_dist: i32, out_dist: i32) {
    let mut shift = 0i32;
    let mut inv = resolve_divisor_32(in_dist.unsigned_abs(), &mut shift);
    if inv >= 512 {
        inv >>= 1;
        shift -= 1;
    }
    if in_dist < 0 {
        inv = -inv;
    }
    let rnd = (1 << shift) >> 1;
    for n in 0..2 {
        let r = iclip(sm[n], -0x400000, 0x400000) * inv;
        let t = ((r + rnd - (r < 0) as i32) >> shift) * out_dist;
        let d = (t + 0x1000 - (t < 0) as i32) & !0x1fff;
        dm[n] = iclip(d, -0x7ffe000, 0x7ffe000);
    }
    for n in 2..6 {
        let b = 0x10000 * (((n as u32).wrapping_sub(3)) > 1) as i32;
        let r = (sm[n] - b) * inv;
        let t = ((r + rnd - (r < 0) as i32) >> shift) * out_dist;
        let d = (t + 32 - (t < 0) as i32) & !63;
        dm[n] = b + iclip(d, -0x7fc0, 0x7fc0);
    }
}

/// §5.4.1. The coded rows run from layer 1 through the maximum ID.
/// Reading the diagonal first puts the base layer in the least significant bit.
fn dependency_rows(gb: &mut GetBits, rows: &mut [u8], max: u8, present: bool) {
    rows[0] = 1;
    for i in 1..=max {
        rows[usize::from(i)] = if present {
            gb.get_bits(i32::from(i) + 1) as u8
        } else {
            ((2u16 << i) - 1) as u8
        };
    }
}

fn parse_layer_dependencies(hdr: &mut SequenceHeader, gb: &mut GetBits) {
    let m = hdr.max_mlayer_id;
    let t = hdr.max_tlayer_id;
    hdr.mlayer_dependency_present = m > 0 && gb.get_bit() != 0;
    dependency_rows(
        gb,
        &mut hdr.mlayer_dependencies,
        m,
        hdr.mlayer_dependency_present,
    );
    hdr.tlayer_dependency_present = t > 0 && gb.get_bit() != 0;
    hdr.multi_tlayer_dependency_map_present =
        hdr.tlayer_dependency_present && m > 0 && gb.get_bit() != 0;
    for layer in 0..=usize::from(m) {
        if layer == 0 || hdr.multi_tlayer_dependency_map_present {
            dependency_rows(
                gb,
                &mut hdr.tlayer_dependencies[layer],
                t,
                hdr.tlayer_dependency_present,
            );
        } else {
            hdr.tlayer_dependencies[layer] = hdr.tlayer_dependencies[0];
        }
    }
}

pub fn parse_seq_hdr(gb: &mut GetBits, strict: bool) -> Result<SequenceHeader> {
    let mut hdr = SequenceHeader::default();

    hdr.id = gb.get_vlc() as u8;
    // Every 5-bit value is a profile to avm (`MAX_PROFILES` is 32): 0-2
    // are 4:2:0, 3 is 4:2:2 and 4 is 4:4:4. dav2d stopped at 2, which
    // rejected every 4:2:2 and 4:4:4 stream at the sequence header.
    hdr.profile = gb.get_bits(5) as u8;
    hdr.reduced_still_picture_header = gb.get_bit() != 0;
    hdr.level = gb.get_bits(5) as u8;
    if hdr.level >= 4 && !hdr.reduced_still_picture_header {
        hdr.tier = gb.get_bit() as u8;
    }

    let layout_idx = gb.get_vlc();
    if layout_idx > 3 {
        return Err(Rav2dError::InvalidData);
    }
    hdr.layout = LAYOUTS[layout_idx as usize];
    match hdr.layout {
        PixelLayout::I420 | PixelLayout::I400 => {
            hdr.ss_hor = 1;
            hdr.ss_ver = 1;
        }
        PixelLayout::I422 => {
            hdr.ss_hor = 1;
            hdr.ss_ver = 0;
        }
        _ => {}
    }

    hdr.hbd = gb.get_vlc() as u8;
    if hdr.hbd > 2 {
        return Err(Rav2dError::InvalidData);
    }
    if hdr.hbd < 2 {
        hdr.hbd ^= 1;
    }

    if hdr.reduced_still_picture_header {
        hdr.still_picture = true;
        hdr.monotonic = true;
    } else {
        hdr.lcr_id = gb.get_bits(3) as u8;
        hdr.still_picture = gb.get_bit() != 0;
        hdr.max_tlayer_id = gb.get_bits(2) as u8;
        hdr.max_mlayer_id = gb.get_bits(3) as u8;
        if hdr.max_mlayer_id != 0 {
            let n = hdr.max_mlayer_id.ilog2() + 1;
            hdr.seq_max_mlayer_cnt_minus_1 = gb.get_bits(n as i32) as u8;
            // Annex A limits the number of active layers, not their IDs.
            let max_count = match hdr.profile {
                0 => 1,
                1 | 3 | 4 => 2,
                2 => 3,
                _ => 8,
            };
            if hdr.seq_max_mlayer_cnt_minus_1 > hdr.max_mlayer_id
                || hdr.seq_max_mlayer_cnt_minus_1 >= max_count
            {
                return Err(Rav2dError::InvalidData);
            }
        }
        hdr.monotonic = gb.get_bit() != 0;
    }

    hdr.width_n_bits = gb.get_bits(4) as u8 + 1;
    hdr.height_n_bits = gb.get_bits(4) as u8 + 1;
    hdr.max_width = gb.get_bits(hdr.width_n_bits as i32) as i32 + 1;
    hdr.max_height = gb.get_bits(hdr.height_n_bits as i32) as i32 + 1;

    hdr.crop.enabled = gb.get_bit() != 0;
    if hdr.crop.enabled {
        hdr.crop.left = gb.get_vlc();
        hdr.crop.right = gb.get_vlc();
        hdr.crop.top = gb.get_vlc();
        hdr.crop.bottom = gb.get_vlc();
    }

    if !hdr.reduced_still_picture_header {
        if gb.get_bit() != 0 {
            // max_display_model_info_present
            let _max_initial_display_delay = gb.get_bits(4);
        }
        let decoder_model_info_present = gb.get_bit() != 0;
        if decoder_model_info_present {
            let _num_units = gb.get_bits(32);
            let _max_dec_buf = gb.get_vlc();
            let _max_enc_buf = gb.get_vlc();
        }
    }

    parse_layer_dependencies(&mut hdr, gb);

    hdr.sb128 = if gb.get_bit() != 0 {
        2
    } else {
        gb.get_bit() as u8
    };

    if hdr.layout != PixelLayout::I400 {
        hdr.sdp = gb.get_bit() != 0;
        if hdr.sdp && !hdr.reduced_still_picture_header {
            hdr.ext_sdp = gb.get_bit() != 0;
        }
    }
    hdr.ext_partitions = gb.get_bit() != 0;
    if hdr.ext_partitions {
        hdr.uneven_4way_partitions = gb.get_bit() != 0;
    }
    hdr.max_pb_aspect_ratio_log2 = if gb.get_bit() != 0 {
        1 + gb.get_bit() as u8
    } else {
        3
    };

    hdr.segmentation.ext = gb.get_bit() != 0;
    hdr.segmentation.info_present = gb.get_bit() != 0;
    if hdr.segmentation.info_present {
        hdr.segmentation.adaptive = gb.get_bit() != 0;
        let count = hdr.segmentation.max_segments();
        parse_seg_info(&mut hdr.segmentation.d, gb, count);
    }

    hdr.intra_dip = gb.get_bit() != 0;
    hdr.intra_edge_filter = gb.get_bit() != 0;
    hdr.mrls = gb.get_bit() != 0;
    hdr.cfl = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.cfl_ds_filter_index = gb.get_bits(2) as u8;
    }
    hdr.mhccp = gb.get_bit() != 0;
    hdr.ibp = gb.get_bit() != 0;

    if hdr.reduced_still_picture_header {
        hdr.motion_modes = 1;
    } else {
        hdr.motion_modes = 1; // MM_TRANSLATION = bit 0
        for shift in [1, 2, 3, 4] {
            hdr.motion_modes |= (gb.get_bit() as u8) << shift;
        }
        if hdr.motion_modes & !1 != 0 {
            hdr.frame_motion_modes_present = gb.get_bit() != 0;
        }
        if hdr.motion_modes & (1 << 3) != 0 {
            // MM_WARP_DELTA
            hdr.six_param_warp_delta = gb.get_bit() != 0;
        }
        hdr.masked_compound = gb.get_bit() != 0;
        hdr.ref_frame_mvs = gb.get_bit() != 0;
        if hdr.ref_frame_mvs {
            hdr.reduced_ref_frame_mvs_mode = gb.get_bit() as u8;
        }
        hdr.order_hint_n_bits = gb.get_bits(4) as u8 + 1;
    }

    hdr.refmv_bank = gb.get_bit() != 0;
    // dav2d obu.c:413: `drl_reorder = get_bit() ? 0 : 2 - get_bit()`.
    // 0 = off, 2 = always (threshold 2), 1 = constraint (threshold 4).
    hdr.drl_reorder = if gb.get_bit() != 0 {
        0
    } else {
        2 - gb.get_bit() as u8
    };

    if hdr.reduced_still_picture_header {
        hdr.ref_frames = 2;
        hdr.def_max_drl_bits = 1;
    } else {
        hdr.explicit_ref_frame_map = gb.get_bit() != 0;
        hdr.ref_frames = if gb.get_bit() != 0 {
            gb.get_bits(4) as u8 + 1
        } else {
            8
        };
        // The reference-frame bank has NUM_REF_FRAMES (16) slots; reference
        // indices are later validated only against `ref_frames`, so a larger
        // value would let a malformed stream index `refs` out of bounds. The
        // 4-bit field cannot exceed 16; the check keeps the bound explicit.
        if hdr.ref_frames as usize > crate::headers::NUM_REF_FRAMES {
            return Err(Rav2dError::InvalidData);
        }
        hdr.ref_frames_log2 = if hdr.ref_frames <= 2 {
            hdr.ref_frames - 1
        } else {
            1 + ulog2(hdr.ref_frames as u32 - 1) as u8
        };
        hdr.number_of_bits_for_lt_frame_id = gb.get_bits(3) as u8;
        hdr.def_max_drl_bits = gb.get_uniform(5) as u8 + 1;
        hdr.allow_frame_max_drl_bits = gb.get_bit() != 0;
    }
    hdr.def_max_bvp_drl_bits = gb.get_uniform(3) as u8 + 1;
    hdr.allow_max_bvp_drl_bits = gb.get_bit() != 0;
    if !hdr.reduced_still_picture_header {
        hdr.num_same_ref_comp = gb.get_bits(2) as u8;
    }

    if !hdr.reduced_still_picture_header {
        hdr.tip_mode = if gb.get_bit() != 0 {
            1 + gb.get_bit() as u8
        } else {
            0
        };
        hdr.tip = hdr.tip_mode != 0;
        if hdr.tip {
            hdr.tip_hole_fill = gb.get_bit() != 0;
        }
        hdr.mv_traj = gb.get_bit() != 0;
    }
    hdr.bawp = gb.get_bit() != 0;
    if !hdr.reduced_still_picture_header {
        hdr.cwp = gb.get_bit() != 0;
        hdr.imp_msk_bld = gb.get_bit() != 0;
        hdr.db_sub_pu = gb.get_bit() != 0;
        if hdr.tip_mode == 1 && hdr.db_sub_pu {
            hdr.tip_explicit_qp = gb.get_bit() != 0;
        }
    }

    if !hdr.reduced_still_picture_header {
        hdr.opfl_refine = gb.get_bits(2) as u8;
        hdr.refine_mv = gb.get_bit() != 0;
        if hdr.tip && (hdr.opfl_refine != 0 || hdr.refine_mv) {
            hdr.tip_refine_mv = gb.get_bit() != 0;
        }
        hdr.bru = gb.get_bit() != 0;
        hdr.adaptive_mvd = gb.get_bit() != 0;
        hdr.mvd_sign_derive = gb.get_bit() != 0;
        hdr.flex_mvres = gb.get_bit() != 0;
        hdr.global_motion = gb.get_bit() != 0;
        hdr.short_refresh_frame_flags = gb.get_bit() != 0;
    }

    if hdr.reduced_still_picture_header {
        hdr.screen_content_tools = AdaptiveBoolean::Adaptive;
        hdr.force_integer_mv = AdaptiveBoolean::Adaptive;
    } else {
        hdr.screen_content_tools = if gb.get_bit() != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            if gb.get_bit() != 0 {
                AdaptiveBoolean::On
            } else {
                AdaptiveBoolean::Off
            }
        };
        hdr.force_integer_mv = if hdr.screen_content_tools != AdaptiveBoolean::Off {
            if gb.get_bit() != 0 {
                AdaptiveBoolean::Adaptive
            } else {
                if gb.get_bit() != 0 {
                    AdaptiveBoolean::On
                } else {
                    AdaptiveBoolean::Off
                }
            }
        } else {
            AdaptiveBoolean::Adaptive
        };
    }

    hdr.fsc = gb.get_bit() != 0;
    hdr.idtx_intra = hdr.fsc || gb.get_bit() != 0;
    hdr.ist[0] = gb.get_bit() != 0;
    hdr.ist[1] = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.chroma_dctonly = gb.get_bit() != 0;
    }
    if !hdr.reduced_still_picture_header {
        hdr.inter_ddt = gb.get_bit() != 0;
    }
    hdr.reduced_tx_part_set = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.cctx = gb.get_bit() != 0;
    }

    let tcq_bit = gb.get_bit();
    hdr.tcq = if tcq_bit != 0 {
        if !hdr.reduced_still_picture_header && gb.get_bit() != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            AdaptiveBoolean::On
        }
    } else {
        AdaptiveBoolean::Off
    };
    if hdr.tcq != AdaptiveBoolean::On {
        hdr.parity_hiding = gb.get_bit() != 0;
    }

    hdr.avg_cdf = hdr.reduced_still_picture_header || gb.get_bit() != 0;
    if hdr.avg_cdf {
        hdr.avg_cdf_type = if hdr.reduced_still_picture_header || gb.get_bit() != 0 {
            1
        } else {
            0
        };
    }

    if hdr.layout != PixelLayout::I400 {
        hdr.separate_uv_delta_q = gb.get_bit() != 0;
    }
    hdr.equal_ac_dc_q = gb.get_bit() != 0;
    if !hdr.equal_ac_dc_q {
        hdr.base_ydc_dq = gb.get_bits(5) as i8 - 23;
        hdr.ydc_dq_enabled = gb.get_bit() != 0;
    }
    if hdr.layout != PixelLayout::I400 {
        if !hdr.equal_ac_dc_q {
            hdr.base_uvdc_dq = gb.get_bits(5) as i8 - 23;
            hdr.uvdc_dq_enabled = gb.get_bit() != 0;
        }
        hdr.base_uvac_dq = gb.get_bits(5) as i8 - 23;
        hdr.uvac_dq_enabled = gb.get_bit() != 0;
        if hdr.equal_ac_dc_q {
            hdr.base_uvdc_dq = hdr.base_uvac_dq;
        }
    }

    hdr.disable_loopfilters_across_tiles = gb.get_bit() != 0;
    hdr.cdef = gb.get_bit() != 0;
    hdr.gdf = gb.get_bit() != 0;
    if hdr.gdf && hdr.sb128 == 0 {
        hdr.gdf_unit_matches_sbsz = gb.get_bit() != 0;
    }
    hdr.restoration = gb.get_bit() != 0;
    if hdr.restoration {
        let no_pc_wiener = gb.get_bit() as u8;
        let no_ns_wiener_y = gb.get_bit() as u8;
        hdr.rst_disable_mask[0] = (no_ns_wiener_y << 1) | no_pc_wiener;
        if gb.get_bit() != 0 {
            hdr.rst_disable_mask[1] = (gb.get_bit() as u8) << 1 | 1;
        } else {
            hdr.rst_disable_mask[1] = hdr.rst_disable_mask[0] | 1;
        }
    }
    hdr.ccso = gb.get_bit() != 0;
    if hdr.ccso {
        hdr.ccso_unit_matches_sbsz = gb.get_bit() != 0;
    }
    hdr.cdef_on_skiptx = if hdr.reduced_still_picture_header {
        AdaptiveBoolean::Adaptive
    } else if gb.get_bit() != 0 {
        AdaptiveBoolean::On
    } else if gb.get_bit() != 0 {
        AdaptiveBoolean::Off
    } else {
        AdaptiveBoolean::Adaptive
    };
    hdr.df_par_bits = 2 + gb.get_bits(2) as u8;

    let tiling_present = gb.get_bit();
    if tiling_present != 0 {
        let tiling_type = gb.get_bit();
        hdr.tiling.present = if tiling_type != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            AdaptiveBoolean::On
        };
        parse_tile_info(
            &mut hdr.tiling.t,
            gb,
            hdr.sb128,
            hdr.sb128,
            hdr.max_width,
            hdr.max_height,
            hdr.level,
            hdr.tier,
        );
    }

    hdr.film_grain_present = gb.get_bit() != 0;

    if gb.has_error() {
        return Err(Rav2dError::InvalidData);
    }

    if !strict {
        return Ok(hdr);
    }

    // extension handling — skip for non-strict mode
    let has_extension = gb.get_bit() != 0;
    if has_extension {
        // skip extension bits (we don't parse them)
    }

    check_trailing_bits(gb, strict)?;
    Ok(hdr)
}

pub fn parse_sequence_header(data: &[u8]) -> Result<SequenceHeader> {
    if data.is_empty() {
        return Err(Rav2dError::InvalidData);
    }
    let mut gb = GetBits::new(data);
    parse_seq_hdr(&mut gb, false)
}

/// dav2d DAV2D_MAX_MFH_NUM: multi-frame header ids are 1..16.
pub const MAX_MFH_NUM: usize = 16;

/// §5.18.6.1. Output TIPs signal only the base index and chroma AC offsets.
fn parse_quantization(gb: &mut GetBits, seq: &SequenceHeader, tip: bool) -> FhQuant {
    fn delta(gb: &mut GetBits) -> i8 {
        if gb.get_bit() != 0 {
            gb.get_sbits(7) as i8
        } else {
            0
        }
    }

    let mut q = FhQuant {
        yac: gb.get_bits(8 + (seq.hbd != 0) as i32) as u16,
        ..Default::default()
    };
    if !tip && seq.ydc_dq_enabled {
        q.ydc_delta = delta(gb);
    }
    let dc = !tip && seq.uvdc_dq_enabled;
    if seq.layout != PixelLayout::I400 && (dc || seq.uvac_dq_enabled) {
        let separate = seq.separate_uv_delta_q && gb.get_bit() != 0;
        let mut chroma = || {
            let dc = if dc { delta(gb) } else { 0 };
            let ac = if seq.uvac_dq_enabled { delta(gb) } else { 0 };
            [if seq.equal_ac_dc_q { ac } else { dc }, ac]
        };
        [q.udc_delta, q.uac_delta] = chroma();
        [q.vdc_delta, q.vac_delta] = if separate {
            chroma()
        } else {
            [q.udc_delta, q.uac_delta]
        };
    }
    q
}

/// §5.18.2 uses Round2, including for negative odd sums. The sequence
/// offset is added later, once, when computing the deblocking level.
fn tip_quantization(a: &FhQuant, b: &FhQuant) -> FhQuant {
    let mean = |x: i8, y: i8| ((i16::from(x) + i16::from(y) + 1) >> 1) as i8;
    FhQuant {
        yac: (a.yac + b.yac + 1) >> 1,
        uac_delta: mean(a.uac_delta, b.uac_delta),
        vac_delta: mean(a.vac_delta, b.vac_delta),
        ..Default::default()
    }
}

/// A projected frame can originate from a stream with a narrower set of
/// valid slots (open-key invalidation, or a previous restricted switch).
fn valid_order_sources<'a>(
    seq: &SequenceHeader,
    refs: &'a [RefState; NUM_REF_FRAMES],
    view: Option<OrderHintContext>,
) -> impl Iterator<Item = &'a FrameHeader> {
    refs[..usize::from(seq.ref_frames)]
        .iter()
        .enumerate()
        .filter_map(move |(index, slot)| {
            let source = slot.p.frame_hdr.as_deref()?;
            (!slot.restricted
                && !source.invalidated_alias(index)
                && view.is_none_or(|v| v.valid_slots & (1 << index) != 0))
            .then_some(source)
        })
}

/// §5.18.2. Expand the 1–16 coded bits before *any* reference selection.
/// Equality at the half range advances one period. Hidden pictures and
/// pictures outside this layer's dependencies cannot anchor the expansion.
fn display_order(
    seq: &SequenceHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    kind: ObuType,
    hdr: &FrameHeader,
    low: i32,
    view: Option<OrderHintContext>,
) -> Result<i32> {
    const DISPLAY_ORDER_HINT_BITS: u32 = 30;
    if kind == ObuType::ClosedLoopKf || hdr.restricted_prediction_switch {
        return Ok(low);
    }
    let showable = valid_order_sources(seq, refs, view)
        .filter(|other| other.show_immediate != 0 || other.show_implicit != 0)
        .filter(|other| match view {
            Some(v) => {
                v.temporal_layers & (1 << other.tlayer_id) != 0
                    && v.embedded_layers & (1 << other.mlayer_id) != 0
            }
            None => seq.allows_reference(hdr, other),
        })
        .map(|other| other.display_order_hint)
        .max()
        .unwrap_or(0);
    let period = 1 << seq.order_hint_n_bits;
    let offset = showable - period / 2 - low;
    let mut order = low;
    if offset >= 0 {
        order += (offset / period + 1) * period;
    }
    // §§7.4.4–5: sequential decoding and random access must agree on
    // the order relative to long-term pictures. For an OLK the sequence
    // enables this constraint even if its current import list is empty.
    let no_wrap = kind == ObuType::Ras
        || (kind == ObuType::OpenLoopKf && seq.number_of_bits_for_lt_frame_id != 0);
    if order >= 1 << (DISPLAY_ORDER_HINT_BITS - 1) || (no_wrap && order >= period) {
        return Err(Rav2dError::InvalidData);
    }
    Ok(order)
}

/// §6.17 compares every valid slot, including hidden and unselected
/// pictures. Dependency filtering only applies to the wrap anchor.
fn check_bru_order(
    seq: &SequenceHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    order: i32,
    view: Option<OrderHintContext>,
) -> Result<()> {
    if valid_order_sources(seq, refs, view).any(|other| order < other.display_order_hint) {
        return Err(Rav2dError::InvalidData);
    }
    Ok(())
}

/// §5.18.2 and §6.17. Resolve the update against the final prediction list,
/// after the frame dimensions have been decoded.
fn parse_bru(
    hdr: &mut FrameHeader,
    seq: &SequenceHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    gb: &mut GetBits,
) -> Result<()> {
    let count = hdr.n_ref_frames;
    if count == 0 || hdr.show_immediate == 0 {
        return Err(Rav2dError::InvalidData);
    }
    let reference = if count == 1 {
        0
    } else {
        gb.get_bits((count - 1).ilog2() as i32 + 1) as u8
    };
    let list = &hdr.refidx[..usize::from(count)];
    let slot = *list
        .get(usize::from(reference))
        .ok_or(Rav2dError::InvalidData)?;
    let src = ref_slot(refs, i32::from(slot))?
        .p
        .frame_hdr
        .as_ref()
        .ok_or(Rav2dError::InvalidData)?;
    if (src.width, src.height) != (hdr.width, hdr.height)
        || slot as u8 >= seq.ref_frames
        || hdr.refresh_frame_flags & (1 << slot) == 0
    {
        return Err(Rav2dError::InvalidData);
    }
    for (i, &other) in list.iter().enumerate() {
        let other_hdr = ref_slot(refs, i32::from(other))?
            .p
            .frame_hdr
            .as_ref()
            .ok_or(Rav2dError::InvalidData)?;
        if other_hdr.invalidated_alias(other as usize)
            || (i != usize::from(reference) && Arc::ptr_eq(src, other_hdr))
        {
            return Err(Rav2dError::InvalidData);
        }
    }
    let inactive = gb.get_bit() != 0;
    hdr.bru = Some(FhBru {
        reference,
        inactive,
        tile_active: Vec::new(),
    });
    if inactive {
        hdr.quant = FhQuant {
            yac: src.quant.yac,
            uac_delta: src.quant.uac_delta,
            vac_delta: src.quant.vac_delta,
            ..Default::default()
        };
        hdr.gmv.m.fill(crate::tables::DEFAULT_WM_PARAMS);
        hdr.sb128 = seq.sb128;
        hdr.disable_cdf_update = 1;
    }
    Ok(())
}

// §5.18.2. Keys omit the presence bit in short form. Switch and RAS
// always use full masks when their refresh is explicitly signalled.
fn read_refresh(gb: &mut GetBits, seq: &SequenceHeader, kind: FrameType) -> Result<u16> {
    if kind == FrameType::Switch || !seq.short_refresh_frame_flags {
        return Ok(gb.get_bits(seq.ref_frames as i32) as u16);
    }
    if kind != FrameType::Key && gb.get_bit() == 0 {
        return Ok(0);
    }
    let idx = gb.get_bits(seq.ref_frames_log2 as i32);
    if idx >= u32::from(seq.ref_frames) {
        return Err(Rav2dError::InvalidData);
    }
    Ok(1 << idx)
}

/// §§6.17, 7.4.5. Resolve every declared ID, even for an intra-coded
/// RAS. Only those live slots can appear in its prediction list.
fn read_ras_refresh(
    gb: &mut GetBits,
    seq: &SequenceHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    hdr: &mut FrameHeader,
    available: u16,
) -> Result<u16> {
    let mut missing = hdr.long_term_ids;
    let mut listed = 0;
    let mut short_term = 0;
    for (index, slot) in refs[..usize::from(seq.ref_frames)].iter().enumerate() {
        let Some(source) = slot.p.frame_hdr.as_deref() else {
            continue;
        };
        let bit = 1 << index;
        if available & bit == 0 || source.invalidated_alias(index) {
            continue;
        }
        if source.ltr_id >= 0 {
            let id = 1u128 << source.ltr_id;
            if hdr.long_term_ids & id != 0 {
                missing &= !id;
                listed |= bit;
            }
        } else if seq.affected_by_switch(source.mlayer_id, hdr.mlayer_id) {
            short_term |= bit;
        }
    }
    if missing != 0 {
        return Err(Rav2dError::InvalidData);
    }
    hdr.refresh_frame_flags = if seq.max_mlayer_id == 0 {
        ((1u32 << seq.ref_frames) - 1) as u16 & !listed
    } else {
        read_refresh(gb, seq, FrameType::Switch)?
    };
    if short_term & !hdr.refresh_frame_flags != 0
        || (hdr.refresh_frame_flags == 0 && hdr.show_immediate == 0)
    {
        return Err(Rav2dError::InvalidData);
    }
    Ok(listed)
}

/// Derive a read-only view of the next reference map. A split header
/// may still fail before its tiles arrive, so only commit in output::begin.
enum HeaderAccess {
    Projected(OrderHintContext),
    Open {
        first: bool,
        window: crate::internal::OpenKey,
    },
}

fn parse_frame_hdr(
    seqhdr: &SequenceHeader,
    refs: &[RefState; crate::headers::NUM_REF_FRAMES],
    multi_frame_hdr_seq_ids: &[Option<u8>; MAX_MFH_NUM],
    obu_type: ObuType,
    gb: &mut GetBits,
    layers: (u8, u8, u8),
    input: Option<HeaderAccess>,
) -> Result<FrameHeader> {
    use crate::levels::MotionMode;
    use crate::tables::{
        CCSO_QUANT_SZ, DEFAULT_WM_PARAMS, NS_WIENER_COEF_RANGE_UV, NS_WIENER_COEF_RANGE_Y,
        SUBSET_MASKS_UV, SUBSET_MASKS_Y, WIENER_NS_FILTERS,
    };

    // §§5.18, 6.4, 6.17: reference-only TIP cannot be an output OBU.
    let tip_output = matches!(obu_type, ObuType::LeadingTip | ObuType::Tip);
    if tip_output && seqhdr.tip_mode != 1 {
        return Err(Rav2dError::InvalidData);
    }
    // §6.4.1 applies even when no long-term picture is imported.
    if obu_type == ObuType::Ras && seqhdr.number_of_bits_for_lt_frame_id == 0 {
        return Err(Rav2dError::InvalidData);
    }
    // §6.2.2. Key and switching pictures are always temporal base
    // pictures, including sequences with separate T maps for each M.
    if layers.0 > seqhdr.max_tlayer_id
        || layers.1 > seqhdr.max_mlayer_id
        || (layers.0 != 0
            && matches!(
                obu_type,
                ObuType::ClosedLoopKf | ObuType::OpenLoopKf | ObuType::Switch | ObuType::Ras
            ))
    {
        return Err(Rav2dError::InvalidData);
    }
    // §§5.18.2, 7.4.4. In the open-key TU, a regular picture can
    // explicitly import a listed long-term slot, but only refreshed
    // slots participate in implicit ranking. The first regular picture
    // in a later TU drops the old map before expanding its order hint.
    let projected = matches!(input, Some(HeaderAccess::Projected(_)));
    let (view, mut explicit, implicit) = match input {
        None => (None, u16::MAX, u16::MAX),
        Some(HeaderAccess::Projected(view)) => (Some(view), u16::MAX, u16::MAX),
        Some(HeaderAccess::Open {
            first: false,
            window,
        }) => (None, window.survivors(refs), window.refreshed),
        Some(HeaderAccess::Open {
            first: true,
            window,
        }) => {
            let valid_slots = window.survivors(refs);
            let (temporal_layers, embedded_layers) = seqhdr.reference_layers(layers.0, layers.1);
            (
                Some(OrderHintContext {
                    valid_slots,
                    temporal_layers,
                    embedded_layers,
                    restricted_references: 0,
                }),
                valid_slots,
                valid_slots,
            )
        }
    };
    let mut hdr = FrameHeader {
        obu_type: Some(obu_type),
        tlayer_id: layers.0,
        mlayer_id: layers.1,
        xlayer_id: layers.2,
        ltr_id: -1,
        restricted_references: view.map_or(0, |v| v.restricted_references),
        ..Default::default()
    };

    // A frame either names a multi-frame header, which carries the sequence
    // header id, or codes that id itself (dav2d a0c3271a).
    let mfh_id = if obu_type == ObuType::Bridge {
        0
    } else {
        gb.get_vlc()
    };
    hdr.id = mfh_id.min(u8::MAX as u32) as u8;
    let seqhdr_idx = if mfh_id != 0 {
        match multi_frame_hdr_seq_ids.get(mfh_id as usize) {
            Some(Some(id)) => *id,
            _ => return Err(Rav2dError::InvalidData),
        }
    } else {
        u8::try_from(gb.get_vlc()).map_err(|_| Rav2dError::InvalidData)?
    };
    if seqhdr_idx != seqhdr.id {
        return Err(Rav2dError::InvalidData);
    }

    // §§5.18.2, 5.18.4.2. A bridge is a complete header-only frame.
    // The requested dimensions are caps, not unconditionally coded sizes.
    if obu_type == ObuType::Bridge {
        let index = gb.get_bits(seqhdr.ref_frames_log2 as i32) as usize;
        if index >= usize::from(seqhdr.ref_frames)
            || explicit & (1 << index) == 0
            || view.is_some_and(|v| v.valid_slots & (1 << index) == 0)
        {
            return Err(Rav2dError::InvalidData);
        }
        let producer = refs[index]
            .p
            .frame_hdr
            .as_ref()
            .ok_or(Rav2dError::InvalidData)?;
        if producer.xlayer_id != hdr.xlayer_id {
            return Err(Rav2dError::InvalidData);
        }
        let refresh = if gb.get_bit() != 0 {
            read_refresh(gb, seqhdr, FrameType::Inter)?
        } else {
            1 << index
        };
        let width = (gb.get_bits(seqhdr.width_n_bits as i32) + 1).min(producer.width as u32);
        let height = (gb.get_bits(seqhdr.height_n_bits as i32) + 1).min(producer.height as u32);
        return crate::decode::bridge::header(
            seqhdr,
            index as u8,
            producer,
            refs[index].restricted,
            (width, height),
            refresh,
            layers,
        )
        .map_err(|_| Rav2dError::InvalidData);
    }

    hdr.show_existing_frame = matches!(obu_type, ObuType::LeadingSef | ObuType::Sef) as u8;
    if hdr.show_existing_frame != 0 {
        hdr.existing_frame_idx = gb.get_bits(seqhdr.ref_frames_log2 as i32) as i8;
        if hdr.existing_frame_idx as u8 >= seqhdr.ref_frames {
            return Err(Rav2dError::InvalidData);
        }
        // AV2 §5.18.2. A derived SEF takes its hidden producer's order
        // and M layer. An explicit SEF has its own, possibly different hint.
        let index = hdr.existing_frame_idx as usize;
        let slot = &refs[index];
        let source = slot.p.frame_hdr.as_ref().ok_or(Rav2dError::InvalidData)?;
        if source.invalidated_alias(index)
            || slot.restricted
            || explicit & (1 << index) == 0
            || view.is_some_and(|v| v.valid_slots & (1 << index) == 0)
        {
            return Err(Rav2dError::InvalidData);
        }
        hdr.frame_type = source.frame_type;
        hdr.derive_sef_order_hint = gb.get_bit() != 0;
        if hdr.derive_sef_order_hint {
            if !slot.p.showable || source.show_immediate != 0 || source.show_implicit != 0 {
                return Err(Rav2dError::InvalidData);
            }
            hdr.frame_offset = source.frame_offset;
            hdr.display_order_hint = source.display_order_hint;
            hdr.mlayer_id = source.mlayer_id;
        } else {
            let low = gb.get_bits(seqhdr.order_hint_n_bits as i32) as i32;
            hdr.frame_offset = low as u16;
            hdr.display_order_hint = display_order(seqhdr, refs, obu_type, &hdr, low, view)?;
        }
        // film_grain_params for show_existing_frame (AV2 §5.9.31). These bits
        // are in the bitstream whenever the sequence carries grain; skipping
        // them leaves the reader mid-header and desyncs everything after.
        if seqhdr.film_grain_present {
            hdr.film_grain.present =
                (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.film_grain.present != 0 {
                hdr.film_grain.id = gb.get_bits(3) as u8;
                hdr.film_grain.seed = gb.get_bits(16);
            }
        }
        return Ok(hdr);
    }

    // §5.18.2. Imported long-term IDs are separate from the prediction
    // list. An open-loop key still has no inter reference positions.
    if seqhdr.reduced_still_picture_header {
        hdr.frame_type = FrameType::Key;
        hdr.show_immediate = 1;
    } else {
        match obu_type {
            ObuType::ClosedLoopKf | ObuType::OpenLoopKf => {
                hdr.frame_type = FrameType::Key;
            }
            ObuType::Ras | ObuType::Switch => {
                // A switching layer cannot depend on a lower embedded layer.
                if (0..hdr.mlayer_id).any(|m| seqhdr.affected_by_switch(hdr.mlayer_id, m)) {
                    return Err(Rav2dError::InvalidData);
                }
                hdr.frame_type = FrameType::Switch;
                hdr.restricted_prediction_switch = gb.get_bit() != 0;
            }
            ObuType::LeadingTip | ObuType::Tip => {
                hdr.frame_type = FrameType::Inter;
            }
            _ => {
                if gb.get_bit() == 0 {
                    hdr.frame_type = FrameType::Intra;
                } else {
                    hdr.frame_type = FrameType::Inter;
                }
            }
        }
        let bits = i32::from(seqhdr.number_of_bits_for_lt_frame_id);
        if bits != 0 {
            if hdr.frame_type == FrameType::Key {
                hdr.ltr_id = gb.get_bits(bits) as i8 - 1;
            }
            if matches!(obu_type, ObuType::Ras | ObuType::OpenLoopKf) {
                let count = gb.get_bits(3) as usize;
                for _ in 0..count {
                    let id = gb.get_bits(bits);
                    if id == (1 << bits) - 1 {
                        return Err(Rav2dError::InvalidData);
                    }
                    hdr.long_term_ids |= 1 << id;
                }
            }
        }
        if obu_type != ObuType::OpenLoopKf {
            hdr.show_immediate = gb.get_bit() as u8;
        }
        if hdr.show_immediate == 0 && !seqhdr.monotonic {
            hdr.show_implicit = gb.get_bit() as u8;
        }
    }

    hdr.primary_ref_frame = PRIMARY_REF_NONE;
    if !seqhdr.reduced_still_picture_header {
        hdr.frame_size_override = if hdr.frame_type == FrameType::Switch {
            1
        } else {
            gb.get_bit() as u8
        };
        let low = gb.get_bits(seqhdr.order_hint_n_bits as i32) as i32;
        hdr.frame_offset = low as u16;
        hdr.display_order_hint = display_order(seqhdr, refs, obu_type, &hdr, low, view)?;
        if hdr.frame_type == FrameType::Inter {
            hdr.primary_ref_signaled = gb.get_bit() as u8;
            if !tip_output {
                hdr.no_cross_frame_context = gb.get_bit() as u8;
            }
            if hdr.primary_ref_signaled != 0 {
                hdr.primary_ref_frame = gb.get_bits(3) as u8;
            }
        }
    }

    // refresh_frame_flags
    if obu_type == ObuType::ClosedLoopKf && seqhdr.max_mlayer_id == 0 {
        hdr.refresh_frame_flags = ((1u32 << seqhdr.ref_frames) - 1) as u16;
    } else if obu_type == ObuType::Ras {
        explicit = read_ras_refresh(
            gb,
            seqhdr,
            refs,
            &mut hdr,
            view.map_or(u16::MAX, |v| v.valid_slots),
        )?;
    } else {
        hdr.refresh_frame_flags = read_refresh(gb, seqhdr, hdr.frame_type)?;
    }

    let mut tip_output_frame = false;
    let mut implicit_refs = false;

    if hdr.is_inter_or_switch() {
        // dav2d 86ca0fdb: with explicit_ref_frame_map on in the sequence, each
        // frame says whether it uses it.
        let explicit_ref_frame_map = hdr.frame_type == FrameType::Switch
            || (seqhdr.explicit_ref_frame_map && gb.get_bit() != 0);
        if !explicit_ref_frame_map && hdr.restricted_references != 0 {
            return Err(Rav2dError::InvalidData);
        }
        if explicit_ref_frame_map {
            hdr.n_ref_frames = gb.get_bits(3) as u8;
            if hdr.n_ref_frames as i32 > imin(7, seqhdr.ref_frames as i32) {
                return Err(Rav2dError::InvalidData);
            }
            for n in 0..hdr.n_ref_frames as usize {
                let index = gb.get_bits(seqhdr.ref_frames_log2 as i32) as usize;
                if index >= usize::from(seqhdr.ref_frames)
                    || explicit & (1 << index) == 0
                    || refs[index]
                        .p
                        .frame_hdr
                        .as_ref()
                        .is_none_or(|source| source.invalidated_alias(index))
                {
                    return Err(Rav2dError::InvalidData);
                }
                hdr.refidx[n] = index as i8;
            }
        } else {
            implicit_refs = true;
            hdr.n_ref_frames = get_ref_frames(&mut hdr, seqhdr, refs, false, implicit) as u8;
        }
    }

    read_frame_size(&mut hdr, seqhdr, refs, gb)?;

    if hdr.is_inter_or_switch() {
        if implicit_refs {
            hdr.n_ref_frames = get_ref_frames(&mut hdr, seqhdr, refs, true, implicit) as u8;
        }
        let poc = hdr.display_order_hint;
        for n in 0..hdr.n_ref_frames as usize {
            let slot = ref_slot(refs, hdr.refidx[n] as i32)?;
            let refhdr = slot.p.frame_hdr.as_ref().ok_or(Rav2dError::InvalidData)?;
            if !seqhdr.allows_reference(&hdr, refhdr) {
                return Err(Rav2dError::InvalidData);
            }
            if !projected
                && (slot.restricted
                    || (hdr.restricted_prediction_switch
                        && seqhdr.affected_by_switch(refhdr.mlayer_id, hdr.mlayer_id)))
            {
                hdr.restricted_references |= 1 << n;
            }
            // §7.8 excludes restricted pictures from the past/future lists.
            let hint = hdr.reference_order(n, refhdr);
            if hint == crate::env::RESTRICTED_OH {
                continue;
            }
            let pocdiff = get_poc_diff(poc, hint);
            hdr.has_future_refs |= (pocdiff < 0) as u8;
            hdr.has_past_refs |= (pocdiff > 0) as u8;
        }
        // §6.17.2. Restricted sources can provide samples but not
        // the primary reference's entropy and tool state.
        if hdr.primary_ref_frame != PRIMARY_REF_NONE
            && (hdr.primary_ref_frame >= hdr.n_ref_frames
                || hdr.restricted_references & (1 << hdr.primary_ref_frame) != 0)
        {
            return Err(Rav2dError::InvalidData);
        }
        hdr.has_bothside_refs = (hdr.has_future_refs != 0 && hdr.has_past_refs != 0) as u8;

        if seqhdr.bru && hdr.frame_type == FrameType::Inter && !tip_output && gb.get_bit() != 0 {
            check_bru_order(seqhdr, refs, hdr.display_order_hint, view)?;
            parse_bru(&mut hdr, seqhdr, refs, gb)?;
            if hdr.bru_inactive() {
                select_primary_refs(&mut hdr, refs, view);
            }
        }
    }

    if hdr.is_inter_or_switch() && !hdr.bru_inactive() {
        if seqhdr.ref_frame_mvs && hdr.frame_type == FrameType::Inter {
            hdr.use_ref_frame_mvs = gb.get_bit() as u8;
        }
        hdr.tmvp_sample_step = 1
            + (hdr.use_ref_frame_mvs != 0
                && hdr.n_ref_frames > 1
                && seqhdr.sb128 != 0
                && gb.get_bit() != 0) as u8;

        hdr.tip.subpel_filter = FilterMode::Sharp8Tap as u8;
        if seqhdr.tip && hdr.n_ref_frames > 1 && hdr.use_ref_frame_mvs != 0 {
            if tip_output {
                hdr.tip.frame_mode = 2; // output
                hdr.opfl_refine_type = 2 * (seqhdr.opfl_refine != 0 && seqhdr.tip_refine_mv) as u8;
            } else {
                hdr.tip.frame_mode = gb.get_bit() as u8;
                hdr.opfl_refine_type = if seqhdr.opfl_refine < 3 {
                    seqhdr.opfl_refine
                } else if gb.get_bit() != 0 {
                    1
                } else {
                    2 * gb.get_bit() as u8
                };
            }
            if hdr.tip.frame_mode != 0 {
                if seqhdr.tip_hole_fill {
                    hdr.tip.hole_fill = gb.get_bit() as u8;
                }
                if hdr.has_bothside_refs == 0
                    || !seqhdr.tip_refine_mv
                    || (seqhdr.opfl_refine == 0 && !seqhdr.refine_mv)
                {
                    hdr.tip.global_wtd_idx = gb.get_bits(3) as u8;
                }
                if hdr.tip.frame_mode == 2 {
                    if gb.get_bit() == 0 {
                        hdr.tip.gmv_y = gb.get_bits(4) as i8;
                        hdr.tip.gmv_x = gb.get_bits(4) as i8;
                        if hdr.tip.gmv_y != 0 && gb.get_bit() != 0 {
                            hdr.tip.gmv_y = -hdr.tip.gmv_y;
                        }
                        if hdr.tip.gmv_x != 0 && gb.get_bit() != 0 {
                            hdr.tip.gmv_x = -hdr.tip.gmv_x;
                        }
                    }
                    hdr.tip.subpel_filter = if gb.get_bit() != 0 {
                        FilterMode::Sharp8Tap as u8
                    } else if gb.get_bit() != 0 {
                        FilterMode::Regular8Tap as u8
                    } else {
                        FilterMode::Smooth8Tap as u8
                    };
                }
            }
        } else {
            hdr.opfl_refine_type = if seqhdr.opfl_refine < 3 {
                seqhdr.opfl_refine
            } else if gb.get_bit() != 0 {
                1
            } else {
                2 * gb.get_bit() as u8
            };
        }

        if hdr.use_ref_frame_mvs != 0 {
            find_motion_field_refs(&mut hdr, refs)?;
        }
        if hdr.tip.frame_mode == 2 {
            if seqhdr.tip_explicit_qp {
                hdr.quant = parse_quantization(gb, seqhdr, true);
            } else {
                let tip_ref0 = *hdr
                    .refidx
                    .get(hdr.tip.r#ref[0] as usize)
                    .ok_or(Rav2dError::InvalidData)?;
                let tip_ref1 = *hdr
                    .refidx
                    .get(hdr.tip.r#ref[1] as usize)
                    .ok_or(Rav2dError::InvalidData)?;
                let ref1hdr = ref_slot(refs, tip_ref0 as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(Rav2dError::InvalidData)?;
                let ref2hdr = ref_slot(refs, tip_ref1 as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(Rav2dError::InvalidData)?;
                hdr.quant = tip_quantization(&ref1hdr.quant, &ref2hdr.quant);
            }
            if seqhdr.db_sub_pu {
                hdr.deblock.sub_pu = gb.get_bit() as u8;
                if hdr.deblock.sub_pu != 0 {
                    hdr.tip.apply_filter = gb.get_bit() as u8;
                }
            }

            if hdr.tip.apply_filter != 0 {
                parse_tile_info_frmhdr(&mut hdr, seqhdr, gb);
            } else {
                hdr.sb128 = if hdr.is_inter_or_switch() {
                    seqhdr.sb128
                } else {
                    if seqhdr.sb128 != 0 { 1 } else { 0 }
                };
                hdr.tiling.t.rows = 1;
                hdr.tiling.t.cols = 1;
                let shift = 6 + hdr.sb128 as i32;
                hdr.tiling.t.col_start_sb[0] = 0;
                hdr.tiling.t.col_start_sb[1] = ((hdr.width + ((1 << shift) - 1)) >> shift) as u16;
                hdr.tiling.t.row_start_sb[0] = 0;
                hdr.tiling.t.row_start_sb[1] = ((hdr.height + ((1 << shift) - 1)) >> shift) as u16;
            }

            hdr.disable_cdf_update = 1;
            select_primary_refs(&mut hdr, refs, view);
            tip_output_frame = true;
        }
    }

    // Without motion fields and at least two references the coded
    // mode cannot be TIP_FRAME_AS_OUTPUT. Never wait for ordinary tiles.
    if tip_output && !tip_output_frame {
        return Err(Rav2dError::InvalidData);
    }
    if !tip_output_frame && !hdr.bru_inactive() {
        // screen content tools
        hdr.allow_screen_content_tools = if seqhdr.screen_content_tools == AdaptiveBoolean::Adaptive
        {
            gb.get_bit() as u8
        } else {
            seqhdr.screen_content_tools as u8
        };
        if hdr.allow_screen_content_tools != 0 {
            hdr.force_integer_mv = if seqhdr.force_integer_mv == AdaptiveBoolean::Adaptive {
                gb.get_bit() as u8
            } else {
                seqhdr.force_integer_mv as u8
            };
        }

        hdr.allow_intrabc = gb.get_bit() as u8;
        if hdr.allow_intrabc != 0 {
            if hdr.is_key_or_intra() {
                hdr.allow_global_intrabc = gb.get_bit() as u8;
            }
            hdr.allow_local_intrabc = (hdr.allow_global_intrabc == 0 || gb.get_bit() != 0) as u8;
        }
        if hdr.allow_intrabc != 0 {
            hdr.max_bvp_drl_bits = if seqhdr.allow_max_bvp_drl_bits {
                gb.get_ref_uniform(3, seqhdr.def_max_bvp_drl_bits as u32) as u8 + 1
            } else {
                seqhdr.def_max_bvp_drl_bits
            };
        }

        if hdr.is_inter_or_switch() {
            hdr.max_drl_bits = if seqhdr.allow_frame_max_drl_bits {
                gb.get_ref_uniform(3, seqhdr.def_max_drl_bits as u32) as u8 + 1
            } else {
                seqhdr.def_max_drl_bits
            };
            if hdr.force_integer_mv == 0 {
                hdr.mv_precision = if gb.get_bit() != 0 {
                    2
                } else {
                    1 + 2 * gb.get_bit() as u8
                };
            }
            hdr.subpel_filter_mode = if gb.get_bit() != 0 {
                FilterMode::Switchable
            } else {
                match gb.get_bits(2) {
                    0 => FilterMode::Regular8Tap,
                    1 => FilterMode::Smooth8Tap,
                    2 => FilterMode::Sharp8Tap,
                    _ => FilterMode::Bilinear,
                }
            };
            if seqhdr.frame_motion_modes_present {
                hdr.motion_modes = 1;
                let mut n = 2u8;
                while n > 0 {
                    if (seqhdr.motion_modes & n) != 0 && gb.get_bit() != 0 {
                        hdr.motion_modes |= n;
                    }
                    if n == 16 {
                        break;
                    }
                    n <<= 1;
                }
            } else {
                hdr.motion_modes = seqhdr.motion_modes;
            }
        }

        hdr.disable_cdf_update = gb.get_bit() as u8;

        parse_tile_info_frmhdr(&mut hdr, seqhdr, gb);
        if hdr.tiling.t.log2_cols != 0 || hdr.tiling.t.log2_rows != 0 {
            if seqhdr.avg_cdf_type == 0 {
                hdr.tiling.update = gb
                    .get_bits(hdr.tiling.t.log2_cols as i32 + hdr.tiling.t.log2_rows as i32)
                    as u16;
            }
            if hdr.tiling.update >= hdr.tiling.t.cols as u16 * hdr.tiling.t.rows as u16 {
                return Err(Rav2dError::InvalidData);
            }
            hdr.tiling.n_bytes = gb.get_bits(2) as u8 + 1;
        }

        hdr.quant = parse_quantization(gb, seqhdr, false);
        hdr.secondary_ref_frame = PRIMARY_REF_NONE;
        if hdr.is_inter_or_switch() {
            select_primary_refs(&mut hdr, refs, view);
        }

        // segmentation
        hdr.segmentation.enabled = gb.get_bit() as u8;
        if hdr.segmentation.enabled != 0 {
            if seqhdr.segmentation.info_present
                && (!seqhdr.segmentation.adaptive || gb.get_bit() != 0)
            {
                hdr.segmentation.d = seqhdr.segmentation.d;
            } else {
                parse_seg_info(
                    &mut hdr.segmentation.d,
                    gb,
                    seqhdr.segmentation.max_segments(),
                );
            }
            if hdr.primary_ref_frame == PRIMARY_REF_NONE {
                hdr.segmentation.update_map = 1;
            } else {
                hdr.segmentation.update_map = gb.get_bit() as u8;
                if hdr.segmentation.update_map != 0 && hdr.frame_type != FrameType::Switch {
                    hdr.segmentation.temporal = gb.get_bit() as u8;
                }
            }
            let mut m = hdr.segmentation.d.skip_mask | hdr.segmentation.d.globalmv_mask;
            hdr.segmentation.preskip = (m != 0) as u8;
            m |= hdr.segmentation.d.delta_q_mask;
            hdr.segmentation.last_active_segid = if m != 0 { ulog2(m as u32) as i8 } else { -1 };
        }

        // qm
        hdr.quant.qm.enabled = gb.get_bit() as u8;
        if hdr.quant.qm.enabled != 0 {
            hdr.quant.qm.num = if hdr.segmentation.enabled != 0 {
                gb.get_bits(2) as u8 + 1
            } else {
                1
            };
            for n in 0..hdr.quant.qm.num as usize {
                hdr.quant.qm.y[n] = gb.get_bits(4) as u8;
                if seqhdr.layout != PixelLayout::I400 {
                    if gb.get_bit() != 0 {
                        hdr.quant.qm.u[n] = hdr.quant.qm.y[n];
                        hdr.quant.qm.v[n] = hdr.quant.qm.y[n];
                    } else {
                        hdr.quant.qm.u[n] = gb.get_bits(4) as u8;
                        hdr.quant.qm.v[n] = if seqhdr.separate_uv_delta_q {
                            gb.get_bits(4) as u8
                        } else {
                            hdr.quant.qm.u[n]
                        };
                    }
                }
            }
        }

        // delta q
        if hdr.quant.yac != 0 {
            hdr.delta.q.present = gb.get_bit() as u8;
            if hdr.delta.q.present != 0 {
                hdr.delta.q.res_log2 = gb.get_bits(2) as u8;
            }
        }

        // lossless
        let delta_lossless =
            hdr.delta.q.present == 0 && hdr.quant.effective_deltas(seqhdr).iter().all(|&v| v <= 0);
        hdr.all_lossless = 1;
        hdr.any_lossless = 0;
        for i in 0..seqhdr.segmentation.max_segments() {
            hdr.segmentation.qidx[i] =
                hdr.segmentation
                    .q_index(i32::from(hdr.quant.yac), i, i32::from(seqhdr.hbd))
                    as u16;
            hdr.segmentation.lossless[i] = (hdr.segmentation.qidx[i] == 0 && delta_lossless) as u8;
            hdr.all_lossless &= hdr.segmentation.lossless[i];
            hdr.any_lossless |= hdr.segmentation.lossless[i];
            // §5.18.2: qm_index is absent for lossless segments and is
            // inferred as zero when the frame has only one matrix set.
            let qm = &mut hdr.quant.qm;
            if qm.enabled != 0 && hdr.segmentation.lossless[i] == 0 {
                let index = if qm.num == 1 {
                    0
                } else {
                    gb.get_bits(1 + ulog2(u32::from(qm.num - 1))) as u8
                };
                if index >= qm.num {
                    return Err(Rav2dError::InvalidData);
                }
                qm.index[i] = Some(index);
            }
        }

        if hdr.all_lossless == 0 {
            hdr.tcq = if seqhdr.tcq == AdaptiveBoolean::Adaptive {
                gb.get_bit() as u8
            } else {
                seqhdr.tcq as u8
            };
        }
        if hdr.all_lossless == 0 && hdr.tcq == 0 && seqhdr.parity_hiding {
            hdr.parity_hiding = gb.get_bit() as u8;
        }

        // deblock
        if hdr.all_lossless == 0 {
            if hdr.frame_type == FrameType::Inter && seqhdr.db_sub_pu {
                hdr.deblock.sub_pu = gb.get_bit() as u8;
            }
            hdr.deblock.level_y[0] = gb.get_bit() as u8;
            hdr.deblock.level_y[1] = gb.get_bit() as u8;
            if seqhdr.layout != PixelLayout::I400
                && (hdr.deblock.level_y[0] != 0 || hdr.deblock.level_y[1] != 0)
            {
                hdr.deblock.level_u = gb.get_bit() as u8;
                hdr.deblock.level_v = gb.get_bit() as u8;
            }
            let bits = seqhdr.df_par_bits as i32;
            let off = 1i32 << (bits - 1);
            if hdr.deblock.level_y[0] != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_y[0] = (gb.get_bits(bits) as i32 - off) as i8;
            }
            if hdr.deblock.level_y[1] != 0 {
                hdr.deblock.delta_q_y[1] = if gb.get_bit() != 0 {
                    (gb.get_bits(bits) as i32 - off) as i8
                } else {
                    hdr.deblock.delta_q_y[0]
                };
            }
            if hdr.deblock.level_u != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_u = (gb.get_bits(bits) as i32 - off) as i8;
            }
            if hdr.deblock.level_v != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_v = (gb.get_bits(bits) as i32 - off) as i8;
            }
        }

        // The GDF unit follows the superblock or is 128px, but never straddles
        // a tile boundary (dav2d 356f84c4/360bbd85, avm init_gdf).
        hdr.gdf.b64size = 1 << imax(!seqhdr.gdf_unit_matches_sbsz as i32, hdr.sb128 as i32);
        if !seqhdr.gdf_unit_matches_sbsz && hdr.sb128 == 0 && tile_start_mask(&hdr) & 1 != 0 {
            hdr.gdf.b64size = 1;
        }

        // gdf
        if hdr.all_lossless == 0 && seqhdr.gdf {
            let mut gdf_val: u8 = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if gdf_val != 0 {
                // avm reads the adaptive bit only when the frame holds more than
                // one GDF unit, counted per tile (`gdf_block_num > 1`). dav2d's
                // `max(w, h) > 128` misses SB-sized units and multiple tiles.
                if gdf_unit_count(&hdr) > 1 {
                    gdf_val += gb.get_bit() as u8;
                }
                let qp_base = if hdr.is_key_or_intra() { 85 } else { 110 };
                let qp_diff = hdr.quant.yac as i32 - qp_base - 48 * seqhdr.hbd as i32;
                let qp_idx_offset = gb.get_bits(2) as i32;
                hdr.gdf.qp_idx = iclip((qp_diff - 37) / 25, 0, 2) as u8 + qp_idx_offset as u8;
                hdr.gdf.scale = gb.get_bits(2) as u8 + 1;
            }
            hdr.gdf.enabled = match gdf_val {
                0 => AdaptiveBoolean::Off,
                1 => AdaptiveBoolean::On,
                _ => AdaptiveBoolean::Adaptive,
            };
        }

        // cdef
        if hdr.all_lossless == 0 && seqhdr.cdef {
            hdr.cdef.enabled = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.cdef.enabled != 0 {
                hdr.cdef.damping = gb.get_bits(2) as u8 + 3;
                hdr.cdef.n_strengths = gb.get_bits(3) as u8 + 1;
                hdr.cdef.on_skiptx = if seqhdr.cdef_on_skiptx == AdaptiveBoolean::Adaptive {
                    gb.get_bit() as u8
                } else {
                    seqhdr.cdef_on_skiptx as u8
                };
                for i in 0..hdr.cdef.n_strengths as usize {
                    let b = gb.get_bit() as i32;
                    hdr.cdef.y_strength[i] = gb.get_bits(6 - 4 * b) as u8;
                    if seqhdr.layout != PixelLayout::I400 {
                        let b = gb.get_bit() as i32;
                        hdr.cdef.uv_strength[i] = gb.get_bits(6 - 4 * b) as u8;
                    }
                }
            }
        }

        let n_bits_ref = if hdr.n_ref_frames <= 2 {
            hdr.n_ref_frames as i32 - 1
        } else {
            1 + ulog2(hdr.n_ref_frames as u32 - 1)
        };

        // §5.18.7.11 signals restoration tools and filter banks only for
        // NumPlanes, even if the sequence allows chroma restoration.
        let n_planes = if seqhdr.layout == PixelLayout::I400 {
            1
        } else {
            3
        };
        if hdr.all_lossless == 0 && seqhdr.restoration {
            for p in 0..n_planes {
                let disable_mask = seqhdr.rst_disable_mask[if p != 0 { 1 } else { 0 }];
                hdr.restoration.p[p].restoration_type = if disable_mask == 0 {
                    gb.get_bits(2) as u8
                } else if disable_mask == 3 {
                    RestorationType::None as u8
                } else {
                    gb.get_bit() as u8 * (3 - disable_mask)
                };

                if hdr.restoration.p[p].restoration_type >= RestorationType::NsWiener as u8 {
                    let is_inter = hdr.frame_type == FrameType::Inter;
                    let pd = &mut hdr.restoration.p[p].ns;
                    pd.frame_filters_on = gb.get_bit() as u8;
                    if pd.frame_filters_on != 0 {
                        if is_inter {
                            pd.temporal = gb.get_bit() as u8;
                        }
                        if pd.temporal != 0 {
                            let mut r#ref = 0u8;
                            if n_bits_ref > 0 {
                                r#ref = gb.get_bits(n_bits_ref) as u8;
                                pd.refidx = r#ref;
                                if r#ref >= hdr.n_ref_frames {
                                    return Err(Rav2dError::InvalidData);
                                }
                            }
                            if hdr.restricted_references & (1 << r#ref) != 0 {
                                return Err(Rav2dError::InvalidData);
                            }
                            let refhdr = ref_slot(refs, hdr.refidx[r#ref as usize] as i32)?
                                .p
                                .frame_hdr
                                .as_ref()
                                .ok_or(Rav2dError::InvalidData)?;
                            let mut rpd = &refhdr.restoration.p[p].ns;
                            if rpd.frame_filters_on == 0 && p != 0 {
                                rpd = &refhdr.restoration.p[3 - p].ns;
                            }
                            if rpd.frame_filters_on == 0 {
                                return Err(Rav2dError::InvalidData);
                            }
                            pd.num_classes_idx = rpd.num_classes_idx;
                            pd.num_classes = rpd.num_classes;
                        } else if p == 0 {
                            // avm reads the class count only where more than
                            // one class is allowed (`max_num_classes`), and
                            // chroma allows one. dav2d reads it for every
                            // plane, which shifts the rest of the header.
                            let val = gb.get_bits(3) as u8;
                            pd.num_classes_idx = val;
                            pd.num_classes = 1
                                + val
                                + imax(val as i32 - 3, 0) as u8
                                + imax(val as i32 - 5, 0) as u8 * 2;
                        } else {
                            pd.num_classes_idx = 0;
                            pd.num_classes = 1;
                        }
                    } else {
                        pd.num_classes_idx = 0;
                        pd.num_classes = 1;
                    }
                }
            }

            hdr.restoration.unit_size[0] = 9;
            if hdr.restoration.p[0].restoration_type != 0 {
                if gb.get_bit() != 0 {
                    hdr.restoration.unit_size[0] -= 1;
                } else if hdr.sb128 < 2 && gb.get_bit() == 0 {
                    hdr.restoration.unit_size[0] -= 2 + (hdr.sb128 == 0 && gb.get_bit() == 0) as u8;
                }
            }

            let ss = (seqhdr.layout != PixelLayout::I444) as u8;
            hdr.restoration.unit_size[1] = 9 - ss;
            if hdr.restoration.p[1].restoration_type != 0
                || hdr.restoration.p[2].restoration_type != 0
            {
                if gb.get_bit() != 0 {
                    hdr.restoration.unit_size[1] -= 1;
                } else if hdr.sb128 < 2 && gb.get_bit() == 0 {
                    hdr.restoration.unit_size[1] -= 2 + (hdr.sb128 == 0 && gb.get_bit() == 0) as u8;
                }
                if hdr.restoration.unit_size[1] < 6 - seqhdr.ss_ver {
                    return Err(Rav2dError::InvalidData);
                }
            }

            // NS wiener filter parsing
            for p in 0..n_planes {
                let mut ref_filters = [[0i8; 18]; 48];
                if hdr.restoration.p[p].ns.frame_filters_on == 0 {
                    continue;
                }
                let n_feat = 16 + 2 * (p != 0) as usize;
                // §5.20.10.6 search_frame_filters reserves at least 16
                // PC predictors for luma. Chroma never has a PC group.
                let n_classes = hdr.restoration.p[p].ns.num_classes as usize;
                let pc = seqhdr.rst_disable_mask[0] & 1 == 0;
                let bank_size = if pc { 64 } else { 16 };
                let pc_luma = pc && p == 0;
                let n_ref_filters = bank_size - n_classes - if pc_luma { 16 } else { 0 };
                if hdr.restoration.p[p].ns.temporal != 0 {
                    let ref_hdr = refs
                        [hdr.refidx[hdr.restoration.p[p].ns.refidx as usize] as usize]
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(Rav2dError::InvalidData)?;
                    let mut rpd = &ref_hdr.restoration.p[p].ns;
                    if rpd.frame_filters_on == 0 {
                        rpd = &ref_hdr.restoration.p[3 - p].ns;
                    }
                    let nc = hdr.restoration.p[p].ns.num_classes as usize;
                    for n in 0..nc {
                        hdr.restoration.p[p].ns.filter[n][..n_feat]
                            .copy_from_slice(&rpd.filter[n][..n_feat]);
                    }
                    continue;
                }

                let mut i = 0usize;
                for r in 0..hdr.n_ref_frames as usize {
                    if hdr.frame_type == FrameType::Switch
                        || hdr.restricted_references & (1 << r) != 0
                    {
                        continue;
                    }
                    let ref_hdr = ref_slot(refs, hdr.refidx[r] as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(Rav2dError::InvalidData)?;
                    let dirs: &[i8] = &[0, 1, -1];
                    let mut dir = dirs[if p == 0 {
                        0
                    } else if p == 1 {
                        1
                    } else {
                        2
                    }];
                    let mut p2 = p as i32;
                    loop {
                        let rpd = &ref_hdr.restoration.p[p2 as usize].ns;
                        if rpd.frame_filters_on != 0 {
                            let n_classes =
                                imin(n_ref_filters as i32 - i as i32, rpd.num_classes as i32)
                                    as usize;
                            for n in 0..n_classes {
                                ref_filters[i][..n_feat].copy_from_slice(&rpd.filter[n][..n_feat]);
                                i += 1;
                            }
                        }
                        if dir == 0 {
                            break;
                        }
                        p2 += dir as i32;
                        dir = 0;
                    }
                }

                let mut grp_ref_cnt = [0u8; 3];
                let pc_count = if pc_luma {
                    bank_size - n_classes - i
                } else {
                    0
                };
                let grp_cnt = [n_classes as u8, i as u8, pc_count as u8];
                let mut filter_refs = [0u8; 64];
                // The current bank initially contains one predictor.
                // With <= 2 temporal filters, predict the largest group,
                // giving ties to the smallest group index.
                let mut pred_grp: usize = if i > 2 {
                    1
                } else if pc_count > i.max(1) {
                    2
                } else {
                    usize::from(i > 1)
                };
                let nnz_grps = 1 + (grp_cnt[1] != 0) as i32 + (grp_cnt[2] != 0) as i32;
                for n in 0..n_classes {
                    let group = if nnz_grps == 1 || gb.get_bit() == 0 {
                        pred_grp
                    } else if nnz_grps == 2 {
                        2 - (grp_cnt[2] == 0) as usize - pred_grp
                    } else if gb.get_bit() != 0 {
                        2 - (pred_grp == 2) as usize
                    } else {
                        (pred_grp == 0) as usize
                    };
                    grp_ref_cnt[group] += 1;
                    if grp_ref_cnt[group] as usize + (group < pred_grp) as usize
                        > grp_ref_cnt[pred_grp] as usize
                    {
                        pred_grp = group;
                    }
                    let base = grp_cnt[0] as usize * (group != 0) as usize
                        + grp_cnt[1] as usize * (group == 2) as usize;
                    let range = if group != 0 {
                        grp_cnt[group] as u32
                    } else {
                        n as u32 + 1
                    };
                    filter_refs[n] = (base as u32
                        + if range == 1 {
                            0
                        } else {
                            gb.get_bits_subexp_u(range >> 1, range, 4)
                        }) as u8;
                }
                let mut exact_match_mask: u32 = 0;
                for n in 0..n_classes {
                    exact_match_mask |= gb.get_bit() << n;
                }
                let masks: &[u32] = if p != 0 {
                    &SUBSET_MASKS_UV
                } else {
                    &SUBSET_MASKS_Y
                };
                let cf_range: &[[i8; 2]] = if p != 0 {
                    &NS_WIENER_COEF_RANGE_UV
                } else {
                    &NS_WIENER_COEF_RANGE_Y
                };
                static SHUFFLED_INDEX: [u8; 64] = [
                    16, 7, 58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36,
                    17, 44, 32, 34, 4, 24, 52, 31, 37, 11, 33, 19, 35, 6, 22, 53, 63, 25, 41, 47,
                    1, 59, 0, 28, 40, 55, 48, 8, 5, 51, 9, 46, 56, 60, 15, 2, 13, 14, 57, 29, 3,
                    20, 39, 10,
                ];
                static ZERO: [i8; 18] = [0; 18];
                for n in 0..n_classes {
                    let r = filter_refs[n] as usize;
                    let ref_filter: [i8; 18] = if r == 0 {
                        ZERO
                    } else if r < n_classes {
                        hdr.restoration.p[p].ns.filter[r - 1]
                    } else if r < n_classes + grp_cnt[1] as usize {
                        ref_filters[r - n_classes]
                    } else {
                        // For a well-formed stream the filter groups partition the
                        // n_filters (<= 64) filters, so this index is always < 64.
                        // A malformed stream can produce an out-of-range reference
                        // r (C reads it out of bounds — UB, obu.c:1803); reject it.
                        let si = r - n_classes - grp_cnt[1] as usize;
                        if si >= SHUFFLED_INDEX.len() {
                            return Err(Rav2dError::InvalidData);
                        }
                        let idx = SHUFFLED_INDEX[si] as usize;
                        let mut tmp = [0i8; 18];
                        tmp[..16].copy_from_slice(&WIENER_NS_FILTERS[idx]);
                        tmp
                    };
                    if exact_match_mask & (1 << n) != 0 {
                        hdr.restoration.p[p].ns.filter[n][..n_feat]
                            .copy_from_slice(&ref_filter[..n_feat]);
                        continue;
                    }
                    hdr.restoration.p[p].ns.filter[n][..n_feat].fill(0);
                    let mut s = 0usize;
                    while s < 3 - (p != 0) as usize {
                        if gb.get_bit() == 0 {
                            break;
                        }
                        s += 1;
                    }
                    let symmetric = p != 0 && s != 0 && gb.get_bit() != 0;
                    let mask = masks[s];
                    let mut m = mask;
                    for ii in 0..n_feat {
                        if symmetric && ii >= 6 && ii % 2 == 1 {
                            hdr.restoration.p[p].ns.filter[n][ii] =
                                hdr.restoration.p[p].ns.filter[n][ii - 1];
                        } else if m & 1 != 0 {
                            let nbits = cf_range[ii][0] as i32;
                            // C promotes these int8_t operands to int and stores the
                            // sum back into an int8_t (obu.c:1820-1823). Do the
                            // arithmetic in i32 and truncate on store so a malformed
                            // reference filter can't overflow narrow i8 arithmetic;
                            // valid streams stay in range, so the result is unchanged.
                            let ref_off = (ref_filter[ii] as i32 - cf_range[ii][1] as i32) as u32;
                            let coef = gb.get_bits_subexp_u(ref_off, 1 << nbits, nbits - 3) as i32
                                + cf_range[ii][1] as i32;
                            hdr.restoration.p[p].ns.filter[n][ii] = coef as i8;
                        }
                        m >>= 1;
                    }
                }
            }
        }

        // As for GDF: 256px by default, the superblock when asked, and shrunk
        // so a unit never straddles a tile boundary.
        hdr.ccso.b64size = 1
            << if seqhdr.ccso_unit_matches_sbsz {
                hdr.sb128
            } else {
                2
            };
        if !seqhdr.ccso_unit_matches_sbsz && hdr.sb128 < 2 {
            let mask = tile_start_mask(&hdr);
            if mask & 3 != 0 && hdr.sb128 == 0 {
                hdr.ccso.b64size = 2 - (mask & 1) as u8;
            } else if mask & 1 != 0 {
                hdr.ccso.b64size = 2;
            }
        }

        // ccso
        if hdr.all_lossless == 0 && seqhdr.ccso {
            hdr.ccso.enabled = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.ccso.enabled != 0 {
                for p in 0..n_planes {
                    hdr.ccso.p[p].enabled = gb.get_bit() as u8;
                    if hdr.ccso.p[p].enabled == 0 {
                        continue;
                    }
                    if hdr.frame_type == FrameType::Inter {
                        hdr.ccso.p[p].reuse = gb.get_bit() as u8;
                        hdr.ccso.p[p].sb_reuse = gb.get_bit() as u8;
                        if hdr.ccso.p[p].reuse != 0 || hdr.ccso.p[p].sb_reuse != 0 {
                            let mut r#ref = 0u8;
                            if n_bits_ref > 0 {
                                r#ref = gb.get_bits(n_bits_ref) as u8;
                                hdr.ccso.p[p].refidx = r#ref;
                                if r#ref >= hdr.n_ref_frames {
                                    return Err(Rav2dError::InvalidData);
                                }
                            }
                            let refhdr = ref_slot(refs, hdr.refidx[r#ref as usize] as i32)?
                                .p
                                .frame_hdr
                                .as_ref()
                                .ok_or(Rav2dError::InvalidData)?;
                            if !ccso_reference_valid(&hdr, refhdr, p) {
                                return Err(Rav2dError::InvalidData);
                            }
                        }
                    }
                    if hdr.ccso.p[p].reuse == 0 {
                        hdr.ccso.p[p].bo_only = gb.get_bit() as u8;
                        hdr.ccso.p[p].scale_idx = gb.get_bits(2) as u8;
                        if hdr.ccso.p[p].bo_only != 0 {
                            hdr.ccso.p[p].max_band_log2 = gb.get_bits(3) as u8;
                        } else {
                            hdr.ccso.p[p].quant_idx = gb.get_bits(2) as u8;
                            hdr.ccso.p[p].ext_filter_support = gb.get_bits(3) as u8;
                            if hdr.ccso.p[p].ext_filter_support == 7 {
                                return Err(Rav2dError::InvalidData);
                            }
                            let si = hdr.ccso.p[p].scale_idx as usize;
                            let qi = hdr.ccso.p[p].quant_idx as usize;
                            if CCSO_QUANT_SZ[si][qi] != 0 {
                                hdr.ccso.p[p].edge_clf = gb.get_bit() as u8;
                            }
                            hdr.ccso.p[p].max_band_log2 = gb.get_bits(2) as u8;
                        }
                        let n_edge_off_intervals = if hdr.ccso.p[p].bo_only != 0 {
                            1
                        } else {
                            3 - hdr.ccso.p[p].edge_clf as usize
                        };
                        let max_band = 1usize << hdr.ccso.p[p].max_band_log2;
                        hdr.ccso.p[p].filter_off = [0; 64];
                        for n in 0..n_edge_off_intervals {
                            for m_idx in 0..n_edge_off_intervals {
                                let fo_base = n * 16 + m_idx * 4;
                                for o in 0..max_band {
                                    let mut off = 0u8;
                                    while off < 7 {
                                        if gb.get_bit() == 0 {
                                            break;
                                        }
                                        off += 1;
                                    }
                                    hdr.ccso.p[p].filter_off[fo_base + (o >> 1)] |=
                                        off << (4 * (o & 1));
                                }
                            }
                        }
                    } else {
                        let ccso_ref = *hdr
                            .refidx
                            .get(hdr.ccso.p[p].refidx as usize)
                            .ok_or(Rav2dError::InvalidData)?;
                        let refhdr = ref_slot(refs, ccso_ref as i32)?
                            .p
                            .frame_hdr
                            .as_ref()
                            .ok_or(Rav2dError::InvalidData)?;
                        let rp = &refhdr.ccso.p[p];
                        hdr.ccso.p[p].bo_only = rp.bo_only;
                        hdr.ccso.p[p].scale_idx = rp.scale_idx;
                        hdr.ccso.p[p].quant_idx = rp.quant_idx;
                        hdr.ccso.p[p].ext_filter_support = rp.ext_filter_support;
                        hdr.ccso.p[p].edge_clf = rp.edge_clf;
                        hdr.ccso.p[p].max_band_log2 = rp.max_band_log2;
                        hdr.ccso.p[p].filter_off = rp.filter_off;
                    }
                }
            }
        }

        if hdr.all_lossless == 0 {
            hdr.txfm_mode = if gb.get_bit() != 0 {
                TxfmMode::Switchable
            } else {
                TxfmMode::Largest
            };
        }

        if hdr.is_inter_or_switch() {
            hdr.switchable_comp_refs = gb.get_bit() as u8;
            if hdr.frame_type == FrameType::Inter {
                hdr.skip_mode_enabled = gb.get_bit() as u8;
            }
            if seqhdr.bawp {
                hdr.bawp = gb.get_bit() as u8;
            }
            if seqhdr.motion_modes & (1 << MotionMode::WarpDelta as u8) != 0 {
                hdr.warp_motion = gb.get_bit() as u8;
            }
        }

        hdr.reduced_txtp_set = gb.get_bits(2) as u8;

        for i in 0..7 {
            hdr.gmv.m[i] = DEFAULT_WM_PARAMS;
        }
        if hdr.is_inter_or_switch() && seqhdr.global_motion && gb.get_bit() != 0 {
            // §5.18.9.1. With no references, ns(1) infers zero and
            // selects the identity base, just as a switch does.
            hdr.gmv.r#ref = if hdr.frame_type == FrameType::Switch || hdr.n_ref_frames == 0 {
                hdr.n_ref_frames
            } else {
                gb.get_uniform(hdr.n_ref_frames as u32 + 1) as u8
            };
            let (ref_base_mat, in_dist);
            if hdr.gmv.r#ref == hdr.n_ref_frames {
                ref_base_mat = DEFAULT_WM_PARAMS.matrix;
                in_dist = 1;
            } else {
                let refidx = *hdr
                    .refidx
                    .get(hdr.gmv.r#ref as usize)
                    .ok_or(Rav2dError::InvalidData)?;
                let refhdr = ref_slot(refs, refidx as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(Rav2dError::InvalidData)?;
                if refhdr.n_ref_frames == 0 {
                    ref_base_mat = DEFAULT_WM_PARAMS.matrix;
                    in_dist = 1;
                } else {
                    hdr.gmv.refref = if refhdr.n_ref_frames == 1 {
                        0
                    } else {
                        gb.get_uniform(refhdr.n_ref_frames as u32) as u8
                    };
                    ref_base_mat = refhdr.gmv.m[hdr.gmv.refref as usize].matrix;
                    in_dist = get_poc_diff(
                        refhdr.display_order_hint,
                        ref_slot(refs, refidx as i32)?.refpoc[hdr.gmv.refref as usize],
                    );
                }
            }
            for i in 0..hdr.n_ref_frames as usize {
                if !projected {
                    let source = ref_slot(refs, hdr.refidx[i] as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(Rav2dError::InvalidData)?;
                    let hint = hdr.reference_order(i, source);
                    if hint == crate::env::RESTRICTED_OH || hint == hdr.display_order_hint {
                        continue;
                    }
                }
                hdr.gmv.m[i].wm_type = if gb.get_bit() == 0 {
                    WarpedMotionType::Identity
                } else if gb.get_bit() != 0 {
                    WarpedMotionType::RotZoom
                } else {
                    WarpedMotionType::Affine
                };
                if hdr.gmv.m[i].wm_type == WarpedMotionType::Identity {
                    continue;
                }
                let mat = &mut hdr.gmv.m[i].matrix;
                let mut ref_mat = [0i32; 6];
                let out_dist = get_poc_diff(
                    hdr.display_order_hint,
                    ref_slot(refs, hdr.refidx[i] as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(Rav2dError::InvalidData)?
                        .display_order_hint,
                );
                rescale_matrix(&mut ref_mat, &ref_base_mat, in_dist, out_dist);

                if hdr.gmv.m[i].wm_type >= WarpedMotionType::RotZoom {
                    mat[2] =
                        (1 << 16) + 64 * gb.get_bits_subexp((ref_mat[2] - (1 << 16)) >> 6, 512);
                    mat[3] = 64 * gb.get_bits_subexp(ref_mat[3] >> 6, 512);
                }
                if hdr.gmv.m[i].wm_type == WarpedMotionType::Affine {
                    mat[4] = 64 * gb.get_bits_subexp(ref_mat[4] >> 6, 512);
                    mat[5] =
                        (1 << 16) + 64 * gb.get_bits_subexp((ref_mat[5] - (1 << 16)) >> 6, 512);
                } else {
                    mat[4] = -mat[3];
                    mat[5] = mat[2];
                }
                mat[0] = gb.get_bits_subexp(ref_mat[0] >> 13, 0x4000) * 8192;
                mat[1] = gb.get_bits_subexp(ref_mat[1] >> 13, 0x4000) * 8192;
                // §§7.13.3.14, 7.13.3.21. Keep the derived shear with the model
                // consumed by single and compound prediction. A valid matrix with
                // excessive shear still selects extended warp (affine == 0).
                if crate::warpmv::get_shear_params(&mut hdr.gmv.m[i]) != 0 {
                    return Err(Rav2dError::InvalidData);
                }
            }
        }
    } // end coded frame tools

    // grain
    if seqhdr.film_grain_present && (hdr.show_immediate != 0 || hdr.show_implicit != 0) {
        hdr.film_grain.present = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
        if hdr.film_grain.present != 0 {
            hdr.film_grain.id = gb.get_bits(3) as u8;
            hdr.film_grain.seed = gb.get_bits(16);
        }
    }

    if hdr.restricted_references >> hdr.n_ref_frames != 0 {
        return Err(Rav2dError::InvalidData);
    }
    Ok(hdr)
}

pub fn parse_tile_hdr(hdr: &FrameHeader, tile: &mut crate::internal::TileGroup, gb: &mut GetBits) {
    let n_tiles = hdr.tiling.t.cols as i32 * hdr.tiling.t.rows as i32;
    let have_tile_pos = if n_tiles > 1 {
        gb.get_bit() != 0
    } else {
        false
    };
    if have_tile_pos {
        let n_bits = hdr.tiling.t.log2_cols as i32 + hdr.tiling.t.log2_rows as i32;
        tile.start = gb.get_bits(n_bits) as i32;
        tile.end = gb.get_bits(n_bits) as i32;
    } else {
        tile.start = 0;
        tile.end = n_tiles - 1;
    }
}

fn parse_fgm_hdr(gb: &mut GetBits) -> Result<(PixelLayout, [Option<FilmGrainData>; 8])> {
    let mask = gb.get_bits(8) as u8;
    let layout_idx = gb.get_vlc();
    if mask == 0 || layout_idx > 3 {
        return Err(Rav2dError::InvalidData);
    }
    let layout = LAYOUTS[layout_idx as usize];

    let mut result: [Option<FilmGrainData>; 8] = Default::default();
    for idx in 0..8 {
        if mask & (1 << idx) == 0 {
            continue;
        }
        result[idx] = Some(parse_film_grain_data(gb, layout)?);
    }

    Ok((layout, result))
}

pub fn parse_cll(gb: &mut GetBits) -> ContentLightLevel {
    ContentLightLevel {
        max_content_light_level: gb.get_bits(16) as u16,
        max_frame_average_light_level: gb.get_bits(16) as u16,
    }
}

pub fn parse_mdcv(gb: &mut GetBits) -> MasteringDisplay {
    let mut md = MasteringDisplay::default();
    for i in 0..3 {
        md.primaries[i][0] = gb.get_bits(16) as u16;
        md.primaries[i][1] = gb.get_bits(16) as u16;
    }
    md.white_point[0] = gb.get_bits(16) as u16;
    md.white_point[1] = gb.get_bits(16) as u16;
    md.max_luminance = gb.get_bits(32);
    md.min_luminance = gb.get_bits(32);
    md
}

pub fn parse_ci_hdr(ci: &mut ContentInterpretation, gb: &mut GetBits) -> Result<()> {
    ci.scan_type = match gb.get_bits(2) {
        0 => ScanType::Unknown,
        1 => ScanType::Progressive,
        2 => ScanType::Interlace,
        3 => ScanType::InterlaceComplementary,
        _ => unreachable!(),
    };
    ci.color_description_present = gb.get_bit() != 0;
    ci.chroma_sample_position_present = gb.get_bit() != 0;
    ci.aspect_ratio_info_present = gb.get_bit() != 0;
    ci.timing_info_present = gb.get_bit() != 0;
    ci.extension_present = gb.get_bit() != 0;
    let _ = gb.get_bit(); // reserved

    if ci.color_description_present {
        let desc_type = gb.get_golomb(2);
        ci.color.desc_type = match desc_type {
            0 => ColorDescription::Explicit,
            1 => ColorDescription::Bt709Sdr,
            2 => ColorDescription::Bt2100Pq,
            3 => ColorDescription::Bt2100Hlg,
            4 => ColorDescription::Srgb,
            5 => ColorDescription::SrgbSycc,
            _ => ColorDescription::Explicit, // unknown → treat as explicit with unknown values
        };
        match ci.color.desc_type {
            ColorDescription::Explicit => {
                if desc_type == 0 {
                    ci.color.pri = u8_to_color_pri(gb.get_bits(8) as u8);
                    ci.color.trc = u8_to_trc(gb.get_bits(8) as u8);
                    ci.color.mtrx = u8_to_mc(gb.get_bits(8) as u8);
                } else {
                    ci.color.pri = ColorPrimaries::Unknown;
                    ci.color.trc = TransferCharacteristics::Unknown;
                    ci.color.mtrx = MatrixCoefficients::Unknown;
                }
            }
            ColorDescription::Bt709Sdr => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Bt709;
                ci.color.mtrx = MatrixCoefficients::Bt470Bg;
            }
            ColorDescription::Bt2100Pq => {
                ci.color.pri = ColorPrimaries::Bt2020;
                ci.color.trc = TransferCharacteristics::Smpte2084;
                ci.color.mtrx = MatrixCoefficients::Bt2020Ncl;
            }
            ColorDescription::Bt2100Hlg => {
                ci.color.pri = ColorPrimaries::Bt2020;
                ci.color.trc = TransferCharacteristics::Bt2020_10Bit;
                ci.color.mtrx = MatrixCoefficients::Bt2020Ncl;
            }
            ColorDescription::Srgb => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Srgb;
                ci.color.mtrx = MatrixCoefficients::Identity;
            }
            ColorDescription::SrgbSycc => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Srgb;
                ci.color.mtrx = MatrixCoefficients::Bt470Bg;
            }
        }
        ci.color.range = gb.get_bit() as u8;
    } else {
        ci.color.pri = ColorPrimaries::Unknown;
        ci.color.trc = TransferCharacteristics::Unknown;
        ci.color.mtrx = MatrixCoefficients::Unknown;
    }

    if ci.chroma_sample_position_present {
        ci.chr[0] = u32_to_chr(gb.get_vlc());
        ci.chr[1] = if ci.scan_type == ScanType::Progressive {
            ci.chr[0]
        } else {
            u32_to_chr(gb.get_vlc())
        };
    } else {
        ci.chr[0] = ChromaSamplePosition::Unknown;
        ci.chr[1] = ChromaSamplePosition::Unknown;
    }

    if ci.aspect_ratio_info_present {
        let sar_type = gb.get_bits(8) as u8;
        match sar_type {
            0 => ci.sar.sar_type = AspectRatio::Unknown,
            1 => {
                ci.sar.sar_type = AspectRatio::Sar1_1;
                ci.sar.w = 1;
                ci.sar.h = 1;
            }
            2 => {
                ci.sar.sar_type = AspectRatio::Sar12_11;
                ci.sar.w = 12;
                ci.sar.h = 11;
            }
            3 => {
                ci.sar.sar_type = AspectRatio::Sar10_11;
                ci.sar.w = 10;
                ci.sar.h = 11;
            }
            4 => {
                ci.sar.sar_type = AspectRatio::Sar16_11;
                ci.sar.w = 16;
                ci.sar.h = 11;
            }
            5 => {
                ci.sar.sar_type = AspectRatio::Sar40_33;
                ci.sar.w = 40;
                ci.sar.h = 33;
            }
            6 => {
                ci.sar.sar_type = AspectRatio::Sar24_11;
                ci.sar.w = 24;
                ci.sar.h = 11;
            }
            7 => {
                ci.sar.sar_type = AspectRatio::Sar20_11;
                ci.sar.w = 20;
                ci.sar.h = 11;
            }
            8 => {
                ci.sar.sar_type = AspectRatio::Sar32_11;
                ci.sar.w = 32;
                ci.sar.h = 11;
            }
            9 => {
                ci.sar.sar_type = AspectRatio::Sar80_33;
                ci.sar.w = 80;
                ci.sar.h = 33;
            }
            10 => {
                ci.sar.sar_type = AspectRatio::Sar18_11;
                ci.sar.w = 18;
                ci.sar.h = 11;
            }
            11 => {
                ci.sar.sar_type = AspectRatio::Sar15_11;
                ci.sar.w = 15;
                ci.sar.h = 11;
            }
            12 => {
                ci.sar.sar_type = AspectRatio::Sar64_33;
                ci.sar.w = 64;
                ci.sar.h = 33;
            }
            13 => {
                ci.sar.sar_type = AspectRatio::Sar160_99;
                ci.sar.w = 160;
                ci.sar.h = 99;
            }
            14 => {
                ci.sar.sar_type = AspectRatio::Sar4_3;
                ci.sar.w = 4;
                ci.sar.h = 3;
            }
            15 => {
                ci.sar.sar_type = AspectRatio::Sar3_2;
                ci.sar.w = 3;
                ci.sar.h = 2;
            }
            16 => {
                ci.sar.sar_type = AspectRatio::Sar2_1;
                ci.sar.w = 2;
                ci.sar.h = 1;
            }
            255 => {
                ci.sar.sar_type = AspectRatio::Explicit;
                ci.sar.w = gb.get_vlc();
                ci.sar.h = gb.get_vlc();
            }
            _ => return Err(Rav2dError::InvalidData),
        }
    }

    if ci.timing_info_present {
        ci.timing.num_units_in_display_tick = gb.get_bits(32);
        ci.timing.time_scale = gb.get_bits(32);
        if ci.timing.num_units_in_display_tick == 0 || ci.timing.time_scale == 0 {
            return Err(Rav2dError::InvalidData);
        }
        ci.timing.equal_elemental_interval = gb.get_bit() as u8;
        if ci.timing.equal_elemental_interval != 0 {
            let t = gb.get_vlc();
            if t == u32::MAX {
                return Err(Rav2dError::InvalidData);
            }
            ci.timing.num_ticks_per_elemental_duration = t + 1;
        }
    }

    Ok(())
}

fn u8_to_color_pri(v: u8) -> ColorPrimaries {
    match v {
        1 => ColorPrimaries::Bt709,
        2 => ColorPrimaries::Unknown,
        4 => ColorPrimaries::Bt470M,
        5 => ColorPrimaries::Bt470Bg,
        6 => ColorPrimaries::Bt601,
        7 => ColorPrimaries::Smpte240,
        8 => ColorPrimaries::Film,
        9 => ColorPrimaries::Bt2020,
        10 => ColorPrimaries::Xyz,
        11 => ColorPrimaries::Smpte431,
        12 => ColorPrimaries::Smpte432,
        22 => ColorPrimaries::Ebu3213,
        _ => ColorPrimaries::Unknown,
    }
}

fn u8_to_trc(v: u8) -> TransferCharacteristics {
    match v {
        1 => TransferCharacteristics::Bt709,
        2 => TransferCharacteristics::Unknown,
        4 => TransferCharacteristics::Bt470M,
        5 => TransferCharacteristics::Bt470Bg,
        6 => TransferCharacteristics::Bt601,
        7 => TransferCharacteristics::Smpte240,
        8 => TransferCharacteristics::Linear,
        9 => TransferCharacteristics::Log100,
        10 => TransferCharacteristics::Log100Sqrt10,
        11 => TransferCharacteristics::Iec61966,
        12 => TransferCharacteristics::Bt1361,
        13 => TransferCharacteristics::Srgb,
        14 => TransferCharacteristics::Bt2020_10Bit,
        15 => TransferCharacteristics::Bt2020_12Bit,
        16 => TransferCharacteristics::Smpte2084,
        17 => TransferCharacteristics::Smpte428,
        18 => TransferCharacteristics::Hlg,
        _ => TransferCharacteristics::Unknown,
    }
}

fn u8_to_mc(v: u8) -> MatrixCoefficients {
    match v {
        0 => MatrixCoefficients::Identity,
        1 => MatrixCoefficients::Bt709,
        2 => MatrixCoefficients::Unknown,
        4 => MatrixCoefficients::Fcc,
        5 => MatrixCoefficients::Bt470Bg,
        6 => MatrixCoefficients::Bt601,
        7 => MatrixCoefficients::Smpte240,
        8 => MatrixCoefficients::SmpteYcgco,
        9 => MatrixCoefficients::Bt2020Ncl,
        10 => MatrixCoefficients::Bt2020Cl,
        11 => MatrixCoefficients::Smpte2085,
        12 => MatrixCoefficients::ChromatNcl,
        13 => MatrixCoefficients::ChromatCl,
        14 => MatrixCoefficients::Ictcp,
        15 => MatrixCoefficients::IptC2,
        16 => MatrixCoefficients::YcgcoRe,
        17 => MatrixCoefficients::YcgcoRo,
        _ => MatrixCoefficients::Unknown,
    }
}

fn u32_to_chr(v: u32) -> ChromaSamplePosition {
    match v {
        0 => ChromaSamplePosition::Left,
        1 => ChromaSamplePosition::Center,
        2 => ChromaSamplePosition::TopLeft,
        3 => ChromaSamplePosition::Top,
        4 => ChromaSamplePosition::BottomLeft,
        5 => ChromaSamplePosition::Bottom,
        _ => ChromaSamplePosition::Unknown,
    }
}

pub fn read_frame_size(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; crate::headers::NUM_REF_FRAMES],
    gb: &mut GetBits,
) -> Result<()> {
    if hdr.frame_size_override != 0 && hdr.frame_type == FrameType::Inter {
        for i in 0..hdr.n_ref_frames as usize {
            if gb.get_bit() != 0 {
                // §6.17.4.3. The native slot mask is resolved before
                // frame_size_with_refs; the projected mask uses list positions.
                let slot = ref_slot(refs, hdr.refidx[i] as i32)?;
                if slot.restricted || hdr.restricted_references & (1 << i) != 0 {
                    return Err(Rav2dError::InvalidData);
                }
                let refhdr = slot.p.frame_hdr.as_ref().ok_or(Rav2dError::InvalidData)?;
                hdr.width = refhdr.width;
                hdr.height = refhdr.height;
                return Ok(());
            }
        }
    }
    if hdr.frame_size_override != 0 {
        hdr.width = gb.get_bits(seqhdr.width_n_bits as i32) as i32 + 1;
        hdr.height = gb.get_bits(seqhdr.height_n_bits as i32) as i32 + 1;
    } else {
        hdr.width = seqhdr.max_width;
        hdr.height = seqhdr.max_height;
    }
    Ok(())
}

fn get_ref_frames(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; crate::headers::NUM_REF_FRAMES],
    have_resolution: bool,
    allowed: u16,
) -> i32 {
    struct Score {
        score: i32,
        poc: i32,
        pocdiff: i8,
        qidx: u16,
        mlayer: u8,
        _res_ratio_log2: i8,
    }
    let mut ref_info: [Score; crate::headers::NUM_REF_FRAMES] = std::array::from_fn(|_| Score {
        score: 0,
        poc: 0,
        pocdiff: 0,
        qidx: 0,
        mlayer: 0,
        _res_ratio_log2: 0,
    });
    let mut sort_idx = [0u8; crate::headers::NUM_REF_FRAMES];
    let mut n_refs = 0usize;
    let mut restricted = 0u16;
    let mut have_fwd_refs = false;
    let poc = hdr.display_order_hint;

    for n in 0..crate::headers::NUM_REF_FRAMES {
        if have_fwd_refs {
            break;
        }
        if allowed & (1 << n) != 0
            && let Some(refhdr) = refs[n].p.frame_hdr.as_ref()
            && seqhdr.allows_reference(hdr, refhdr)
            && !refs[n].restricted
            && !refhdr.invalidated_alias(n)
        {
            have_fwd_refs = get_poc_diff(poc, refhdr.display_order_hint) < 0;
        }
    }

    let mlayer = hdr.mlayer_id as i32;
    let w = hdr.width;
    let h = hdr.height;
    let mut minq = 512i32;
    let mut maxq = -1i32;
    let mut last_refhdr_ptr: Option<*const FrameHeader> = None;

    for n in 0..crate::headers::NUM_REF_FRAMES {
        if allowed & (1 << n) == 0 {
            continue;
        }
        let refhdr_arc = match refs[n].p.frame_hdr.as_ref() {
            Some(fh) => fh,
            None => continue,
        };
        if refhdr_arc.invalidated_alias(n) {
            continue;
        }
        let refhdr_ptr = Arc::as_ptr(refhdr_arc);
        if last_refhdr_ptr == Some(refhdr_ptr) {
            continue;
        }
        let refhdr = refhdr_arc.as_ref();

        if !seqhdr.allows_reference(hdr, refhdr) {
            continue;
        }
        let ref_mlayer = refhdr.mlayer_id;

        if refs[n].restricted {
            if have_resolution {
                restricted |= 1 << n;
            }
            continue;
        }

        if have_resolution
            && (2 * w < refhdr.width
                || 2 * h < refhdr.height
                || w > 16 * refhdr.width
                || h > 16 * refhdr.height)
        {
            continue;
        }

        let ref_poc = refhdr.display_order_hint;
        let pocdiff = get_poc_diff(poc, ref_poc) as i8;
        let ref_qidx = refhdr.quant.yac;
        let res_ratio = -(ulog2((refhdr.width * refhdr.height) as u32) as i8);
        let tdist = (pocdiff as i32).abs() + mlayer - ref_mlayer as i32;
        let mut score = if have_fwd_refs {
            tdist << 6
        } else {
            128 - (128 >> imin(tdist, 6)) + imax(tdist - 6, 0)
        };
        score += res_ratio as i32 * (1 << 5) + ref_qidx as i32;

        ref_info[n] = Score {
            score,
            poc: ref_poc,
            pocdiff,
            qidx: ref_qidx,
            mlayer: ref_mlayer,
            _res_ratio_log2: res_ratio,
        };

        if sort_idx[..n_refs].iter().any(|&slot| {
            let other = &ref_info[usize::from(slot)];
            score == other.score && ref_poc == other.poc && ref_mlayer == other.mlayer
        }) {
            continue;
        }

        maxq = imax(ref_qidx as i32, maxq);
        minq = imin(ref_qidx as i32, minq);

        sort_idx[n_refs] = n as u8;
        n_refs += 1;
        last_refhdr_ptr = Some(refhdr_ptr);
    }

    // §7.7 get_unmapped_ref visits slots before score sorting. Equal
    // distances keep the first slot, even across different M layers.
    let ranked = &mut sort_idx[..n_refs];
    if n_refs > REFS_PER_FRAME {
        let q_thr = (maxq + minq + 1) >> 1;
        let mut sides = [(0, 0, 0); 2];
        for &slot in ranked.iter() {
            let r = &ref_info[usize::from(slot)];
            if i32::from(r.qidx) < q_thr || r.pocdiff == 0 {
                continue;
            }
            let (count, distance, furthest) = &mut sides[usize::from(r.pocdiff < 0)];
            *count += 1;
            if r.pocdiff.unsigned_abs() > *distance {
                *distance = r.pocdiff.unsigned_abs();
                *furthest = slot;
            }
        }
        let [past, future] = sides;
        let (count, _, slot) = if (past.0, past.1) >= (future.0, future.1) {
            past
        } else {
            future
        };
        if count != 0 {
            ref_info[usize::from(slot)].score = i32::MAX;
        }
    }
    ranked.sort_unstable_by_key(|&slot| (ref_info[usize::from(slot)].score, slot));

    // §7.7 appends restricted pictures in slot order only after size
    // resolution. They cannot anchor the first pass or displace a candidate.
    while restricted != 0 && n_refs < REFS_PER_FRAME {
        sort_idx[n_refs] = restricted.trailing_zeros() as u8;
        restricted &= restricted - 1;
        n_refs += 1;
    }
    for n in 0..REFS_PER_FRAME {
        hdr.refidx[n] = sort_idx[if n < n_refs { n } else { 0 }] as i8;
    }

    n_refs.min(REFS_PER_FRAME) as i32
}

fn find_motion_field_refs(
    hdr: &mut FrameHeader,
    refs: &[RefState; crate::headers::NUM_REF_FRAMES],
) -> Result<()> {
    let n_refs = hdr.n_ref_frames as usize;
    if n_refs < 2 {
        hdr.tip.r#ref = [0, 0];
        return Ok(());
    }

    let poc = hdr.display_order_hint;
    let mut hints = [0; REFS_PER_FRAME];
    for (n, hint) in hints[..n_refs].iter_mut().enumerate() {
        let refpoc = ref_slot(refs, hdr.refidx[n] as i32)?
            .p
            .frame_hdr
            .as_ref()
            .ok_or(Rav2dError::InvalidData)?;
        *hint = hdr.reference_order(n, refpoc);
        if refpoc.frame_type == FrameType::Switch {
            hdr.switch_references |= 1 << n;
        }
        hdr.motion_field_order[n] = n as u8;
    }
    let order = &mut hdr.motion_field_order[..n_refs];
    // §7.9.1 compares the references pairwise. Distances from the current
    // picture saturate at ±127 and can turn distinct hints into false ties.
    for i in 0..n_refs {
        for j in i + 1..n_refs {
            if get_poc_diff(hints[order[j] as usize], hints[order[i] as usize]) < 0 {
                order.swap(i, j);
            }
        }
    }
    // A coincident picture is not a future reference (§7.8). It can
    // still follow the last past picture if a strict future also exists.
    let n_past = order.partition_point(|&r| get_poc_diff(hints[r as usize], poc) < 0);
    let has_future = hints[..n_refs]
        .iter()
        .any(|&hint| hint != crate::env::RESTRICTED_OH && get_poc_diff(hint, poc) > 0);
    hdr.tip.r#ref = if n_past > 0 && has_future {
        [order[n_past - 1] as i8, order[n_past] as i8]
    } else if n_past >= 2 {
        [order[n_past - 1] as i8, order[n_past - 2] as i8]
    } else if hdr.tip.frame_mode != 0 {
        return Err(Rav2dError::InvalidData);
    } else {
        [0, 0]
    };
    Ok(())
}

fn select_primary_refs(
    hdr: &mut FrameHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    view: Option<OrderHintContext>,
) {
    let [primary, secondary] = derive_pri_sec_ref(hdr, refs, view);
    if hdr.primary_ref_signaled == 0 {
        hdr.primary_ref_frame = primary;
    }
    let selected = hdr.primary_ref_frame;
    hdr.secondary_ref_frame = if selected == PRIMARY_REF_NONE {
        PRIMARY_REF_NONE
    } else if selected != primary && (secondary == PRIMARY_REF_NONE || selected == secondary) {
        primary
    } else {
        secondary
    };
}

/// §7.7 first_slot_with_ref uses reconstruction identity. Two
/// independent layers can have the same order and identical headers.
fn first_slot_with_ref(
    refs: &[RefState; NUM_REF_FRAMES],
    index: usize,
    view: Option<OrderHintContext>,
) -> Option<&FrameHeader> {
    let source = refs.get(index)?.p.frame_hdr.as_ref()?;
    let valid = |i: usize| {
        !refs[i].restricted
            && !source.invalidated_alias(i)
            && view.is_none_or(|v| v.valid_slots & (1 << i) != 0)
    };
    if !valid(index)
        || refs[..index].iter().enumerate().any(|(i, earlier)| {
            valid(i)
                && earlier
                    .p
                    .frame_hdr
                    .as_ref()
                    .is_some_and(|h| Arc::ptr_eq(h, source))
        })
    {
        return None;
    }
    Some(source.as_ref())
}

/// §5.18.2: rank by absolute qindex difference, then distance
/// adjusted by the reference area, then the later display order.
/// Keep original list order on a tie and return list indices, not slots.
fn derive_pri_sec_ref(
    hdr: &FrameHeader,
    refs: &[RefState; NUM_REF_FRAMES],
    view: Option<OrderHintContext>,
) -> [u8; 2] {
    let mut result = [PRIMARY_REF_NONE; 2];
    if hdr.frame_type == FrameType::Switch {
        return result;
    }
    let mut ranks = [(u16::MAX, i32::MAX, std::cmp::Reverse(0)); 2];
    for (i, &slot) in hdr
        .refidx
        .iter()
        .take(usize::from(hdr.n_ref_frames))
        .enumerate()
    {
        let Some(source) = first_slot_with_ref(refs, slot as usize, view) else {
            continue;
        };
        if source.frame_type != FrameType::Inter
            || hdr.reference_order(i, source) == crate::env::RESTRICTED_OH
        {
            continue;
        }
        let area = i64::from(source.width) * i64::from(source.height);
        let Some(log_area) = area.checked_ilog2() else {
            continue;
        };
        let hint = source.display_order_hint;
        let rank = (
            source.quant.yac.abs_diff(hdr.quant.yac),
            get_poc_diff(hdr.display_order_hint, hint).abs() - 2 * log_area as i32,
            std::cmp::Reverse(hint),
        );
        if rank < ranks[0] {
            ranks[1] = ranks[0];
            result[1] = result[0];
            ranks[0] = rank;
            result[0] = i as u8;
        } else if rank < ranks[1] {
            ranks[1] = rank;
            result[1] = i as u8;
        }
    }
    result
}

pub(crate) const GLOBAL_XLAYER_ID: i32 = 31;

fn u32_to_obu_type(v: u32) -> Option<ObuType> {
    match v {
        1 => Some(ObuType::SeqHdr),
        2 => Some(ObuType::Td),
        3 => Some(ObuType::MultiFrameHdr),
        4 => Some(ObuType::ClosedLoopKf),
        5 => Some(ObuType::OpenLoopKf),
        6 => Some(ObuType::LeadingTileGrp),
        7 => Some(ObuType::TileGrp),
        8 => Some(ObuType::Metadata),
        9 => Some(ObuType::MetadataGrp),
        10 => Some(ObuType::Switch),
        11 => Some(ObuType::LeadingSef),
        12 => Some(ObuType::Sef),
        13 => Some(ObuType::LeadingTip),
        14 => Some(ObuType::Tip),
        15 => Some(ObuType::BufRmTiming),
        16 => Some(ObuType::LayerCfgRec),
        17 => Some(ObuType::AtlasSeg),
        18 => Some(ObuType::OpPtSet),
        19 => Some(ObuType::Bridge),
        20 => Some(ObuType::Msdo),
        21 => Some(ObuType::Ras),
        22 => Some(ObuType::Qm),
        23 => Some(ObuType::Fgm),
        24 => Some(ObuType::ContentInterp),
        25 => Some(ObuType::Padding),
        _ => None,
    }
}

impl Headers {
    /// Decode HLS once, either into the current context or a bounded
    /// speculative copy for a TU whose first frame has not arrived.
    fn receive(
        &mut self,
        obu_type: Option<ObuType>,
        gb: &mut GetBits<'_>,
        (tlayer_id, mlayer_id, xlayer_id): (u8, u8, u8),
        strict: bool,
    ) -> Result<bool> {
        use crate::levels::ObuMetaType;
        let mut changed = false;
        match obu_type {
            Some(ObuType::SeqHdr) => {
                let seq_hdr = parse_seq_hdr(gb, strict)?;
                changed = self.seq_hdr.as_ref().is_some_and(|old| **old != seq_hdr);
                if changed {
                    self.content_light = None;
                    self.mastering_display = None;
                    self.fgm = Default::default();
                    self.fgm.begin_unit();
                    self.ci = None;
                }
                self.seq_hdr = Some(Arc::new(seq_hdr));
            }
            Some(ObuType::Fgm) => {
                if self.seq_hdr.is_none() {
                    return Err(Rav2dError::InvalidData);
                }
                let (layout, updates) = parse_fgm_hdr(gb)?;
                check_trailing_bits(gb, strict)?;
                self.fgm
                    .stage(updates, layout, (tlayer_id, mlayer_id, xlayer_id))?;
            }

            Some(ObuType::ContentInterp) => {
                let mut ci = ContentInterpretation::default();
                parse_ci_hdr(&mut ci, gb)?;
                check_trailing_bits(gb, strict)?;
                self.ci = Some(ci);
            }

            Some(ObuType::Metadata) => {
                let meta_type = gb.get_uleb128();
                if gb.has_error() {
                    return Err(Rav2dError::InvalidData);
                }
                match meta_type {
                    v if v == ObuMetaType::HdrCll as u32 => {
                        let cll = parse_cll(gb);
                        check_trailing_bits(gb, strict)?;
                        self.content_light = Some(cll);
                    }
                    v if v == ObuMetaType::HdrMdcv as u32 => {
                        let md = parse_mdcv(gb);
                        check_trailing_bits(gb, strict)?;
                        self.mastering_display = Some(md);
                    }
                    _ => {} // ignore unknown metadata
                }
            }

            Some(ObuType::Padding) => {
                // ignore
            }

            Some(ObuType::MultiFrameHdr) => {
                // dav2d parse_multi_frame_hdr: only the ids are used; the size,
                // deblock and segmentation fields that follow are not applied.
                let seq_hdr_id = gb.get_vlc();
                let id = gb.get_vlc() as usize + 1;
                if gb.has_error() || id >= MAX_MFH_NUM || seq_hdr_id > u8::MAX as u32 {
                    return Err(Rav2dError::InvalidData);
                }
                self.multi_frame_hdr_seq_ids[id] = Some(seq_hdr_id as u8);
            }

            _ => {
                // unknown OBU type — ignore
            }
        }

        Ok(changed)
    }
}

impl DecoderContext {
    fn change_sequence(&mut self) {
        crate::decode::output::flush(self);
        self.first_in_tu = true;
        self.open_key = None;
        self.frame_hdr = None;
        self.refs = Default::default();
    }

    fn delimiter(&mut self) -> Result<()> {
        self.entry.check_unit_end()?;
        if let Some(mut staged) = self.entry.take_prefix()? {
            staged.fgm.delimiter()?;
        }
        if let Entry::Leading(x) = self.entry {
            self.entry = Entry::Open {
                x,
                prefix: Ok(None),
            };
        }
        self.hls.fgm.delimiter()?;
        self.first_in_tu = true;
        Ok(())
    }

    pub(crate) fn accept_prefix(&mut self) -> Result<()> {
        if let Some(staged) = self.entry.take_prefix()? {
            if self.hls.seq_hdr != staged.seq_hdr {
                self.change_sequence();
            }
            self.hls = *staged;
        }
        Ok(())
    }

    // §7.3.6: all frames of a leading coded extended layer unit
    // are leading. Its parameter updates are dropped with the pictures.
    fn skip_at_open(
        &mut self,
        kind: Option<ObuType>,
        ids: (u8, u8, u8),
        gb: &mut GetBits<'_>,
    ) -> Result<bool> {
        let picture = kind.is_some_and(ObuType::picture);
        match &mut self.entry {
            Entry::Initial | Entry::Closed | Entry::Sequential => return Ok(false),
            Entry::Keys(_) => return Err(Rav2dError::InvalidData),
            Entry::Leading(x) => {
                if picture && (ids.2 != *x || !kind.is_some_and(ObuType::leading)) {
                    return Err(Rav2dError::InvalidData);
                }
            }
            Entry::Open { x, .. } if kind.is_some_and(ObuType::leading) => {
                if *x != ids.2 {
                    return Err(Rav2dError::InvalidData);
                }
                self.entry = Entry::Leading(*x);
            }
            Entry::Open { .. } if picture => {
                self.accept_prefix()?;
                return Ok(false);
            }
            Entry::Open { prefix, .. } => {
                // A global or local prefix may be split across packets.
                // Defer syntax errors too, but always validate framing.
                if let Ok(slot) = prefix {
                    let staged = slot.get_or_insert_with(|| Box::new(self.hls.clone()));
                    if ids.2 != GLOBAL_XLAYER_ID as u8 {
                        staged.coded_layers.observe(ids.0, ids.1)?;
                    }
                    if let Err(error) = staged.receive(kind, gb, ids, self.strict_std_compliance) {
                        *prefix = Err(error);
                    }
                }
                return Ok(true);
            }
        }
        self.order_context = None;
        Ok(true)
    }
}

pub fn parse_obus(
    c: &mut DecoderContext,
    data: &[u8],
    user_qm: Option<&Arc<crate::quantizer::UserMatrices>>,
) -> Result<usize> {
    let mut hdr_gb = GetBits::new(data);

    let len = hdr_gb.get_uleb128() as usize;
    hdr_gb.bytealign();
    if hdr_gb.has_error() || len > hdr_gb.remaining_bytes() {
        return Err(Rav2dError::InvalidData);
    }
    let body_start = hdr_gb.byte_pos();
    let total_consumed = body_start + len;

    let body = &data[body_start..body_start + len];
    let mut gb = GetBits::new(if body.is_empty() { &[0u8] } else { body });

    let has_extension = gb.get_bit() != 0;
    let obu_type_raw = gb.get_bits(5);
    let tlayer_id = gb.get_bits(2) as i32;

    let obu_type = u32_to_obu_type(obu_type_raw);
    let requires_global = matches!(obu_type, Some(ObuType::Td | ObuType::Msdo));
    let mut mlayer_id = 0i32;
    let mut xlayer_id = if requires_global { GLOBAL_XLAYER_ID } else { 0 };
    if has_extension {
        mlayer_id = gb.get_bits(3) as i32;
        xlayer_id = gb.get_bits(5) as i32;
    }

    if gb.has_error() {
        return Err(Rav2dError::InvalidData);
    }

    // §6.2.2. Validate the scope before skipping any OBU or recording
    // its layer. A global OBU never consumes a local layer ID.
    let global = xlayer_id == GLOBAL_XLAYER_ID;
    let base_only = matches!(
        obu_type,
        Some(ObuType::LayerCfgRec | ObuType::AtlasSeg | ObuType::OpPtSet)
    );
    let permits_global = requires_global
        || base_only
        || matches!(
            obu_type,
            Some(
                ObuType::BufRmTiming | ObuType::Metadata | ObuType::MetadataGrp | ObuType::Padding
            )
        );
    if (requires_global && !global)
        || (global && !permits_global)
        || ((global || base_only || obu_type == Some(ObuType::SeqHdr))
            && (tlayer_id != 0 || mlayer_id != 0))
    {
        return Err(Rav2dError::InvalidData);
    }
    if c.n_tiles != 0 && matches!(obu_type, Some(ObuType::SeqHdr | ObuType::Td)) {
        return Err(Rav2dError::InvalidData);
    }

    // skip OBUs not belonging to selected operating point
    if obu_type != Some(ObuType::SeqHdr)
        && obu_type != Some(ObuType::Td)
        && has_extension
        && c.operating_point_idc != 0
    {
        return Ok(total_consumed);
    }

    let ids = (tlayer_id as u8, mlayer_id as u8, xlayer_id as u8);
    if obu_type == Some(ObuType::Td) {
        c.delimiter()?;
        return Ok(total_consumed);
    }
    if c.first_in_tu && c.n_tiles == 0 {
        if c.skip_at_open(obu_type, ids, &mut gb)? {
            return Ok(total_consumed);
        }
    } else if matches!(c.entry, Entry::Open { .. }) && obu_type.is_some_and(ObuType::leading) {
        // A leading frame cannot share the OLK or an unfinished regular TU.
        return Err(Rav2dError::InvalidData);
    }
    if c.n_tiles != 0 && obu_type == Some(ObuType::Fgm) {
        return Err(Rav2dError::InvalidData);
    }

    // Stage this OBU's ID until validation succeeds. A leading prefix
    // cannot yet tell us whether the old layer set still counts.
    let mut layers = c.hls.coded_layers;
    if !global {
        layers.observe(tlayer_id as u8, mlayer_id as u8)?;
        if !c.first_in_tu
            && obu_type != Some(ObuType::SeqHdr)
            && let Some(seq) = &c.hls.seq_hdr
        {
            layers.activate(seq, false)?;
        }
    }

    match obu_type {
        Some(obu_type) if obu_type.picture() => {
            let seqhdr = c
                .hls
                .seq_hdr
                .as_ref()
                .ok_or(Rav2dError::InvalidData)?
                .clone();
            if c.first_in_tu {
                layers.activate(&seqhdr, obu_type == ObuType::ClosedLoopKf)?;
            }

            // AV2 §5.2.1: leading and regular SEF/TIP carry a frame
            // header and trailing bits without any tile-group prefix.
            let header_only = matches!(
                obu_type,
                ObuType::LeadingSef
                    | ObuType::Sef
                    | ObuType::LeadingTip
                    | ObuType::Tip
                    | ObuType::Bridge
            );
            let payload_start = (gb.pos() / 8) as usize;
            let first_tile = header_only || gb.get_bit() != 0;
            if first_tile != (c.n_tiles == 0) {
                return Err(Rav2dError::InvalidData);
            }
            let header_start = gb.pos();
            if first_tile {
                let available = c.order_context.map_or(u16::MAX, |ctx| ctx.valid_slots);
                let access = if let Some(view) = c.order_context.take() {
                    Some(HeaderAccess::Projected(view))
                } else if !obu_type.leading() && obu_type != ObuType::ClosedLoopKf {
                    c.open_key.map(|window| HeaderAccess::Open {
                        first: c.first_in_tu,
                        window,
                    })
                } else {
                    None
                };
                let hdr = parse_frame_hdr(
                    &seqhdr,
                    &c.refs,
                    &c.hls.multi_frame_hdr_seq_ids,
                    obu_type,
                    &mut gb,
                    (tlayer_id as u8, mlayer_id as u8, xlayer_id as u8),
                    access,
                )?;
                c.entry.check(&hdr, c.first_in_tu, available)?;
                c.frame_hdr = Some(Arc::new(hdr));
                c.tile.clear();
                c.n_tile_data = 0;
            } else {
                let original = c.tile_header.as_ref().ok_or(Rav2dError::InvalidData)?;
                let hdr = c.frame_hdr.as_ref().ok_or(Rav2dError::InvalidData)?;
                if original.kind != obu_type
                    || i32::from(hdr.tlayer_id) != tlayer_id
                    || i32::from(hdr.mlayer_id) != mlayer_id
                    || i32::from(hdr.xlayer_id) != xlayer_id
                {
                    return Err(Rav2dError::InvalidData);
                }
                // §5.19: a repeated header must be an exact bit copy. Do
                // not parse it again or lose the flags from previous groups.
                if gb.get_bit() != 0 {
                    let mut first = GetBits::new(&original.payload);
                    first.get_bit();
                    let mut bits = original.bits;
                    while bits != 0 {
                        let n = bits.min(32);
                        if gb.get_bits(n as i32) != first.get_bits(n as i32) || gb.has_error() {
                            return Err(Rav2dError::InvalidData);
                        }
                        bits -= n;
                    }
                }
            }
            if gb.has_error() {
                return Err(Rav2dError::InvalidData);
            }
            let header_end = gb.pos();

            let inactive = c.frame_hdr.as_ref().is_some_and(|hdr| hdr.bru_inactive());
            let strict_tail = inactive || obu_type == ObuType::Bridge;
            let header_only = header_only || inactive;
            if header_only {
                check_trailing_bits(&mut gb, c.strict_std_compliance || strict_tail)?;
                if strict_tail {
                    while !gb.pos().is_multiple_of(8) {
                        if gb.get_bit() != 0 || gb.has_error() {
                            return Err(Rav2dError::InvalidData);
                        }
                    }
                    if gb.remaining_slice().iter().any(|&byte| byte != 0) {
                        return Err(Rav2dError::InvalidData);
                    }
                }
            }

            if let Some(ref fh) = c.frame_hdr
                && c.frame_size_limit > 0
                && (fh.width as u64) * (fh.height as u64) > c.frame_size_limit as u64
            {
                c.frame_hdr = None;
                return Err(Rav2dError::FrameTooLarge);
            }

            if !header_only {
                let fh = c
                    .frame_hdr
                    .as_mut()
                    .and_then(Arc::get_mut)
                    .ok_or(Rav2dError::InvalidData)?;
                let mut tg = TileGroup {
                    data: Vec::new(),
                    start: 0,
                    end: 0,
                };
                parse_tile_hdr(fh, &mut tg, &mut gb);
                let count = i32::from(fh.tiling.t.cols) * i32::from(fh.tiling.t.rows);
                if tg.start > tg.end || tg.start != c.n_tiles || tg.end >= count {
                    return Err(Rav2dError::InvalidData);
                }
                if let Some(bru) = &mut fh.bru {
                    // §5.19.2. Flags precede alignment and are present once
                    // per tile in THIS group, even for a one-tile group.
                    for _ in tg.start..=tg.end {
                        bru.tile_active.push(count == 1 || gb.get_bit() != 0);
                    }
                    while !gb.pos().is_multiple_of(8) {
                        if gb.get_bit() != 0 || gb.has_error() {
                            return Err(Rav2dError::InvalidData);
                        }
                    }
                }
                gb.bytealign();
                if gb.has_error() {
                    return Err(Rav2dError::InvalidData);
                }
                tg.data = gb.remaining_slice().to_vec();
                c.n_tiles = tg.end + 1;
                if first_tile && c.n_tiles < count {
                    c.tile_header = Some(crate::internal::TileHeader {
                        kind: obu_type,
                        payload: body[payload_start..header_end.div_ceil(8) as usize].to_vec(),
                        bits: header_end - header_start,
                    });
                }
                c.tile.push(tg);
                c.n_tile_data += 1;
            }
        }

        _ => {
            let changed = c
                .hls
                .receive(obu_type, &mut gb, ids, c.strict_std_compliance)?;
            if changed {
                c.change_sequence();
            }
        }
    }

    // post-processing: check if frame is ready to submit
    if let (Some(seq), Some(fh)) = (&c.hls.seq_hdr, &c.frame_hdr) {
        let fh = fh.clone();
        // A derived SEF adopts the producer's M layer for output, but
        // §6.17.10.1 checks grain against the SEF OBU's own layer.
        let layers = (tlayer_id as u8, mlayer_id as u8, xlayer_id as u8);
        if fh.show_existing_frame != 0 {
            let idx = fh.existing_frame_idx as usize;
            if c.refs[idx].p.frame_hdr.is_none() {
                return Err(Rav2dError::InvalidData);
            }
            // dav2d obu.c: requires the referenced picture's pixel data
            // (`c->refs[idx].p.p.data[0]`) to be present before it can be queued.
            let ref_pic = match c.refs[idx].p.pic.as_ref() {
                Some(p) if p.has_data() => p.clone(),
                _ => return Err(Rav2dError::InvalidData),
            };
            let grain = c
                .hls
                .fgm
                .select(seq, &fh, layers, c.strict_std_compliance)?;
            crate::decode::output::redisplay(c, ref_pic, &fh, grain);
            c.hls.fgm.commit(fh.obu_type, c.strict_std_compliance);
            c.frame_hdr = None;
        } else {
            let total_tiles = fh.tiling.t.cols as i32 * fh.tiling.t.rows as i32;
            let frame_without_data =
                fh.tip.frame_mode == 2 || fh.bru_inactive() || fh.obu_type == Some(ObuType::Bridge);
            if c.n_tiles == total_tiles || frame_without_data {
                if !frame_without_data && c.n_tile_data == 0 {
                    return Err(Rav2dError::InvalidData);
                }
                let grain = c
                    .hls
                    .fgm
                    .select(seq, &fh, layers, c.strict_std_compliance)?;
                // Run the single-threaded frame decode. A decode failure aborts
                // parsing and surfaces to the caller, matching dav2d
                // (`if ((res = dav2d_submit_frame(c)) < 0) return res;`,
                // obu.c:2774).
                if c.run_decode
                    && crate::decode::submit_frame(c, c.n_tc.max(1) as i32, user_qm.cloned(), grain)
                        .is_err()
                {
                    if env_flag!("RAV2D_TRACE_ERR") {
                        eprintln!("TRACE_ERR: submit_frame failed");
                    }
                    return Err(Rav2dError::InvalidData);
                }
                if !c.run_decode {
                    c.entry.commit(&fh, c.first_in_tu);
                    c.first_in_tu = false;
                }
                c.hls.fgm.commit(fh.obu_type, c.strict_std_compliance);
                c.discard_tile_groups();
            }
        }
    }

    // Continuation headers must repeat the same layer IDs. Commit the
    // picture's ID only once its last tile has been accepted.
    if c.frame_hdr.is_none() {
        c.hls.coded_layers = layers;
    }
    Ok(total_consumed)
}

#[cfg(test)]
mod tests {
    use super::*;

    // avm counts GDF units and tile parity differently from dav2d; the
    // `unitsb` and `tiles` vectors first exposed both (zettel
    // rav2d-follows-avm-where-dav2d-differs).
    #[test]
    fn test_gdf_units_and_tile_mask_follow_avm() {
        let mut hdr = FrameHeader::default();
        hdr.width = 128;
        hdr.height = 64;
        hdr.sb128 = 0;
        hdr.tiling.t.cols = 1;
        hdr.tiling.t.rows = 1;
        hdr.tiling.t.col_start_sb[1] = 2;
        hdr.tiling.t.row_start_sb[1] = 1;
        // SB-sized units: two 64px units in a 128x64 frame, so the adaptive
        // bit is coded although max(w, h) is not above 128.
        hdr.gdf.b64size = 1;
        assert_eq!(gdf_unit_count(&hdr), 2);
        hdr.gdf.b64size = 2;
        assert_eq!(gdf_unit_count(&hdr), 1);

        // 2x2 tiles of one 64px superblock each in 128x128: the inner start 1
        // is odd. dav2d's 0..cols-1 loop sees only start 0 and misses it.
        hdr.height = 128;
        hdr.tiling.t.cols = 2;
        hdr.tiling.t.rows = 2;
        hdr.tiling.t.col_start_sb[1] = 1;
        hdr.tiling.t.col_start_sb[2] = 2;
        hdr.tiling.t.row_start_sb[1] = 1;
        hdr.tiling.t.row_start_sb[2] = 2;
        assert_eq!(tile_start_mask(&hdr) & 1, 1);
        // Units restart per tile: each tile holds one 128px unit.
        assert_eq!(gdf_unit_count(&hdr), 4);
    }

    #[test]
    fn test_tile_log2() {
        assert_eq!(tile_log2(64, 64), 0);
        assert_eq!(tile_log2(64, 128), 1);
        assert_eq!(tile_log2(64, 256), 2);
        assert_eq!(tile_log2(1, 4), 2);
    }

    fn bru_display_order(
        seq: &SequenceHeader,
        refs: &[RefState; NUM_REF_FRAMES],
        kind: ObuType,
        hdr: &FrameHeader,
        low: i32,
    ) -> Result<i32> {
        let order = display_order(seq, refs, kind, hdr, low, None)?;
        if hdr.bru.is_some() {
            check_bru_order(seq, refs, order, None)?;
        }
        Ok(order)
    }

    #[test]
    fn open_key_order_must_not_wrap_when_long_term_ids_are_enabled() {
        let mut seq = SequenceHeader {
            ref_frames: 2,
            order_hint_n_bits: 7,
            number_of_bits_for_lt_frame_id: 3,
            ..Default::default()
        };
        let mut refs = default_refs();
        let hdr = FrameHeader {
            show_immediate: 1,
            ..Default::default()
        };
        let mut anchor = hdr.clone();
        anchor.display_order_hint = 127;
        refs[0].p.frame_hdr = Some(Arc::new(anchor));
        assert!(matches!(
            display_order(&seq, &refs, ObuType::OpenLoopKf, &hdr, 0, None),
            Err(Rav2dError::InvalidData)
        ));
        assert_eq!(
            display_order(&seq, &refs, ObuType::TileGrp, &hdr, 0, None).unwrap(),
            128
        );
        seq.number_of_bits_for_lt_frame_id = 0;
        assert_eq!(
            display_order(&seq, &refs, ObuType::OpenLoopKf, &hdr, 0, None).unwrap(),
            128
        );
        assert!(display_order(&seq, &refs, ObuType::Ras, &hdr, 0, None).is_err());
        seq.number_of_bits_for_lt_frame_id = 3;
        Arc::make_mut(refs[0].p.frame_hdr.as_mut().unwrap()).display_order_hint = 63;
        assert_eq!(
            display_order(&seq, &refs, ObuType::OpenLoopKf, &hdr, 0, None).unwrap(),
            0
        );
    }

    #[test]
    fn bru_order_expands_at_half_range_and_obeys_the_display_limit() {
        let mut seq = SequenceHeader {
            ref_frames: 2,
            ..Default::default()
        };
        let mut refs = default_refs();
        let mut hdr = FrameHeader {
            show_immediate: 1,
            ..Default::default()
        };
        refs[0].p.frame_hdr = Some(Arc::new(hdr.clone()));
        for bits in 1..=16 {
            seq.order_hint_n_bits = bits;
            let period = 1 << bits;
            for (anchor, expected) in [
                (period / 2 - 1, 0),
                (period / 2, period),
                (period + period / 2, 2 * period),
            ] {
                Arc::make_mut(refs[0].p.frame_hdr.as_mut().unwrap()).display_order_hint = anchor;
                assert_eq!(
                    bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 0).unwrap(),
                    expected
                );
                assert_eq!(
                    bru_display_order(&seq, &refs, ObuType::ClosedLoopKf, &hdr, 0).unwrap(),
                    0
                );
            }
        }
        Arc::make_mut(refs[0].p.frame_hdr.as_mut().unwrap()).display_order_hint = (1 << 29) - 1;
        assert!(bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 0).is_err());
        hdr.bru = Some(FhBru {
            reference: 0,
            inactive: true,
            tile_active: vec![],
        });
        assert_eq!(
            bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 65535).unwrap(),
            (1 << 29) - 1
        );
    }

    #[test]
    fn projected_order_uses_eligible_showable_slots_before_refresh() {
        let seq = SequenceHeader {
            ref_frames: 6,
            order_hint_n_bits: 8,
            mlayer_dependency_present: true,
            tlayer_dependency_present: true,
            ..Default::default()
        };
        let mut refs = default_refs();
        // The only eligible anchor is implicit and outside the prediction
        // list. Other slots cover hidden, excluded T/M, stale and key alias.
        for (i, (m, t, show)) in [
            (0, 0, 1),
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 1),
            (0, 0, 1),
            (0, 0, 1),
        ]
        .into_iter()
        .enumerate()
        {
            refs[i].p.frame_hdr = Some(Arc::new(FrameHeader {
                mlayer_id: m,
                tlayer_id: t,
                frame_type: if i == 5 {
                    FrameType::Key
                } else {
                    FrameType::Inter
                },
                refresh_frame_flags: if i == 5 { 0b110000 } else { 1 << i },
                show_implicit: show,
                display_order_hint: if i == 0 { 384 } else { 896 },
                ..Default::default()
            }));
        }
        let hdr = FrameHeader {
            tlayer_id: 2,
            mlayer_id: 2,
            ..Default::default()
        };
        let view = OrderHintContext {
            valid_slots: 0b101111,
            embedded_layers: 0b101,
            temporal_layers: 0b101,
            restricted_references: 0,
        };
        let expand = |v| display_order(&seq, &refs, ObuType::TileGrp, &hdr, 0, Some(v)).unwrap();
        assert_eq!(expand(view), 512);
        assert_eq!(
            expand(OrderHintContext {
                temporal_layers: 0b111,
                ..view
            }),
            1024
        );
        assert_eq!(
            expand(OrderHintContext {
                embedded_layers: 0b111,
                ..view
            }),
            1024
        );
        assert_eq!(
            expand(OrderHintContext {
                valid_slots: 0b111111,
                ..view
            }),
            1024
        );
        assert_eq!(
            expand(OrderHintContext {
                valid_slots: 0b100010,
                ..view
            }),
            0
        );
        assert!(check_bru_order(&seq, &refs, 512, Some(view)).is_err());
        let restricted = FrameHeader {
            restricted_prediction_switch: true,
            ..hdr
        };
        assert_eq!(
            display_order(&seq, &refs, ObuType::Switch, &restricted, 3, Some(view)).unwrap(),
            3
        );
    }

    #[test]
    fn bru_future_slot_is_checked_even_if_it_cannot_anchor_the_wrap() {
        let mut seq = SequenceHeader {
            ref_frames: 2,
            order_hint_n_bits: 7,
            ..Default::default()
        };
        let mut refs = default_refs();
        let hdr = FrameHeader {
            bru: Some(FhBru {
                reference: 0,
                inactive: true,
                tile_active: vec![],
            }),
            show_immediate: 1,
            ..Default::default()
        };
        refs[0].p.frame_hdr = Some(Arc::new(hdr.clone()));
        Arc::make_mut(refs[0].p.frame_hdr.as_mut().unwrap()).display_order_hint = 1;
        for (m, t, immediate, implicit, accepted) in [
            (0, 0, 0, 0, false),
            (1, 0, 1, 0, false),
            (0, 1, 0, 1, false),
            (0, 0, 1, 0, true),
            (0, 0, 0, 1, true),
        ] {
            refs[1].p.frame_hdr = Some(Arc::new(FrameHeader {
                mlayer_id: m,
                tlayer_id: t,
                display_order_hint: 127,
                show_immediate: immediate,
                show_implicit: implicit,
                ..Default::default()
            }));
            let order = bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 1);
            if accepted {
                assert_eq!(order.unwrap(), 129);
            } else {
                assert!(order.is_err());
            }
        }
        refs[1].p.frame_hdr = None;
        assert_eq!(
            bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 1).unwrap(),
            1
        );
        seq.tlayer_dependency_present = true;
        seq.tlayer_dependencies[0][0] = 1;
        assert_eq!(
            bru_display_order(&seq, &refs, ObuType::TileGrp, &hdr, 1).unwrap(),
            1
        );
    }

    #[test]
    fn bru_checks_the_final_reference_list_before_inheriting_quantizers() {
        let seq = SequenceHeader {
            ref_frames: 3,
            order_hint_n_bits: 7,
            ..Default::default()
        };
        let mut refs: [RefState; NUM_REF_FRAMES] = Default::default();
        let src = FrameHeader {
            width: 96,
            height: 80,
            quant: FhQuant {
                yac: 171,
                uac_delta: -8,
                vac_delta: 7,
                ..Default::default()
            },
            ..Default::default()
        };
        for slot in &mut refs[..3] {
            slot.p.frame_hdr = Some(Arc::new(src.clone()));
        }
        let mut hdr = FrameHeader {
            show_immediate: 1,
            refresh_frame_flags: 2,
            n_ref_frames: 1,
            refidx: [1, 0, 2, 0, 0, 0, 0],
            quant: FhQuant::default(),
            ..src
        };
        let mut bit = GetBits::new(&[0x80]);
        parse_bru(&mut hdr, &seq, &refs, &mut bit).unwrap();
        assert_eq!(bit.pos(), 1);
        assert_eq!(hdr.bru.as_ref().unwrap().reference, 0);
        assert_eq!(
            (hdr.quant.yac, hdr.quant.uac_delta, hdr.quant.vac_delta),
            (171, -8, 7)
        );
        hdr.n_ref_frames = 3;
        // Out of range and missing refresh, respectively.
        for byte in [0xe0, 0x60] {
            assert!(parse_bru(&mut hdr, &seq, &refs, &mut GetBits::new(&[byte])).is_err());
        }
        refs[2].p.frame_hdr = refs[1].p.frame_hdr.clone();
        assert!(parse_bru(&mut hdr, &seq, &refs, &mut GetBits::new(&[0x20])).is_err());
    }

    #[test]
    fn test_check_trailing_bits_non_strict() {
        let data = [0x80]; // trailing 1 bit
        let mut gb = GetBits::new(&data);
        assert!(check_trailing_bits(&mut gb, false).is_ok());
    }

    #[test]
    fn test_parse_seg_info_empty() {
        let data = [0x00, 0x00]; // all zeros = no segments enabled
        let mut gb = GetBits::new(&data);
        let mut seg = SegmentationDataSet::default();
        parse_seg_info(&mut seg, &mut gb, 2);
        assert_eq!(seg.delta_q_mask, 0);
    }

    #[test]
    fn test_rescale_matrix_identity() {
        let sm = [0, 0, 0x10000, 0, 0, 0x10000];
        let mut dm = [0i32; 6];
        rescale_matrix(&mut dm, &sm, 1, 1);
        assert_eq!(dm[0], 0);
        assert_eq!(dm[1], 0);
    }

    #[test]
    fn test_rescale_matrix_scale2x() {
        let sm = [0x2000, 0x1000, 0x10000, 0, 0, 0x10000];
        let mut dm = [0i32; 6];
        rescale_matrix(&mut dm, &sm, 1, 2);
        assert!(dm[0].abs() > sm[0].abs());
    }

    #[test]
    fn test_rescale_matrix_clamp() {
        let sm = [0x400000, 0x400000, 0x10000, 0, 0, 0x10000];
        let mut dm = [0i32; 6];
        rescale_matrix(&mut dm, &sm, 1, 100);
        assert!(dm[0] <= 0x7ffe000);
        assert!(dm[1] <= 0x7ffe000);
    }

    #[test]
    fn test_layouts_table() {
        assert_eq!(LAYOUTS[0], PixelLayout::I420);
        assert_eq!(LAYOUTS[1], PixelLayout::I400);
        assert_eq!(LAYOUTS[2], PixelLayout::I444);
        assert_eq!(LAYOUTS[3], PixelLayout::I422);
    }

    #[test]
    fn test_parse_tile_info_frmhdr_inter_no_tiling() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Inter;
        hdr.width = 1920;
        hdr.height = 1080;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.sb128 = 1;
        seqhdr.level = 8;
        // tiling.present = Off => reuse_allowed stays false, falls to parse_tile_info
        let data = [0xFF; 32];
        let mut gb = GetBits::new(&data);
        parse_tile_info_frmhdr(&mut hdr, &seqhdr, &mut gb);
        assert_eq!(hdr.sb128, 1);
        assert!(hdr.tiling.t.cols >= 1);
        assert!(hdr.tiling.t.rows >= 1);
    }

    #[test]
    fn test_parse_tile_info_frmhdr_key_sb128_downgrade() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Key;
        hdr.width = 256;
        hdr.height = 256;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.sb128 = 2;
        seqhdr.max_width = 256;
        seqhdr.max_height = 256;
        seqhdr.level = 4;
        // key frame with sb128=2 => hdr.sb128 = 1 (!!2), sbmul=2
        let data = [0xFF; 32];
        let mut gb = GetBits::new(&data);
        parse_tile_info_frmhdr(&mut hdr, &seqhdr, &mut gb);
        assert_eq!(hdr.sb128, 1);
    }

    #[test]
    fn test_parse_tile_info_frmhdr_inter_inherits_sb128() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Inter;
        hdr.width = 512;
        hdr.height = 512;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.sb128 = 0;
        seqhdr.level = 4;
        // uniform=1 bit, then all zeros for log2_cols/rows
        let data = [
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let mut gb = GetBits::new(&data);
        parse_tile_info_frmhdr(&mut hdr, &seqhdr, &mut gb);
        assert_eq!(hdr.sb128, 0);
    }

    #[test]
    fn test_parse_tile_info_frmhdr_key_sb128_zero() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Key;
        hdr.width = 128;
        hdr.height = 128;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.sb128 = 0;
        seqhdr.level = 4;
        // uniform=1 bit, then zeros
        let data = [
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let mut gb = GetBits::new(&data);
        parse_tile_info_frmhdr(&mut hdr, &seqhdr, &mut gb);
        assert_eq!(hdr.sb128, 0); // !!0 = 0
        assert!(hdr.tiling.t.cols >= 1);
    }

    #[test]
    fn uniform_tiles_include_partial_superblocks_and_use_frame_coordinates() {
        let mut starts = [0u16; MAX_TILE_COLS + 1];
        for (pixels, log2, frame, seq, expected) in [
            (32, 0, 0, 0, &[0, 1][..]),
            (96, 1, 0, 0, &[0, 1, 2]),
            (120, 1, 0, 0, &[0, 1, 2]),
            (288, 1, 0, 0, &[0, 2, 5]),
            (352, 1, 0, 0, &[0, 3, 6]),
            (640, 2, 1, 2, &[0, 2, 4, 5]),
            (256, 1, 1, 2, &[0, 2]),
        ] {
            let (count, bits) = uniform_axis(&mut starts, log2, pixels, frame, seq);
            assert_eq!(usize::from(count) + 1, expected.len());
            assert_eq!(bits as i32, tile_log2(1, i32::from(count)));
            assert_eq!(&starts[..expected.len()], expected);
        }
    }

    #[test]
    fn reused_uniform_tiles_recompute_current_starts_and_consume_only_eligible_flags() {
        let mut seq = SequenceHeader::default();
        seq.max_width = 768;
        seq.max_height = 128;
        seq.tiling.present = AdaptiveBoolean::Adaptive;
        let grid = &mut seq.tiling.t;
        grid.uniform = true;
        grid.cols = 2;
        grid.log2_cols = 1;
        grid.rows = 1;
        grid.col_start_sb[..3].copy_from_slice(&[0, 6, 12]);
        grid.row_start_sb[..2].copy_from_slice(&[0, 2]);
        for (width, coded, expected_bits, expected) in [
            (512, 0x80, 1, &[0u16, 4, 8][..]), // reuse
            (96, 0x80, 1, &[0, 1, 2]),
            (512, 0x40, 4, &[0, 8]), // override with one uniform tile
            (64, 0x80, 2, &[0, 1]),  // ineligible, no reuse flag
        ] {
            let mut frame = FrameHeader::default();
            frame.width = width;
            frame.height = 128;
            let data = [coded];
            let mut gb = GetBits::new(&data);
            parse_tile_info_frmhdr(&mut frame, &seq, &mut gb);
            assert_eq!(gb.pos(), expected_bits);
            assert_eq!(&frame.tiling.t.col_start_sb[..expected.len()], expected);
            assert_eq!(usize::from(frame.tiling.t.cols) + 1, expected.len());
        }
    }

    #[test]
    fn test_parse_tile_info_frmhdr_reuse_uniform() {
        let mut seqhdr = SequenceHeader::default();
        seqhdr.sb128 = 1;
        seqhdr.max_width = 512;
        seqhdr.max_height = 512;
        seqhdr.level = 4;
        seqhdr.tiling.present = AdaptiveBoolean::On;
        seqhdr.tiling.t.uniform = true;
        seqhdr.tiling.t.cols = 2;
        seqhdr.tiling.t.rows = 2;
        seqhdr.tiling.t.log2_cols = 1;
        seqhdr.tiling.t.log2_rows = 1;
        seqhdr.tiling.t.col_start_sb[0] = 0;
        seqhdr.tiling.t.col_start_sb[1] = 2;
        seqhdr.tiling.t.col_start_sb[2] = 4;
        seqhdr.tiling.t.row_start_sb[0] = 0;
        seqhdr.tiling.t.row_start_sb[1] = 2;
        seqhdr.tiling.t.row_start_sb[2] = 4;

        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Inter;
        hdr.width = 512;
        hdr.height = 512;

        let data = [0x00; 32];
        let mut gb = GetBits::new(&data);
        parse_tile_info_frmhdr(&mut hdr, &seqhdr, &mut gb);
        // inter => sb128 inherits from seqhdr (1)
        assert_eq!(hdr.sb128, 1);
        // reuse check: uniform, tile_w * (cols-1) < sbw and tile_h * (rows-1) < sbh
        // sbw = (512+127)>>7 = 4, tile_w = (4+1)>>1 = 2, 2*(2-1) = 2 < 4 => reuse_allowed
        // present=On => reuse happens, sb128 match => sbmul=1
        assert_eq!(hdr.tiling.t.cols, 2);
        assert_eq!(hdr.tiling.t.rows, 2);
        assert_eq!(hdr.tiling.t.col_start_sb[0], 0);
        assert_eq!(hdr.tiling.t.col_start_sb[1], 2);
    }

    #[test]
    fn test_parse_fgd_i400_no_points() {
        // I400: no chroma_scaling bit, 4 bits num_points=0, then scaling/ar fields
        // num_points[0]=0 => skip points loop
        // scaling_shift(2), ar_coeff_lag(2)=0, ar_coeff_shift(2), grain_scale_shift(2)
        // overlap(1), clip_to_restricted(1)=0, block_size(1)
        let data = [0x00; 16];
        let mut gb = GetBits::new(&data);
        let fgd = parse_film_grain_data(&mut gb, PixelLayout::I400).unwrap();
        assert_eq!(fgd.num_points[0], 0);
        assert!(!fgd.chroma_scaling_from_luma);
        assert_eq!(fgd.scaling_shift, 8);
        assert_eq!(fgd.ar_coeff_lag, 0);
    }

    #[test]
    fn test_parse_fgd_i420_chroma_scaling_from_luma() {
        // chroma_scaling_from_luma=1, num_points[0]=0
        // then ar fields for pl=0 (skipped since num_points=0 and pl==0)
        let data = [0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        let fgd = parse_film_grain_data(&mut gb, PixelLayout::I420).unwrap();
        assert!(fgd.chroma_scaling_from_luma);
        assert_eq!(fgd.num_points[0], 0);
    }

    #[test]
    fn test_parse_fgd_i420_with_points() {
        // chroma_scaling_from_luma=0 => num_pl=3
        // num_points[0]=1 (4 bits: 0001)
        // index_bits=1+0=1 (3 bits: 000), scaling_bits=5+0=5 (2 bits: 00)
        // point[0]: base=0 (1 bit: 0), scaling=0 (5 bits: 00000)
        // num_points[1]=0, num_points[2]=0
        // (I420 check: both 0 => ok)
        // scaling_shift, ar_coeff_lag=0, ...
        // Bit layout: 0 | 0001 | 000 | 00 | 0 | 00000 | 0000 | 0000 | ...
        //           = 0_0001_000_00_0_00000_0000_0000...
        //           = 0000 1000 0000 0000 0000 0000...
        let data = [
            0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let mut gb = GetBits::new(&data);
        let fgd = parse_film_grain_data(&mut gb, PixelLayout::I420).unwrap();
        assert!(!fgd.chroma_scaling_from_luma);
        assert_eq!(fgd.num_points[0], 1);
        assert_eq!(fgd.num_points[1], 0);
        assert_eq!(fgd.num_points[2], 0);
        assert_eq!(fgd.points[0][0][0], 0);
    }

    #[test]
    fn test_parse_fgd_too_many_points() {
        // chroma_scaling_from_luma=0 (1 bit), num_points[0]=15 (4 bits: 1111)
        // 0_1111_000 = 0x78
        let data = [0x78, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        assert!(parse_film_grain_data(&mut gb, PixelLayout::I420).is_err());
    }

    #[test]
    fn test_parse_fgd_i444_no_chroma_check() {
        // I444 doesn't have the I420 num_points consistency check
        // chroma_scaling_from_luma=0 => num_pl=3
        // all num_points=0
        let data = [0x00; 16];
        let mut gb = GetBits::new(&data);
        let fgd = parse_film_grain_data(&mut gb, PixelLayout::I444).unwrap();
        assert!(!fgd.chroma_scaling_from_luma);
        assert_eq!(fgd.num_points[0], 0);
    }

    fn make_ref_hdr(
        frame_offset: u8,
        frame_type: FrameType,
        w: i32,
        h: i32,
        qidx: u16,
    ) -> FrameHeader {
        let mut fh = FrameHeader::default();
        fh.frame_offset = u16::from(frame_offset);
        fh.display_order_hint = i32::from(frame_offset);
        fh.frame_type = frame_type;
        fh.width = w;
        fh.height = h;
        fh.quant.yac = qidx;
        fh
    }

    fn make_refs_with(hdrs: &[(usize, FrameHeader)]) -> [RefState; crate::headers::NUM_REF_FRAMES] {
        let mut refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
        for (idx, fh) in hdrs {
            refs[*idx].p.frame_hdr = Some(Arc::new(fh.clone()));
        }
        refs
    }

    #[test]
    fn ccso_coefficients_and_block_flags_have_distinct_reuse_rules() {
        let mut reference = FrameHeader {
            width: 80,
            height: 48,
            ..Default::default()
        };
        reference.ccso.p[0].enabled = 1;
        reference.ccso.b64size = 4;
        let mut current = reference.clone();
        current.width = 160;
        current.height = 96;
        current.ccso.p[0].reuse = 1;
        assert!(ccso_reference_valid(&current, &reference, 0));
        assert!(!ccso_reference_valid(&current, &reference, 1));
        current.ccso.p[0].sb_reuse = 1;
        assert!(!ccso_reference_valid(&current, &reference, 0));
        current.width = 76;
        current.height = 44;
        assert!(ccso_reference_valid(&current, &reference, 0));
        current.ccso.p[0].reuse = 0;
        reference.ccso.b64size = 2;
        assert!(!ccso_reference_valid(&current, &reference, 0));
        current.ccso.b64size = 2;
        assert!(!ccso_reference_valid(&current, &reference, 0));
    }

    #[test]
    fn test_read_frame_size_no_override() {
        let mut hdr = FrameHeader::default();
        hdr.frame_size_override = 0;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.max_width = 1920;
        seqhdr.max_height = 1080;
        let refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
        let data = [0x00; 4];
        let mut gb = GetBits::new(&data);
        read_frame_size(&mut hdr, &seqhdr, &refs, &mut gb).unwrap();
        assert_eq!(hdr.width, 1920);
        assert_eq!(hdr.height, 1080);
    }

    #[test]
    fn test_read_frame_size_override_intra() {
        let mut hdr = FrameHeader::default();
        hdr.frame_size_override = 1;
        hdr.frame_type = FrameType::Key;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.width_n_bits = 11;
        seqhdr.height_n_bits = 11;
        // encode width=640 (639 in 11 bits) and height=480 (479 in 11 bits)
        // 639 = 0b01001111111, 479 = 0b00111011111
        // combined: 01001111111_00111011111_...
        let bits: u32 = (639 << 21) | (479 << 10);
        let data = bits.to_be_bytes();
        let mut gb = GetBits::new(&data);
        let refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
        read_frame_size(&mut hdr, &seqhdr, &refs, &mut gb).unwrap();
        assert_eq!(hdr.width, 640);
        assert_eq!(hdr.height, 480);
    }

    #[test]
    fn test_read_frame_size_override_inter_ref_match() {
        let mut hdr = FrameHeader::default();
        hdr.frame_size_override = 1;
        hdr.frame_type = FrameType::Inter;
        hdr.n_ref_frames = 2;
        hdr.refidx[0] = 3;
        hdr.refidx[1] = 5;
        let ref_fh = make_ref_hdr(1, FrameType::Inter, 800, 600, 100);
        let refs = make_refs_with(&[(3, ref_fh.clone())]);
        // first bit=0 (skip ref 0), second bit=1 (use ref 1)... but refidx[0]=3
        // Actually: bit0=1 means use refidx[0]=3
        let data = [0x80, 0x00, 0x00, 0x00]; // first bit = 1
        let mut gb = GetBits::new(&data);
        read_frame_size(&mut hdr, &SequenceHeader::default(), &refs, &mut gb).unwrap();
        assert_eq!(hdr.width, 800);
        assert_eq!(hdr.height, 600);
    }

    #[test]
    fn test_read_frame_size_override_inter_missing_ref() {
        let mut hdr = FrameHeader::default();
        hdr.frame_size_override = 1;
        hdr.frame_type = FrameType::Inter;
        hdr.n_ref_frames = 1;
        hdr.refidx[0] = 0;
        let refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
        let data = [0x80, 0x00, 0x00, 0x00]; // bit=1 → try ref 0, but no frame_hdr
        let mut gb = GetBits::new(&data);
        assert!(read_frame_size(&mut hdr, &SequenceHeader::default(), &refs, &mut gb).is_err());
    }

    #[test]
    fn test_get_ref_frames_basic() {
        let mut hdr = FrameHeader::default();
        hdr.frame_offset = 4;
        hdr.display_order_hint = 4;
        hdr.width = 320;
        hdr.height = 240;
        hdr.n_ref_frames = 7;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.order_hint_n_bits = 8;
        let refs = make_refs_with(&[
            (0, make_ref_hdr(2, FrameType::Inter, 320, 240, 50)),
            (1, make_ref_hdr(3, FrameType::Inter, 320, 240, 50)),
            (2, make_ref_hdr(1, FrameType::Inter, 320, 240, 50)),
        ]);
        let n = get_ref_frames(&mut hdr, &seqhdr, &refs, false, u16::MAX);
        assert!(n >= 1);
        assert!(n <= 7);
    }

    #[test]
    fn open_key_ranking_distinguishes_imports_and_refreshes() {
        let mut hdr = make_ref_hdr(4, FrameType::Inter, 320, 240, 50);
        let mut seq = SequenceHeader::default();
        seq.ref_frames = 4;
        seq.order_hint_n_bits = 8;
        let mut imported = make_ref_hdr(3, FrameType::Key, 320, 240, 50);
        imported.ltr_id = 126;
        let mut other = make_ref_hdr(5, FrameType::Key, 320, 240, 50);
        other.ltr_id = 1;
        let refs = make_refs_with(&[
            (0, imported),
            (1, other),
            (2, make_ref_hdr(2, FrameType::Inter, 320, 240, 50)),
        ]);
        let window = crate::internal::OpenKey {
            limit: 3,
            long_term_ids: 1 << 126,
            refreshed: 1 << 2,
        };
        assert_eq!(window.survivors(&refs), 0b101);
        for known_size in [false, true] {
            assert_eq!(
                get_ref_frames(&mut hdr, &seq, &refs, known_size, window.refreshed),
                1
            );
            assert_eq!(hdr.refidx[0], 2);
            assert_eq!(
                get_ref_frames(&mut hdr, &seq, &refs, known_size, window.survivors(&refs)),
                2
            );
            assert!(matches!(hdr.refidx[..2], [0, 2] | [2, 0]));
        }
    }

    fn rank_embedded_references(hint: u8, pictures: [(u8, u8, u16); 8], expected: [i8; 7]) {
        let seq = SequenceHeader {
            max_mlayer_id: 1,
            ..Default::default()
        };
        let mut hdr = make_ref_hdr(hint, FrameType::Inter, 96, 96, 210);
        hdr.mlayer_id = 1;
        let mut refs: [RefState; NUM_REF_FRAMES] = Default::default();
        for (slot, (layer, order, q)) in refs.iter_mut().zip(pictures) {
            let mut source = make_ref_hdr(order, FrameType::Inter, 96, 96, q);
            source.mlayer_id = layer;
            slot.p.frame_hdr = Some(Arc::new(source));
        }
        for known_size in [false, true] {
            let count = get_ref_frames(&mut hdr, &seq, &refs, known_size, u16::MAX);
            assert_eq!(count as usize, REFS_PER_FRAME);
            assert_eq!(hdr.refidx, expected);
        }
    }

    #[test]
    fn implicit_reference_removal_precedes_ranking() {
        // mt-reference-tie.obu, M1 at hint 3. Slots 1 and 5 tie for
        // furthest future. Slot 1 is visited first despite its worse score.
        let orders = [3, 8, 4, 2, 1, 8, 4, 2];
        let refs = std::array::from_fn(|i| (u8::from(i >= 5), orders[i], 210));
        rank_embedded_references(3, refs, [0, 6, 7, 2, 3, 4, 5]);
    }

    #[test]
    fn implicit_reference_removal_can_have_no_candidate() {
        // Only the co-located M0 picture meets qThresh. §7.7 returns -1,
        // so ranking alone decides which seven references to use.
        let mut refs = std::array::from_fn(|i| (1, 8 - i as u8, 60));
        refs[0] = (0, 8, 110);
        rank_embedded_references(8, refs, [1, 2, 3, 0, 4, 5, 6]);
    }

    #[test]
    fn test_get_ref_frames_layer_dep_filter() {
        let mut hdr = FrameHeader::default();
        hdr.frame_offset = 4;
        hdr.display_order_hint = 4;
        hdr.tlayer_id = 1;
        hdr.width = 320;
        hdr.height = 240;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.order_hint_n_bits = 8;
        seqhdr.tlayer_dependency_present = true;
        seqhdr.tlayer_dependencies[0][1] = 0b01; // layer 1 depends on layer 0 only
        let refs = make_refs_with(&[
            (0, {
                let mut fh = make_ref_hdr(2, FrameType::Inter, 320, 240, 50);
                fh.tlayer_id = 0;
                fh
            }),
            (1, {
                let mut fh = make_ref_hdr(3, FrameType::Inter, 320, 240, 50);
                fh.tlayer_id = 1;
                fh
            }),
        ]);
        let n = get_ref_frames(&mut hdr, &seqhdr, &refs, false, u16::MAX);
        // ref 1 (tlayer=1) should be filtered out since dep mask only allows layer 0
        assert_eq!(n, 1);
        assert_eq!(hdr.refidx[0], 0);
    }

    #[test]
    fn tip_mean_keeps_signed_ac_deltas_before_sequence_offsets() {
        let a = FhQuant {
            yac: 302,
            uac_delta: -64,
            vac_delta: -1,
            ..Default::default()
        };
        let b = FhQuant {
            yac: 303,
            uac_delta: -63,
            vac_delta: 0,
            ..Default::default()
        };
        let q = tip_quantization(&a, &b);
        assert_eq!((q.yac, q.uac_delta, q.vac_delta), (303, -63, 0));
        let seq = SequenceHeader {
            base_uvac_dq: -23,
            ..Default::default()
        };
        assert_eq!(q.effective_deltas(&seq), [0, 0, -86, 0, -23]);
    }

    #[test]
    fn test_find_tip_ref_frames_single_ref() {
        let mut hdr = FrameHeader::default();
        hdr.n_ref_frames = 1;
        hdr.tip.r#ref = [-1, -1];
        let refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
        find_motion_field_refs(&mut hdr, &refs).unwrap();
        assert_eq!(hdr.tip.r#ref[0], 0);
        assert_eq!(hdr.tip.r#ref[1], 0);
    }

    #[test]
    fn test_motion_field_order_and_tip_pair() {
        let mut hdr = FrameHeader::default();
        hdr.frame_offset = 2;
        hdr.display_order_hint = 2;
        hdr.n_ref_frames = 3;
        hdr.refidx[..3].copy_from_slice(&[0, 1, 2]);
        hdr.tip.frame_mode = 2;
        let references = |hints: [i32; 3]| {
            let mut refs: [RefState; crate::headers::NUM_REF_FRAMES] = Default::default();
            for (slot, hint) in refs.iter_mut().zip(hints) {
                let mut reference = make_ref_hdr(hint as u8, FrameType::Inter, 320, 240, 50);
                reference.display_order_hint = hint;
                slot.p.frame_hdr = Some(Arc::new(reference));
            }
            refs
        };
        for (hints, order, pair) in [
            ([0, 4, 1], [0, 2, 1], [2, 1]),     // strict past and future
            ([2, 1, 0], [2, 1, 0], [1, 2]),     // coincident, two past
            ([1, 2, 3], [0, 1, 2], [0, 1]),     // coincident, both sides
            ([1, 1, 0], [2, 1, 0], [0, 1]),     // swapping reverses a tie
            ([-38, -82, 2], [1, 0, 2], [0, 1]), // distances -40, -84, 0
        ] {
            find_motion_field_refs(&mut hdr, &references(hints)).unwrap();
            assert_eq!(hdr.motion_field_order[..3], order);
            assert_eq!(hdr.tip.r#ref, pair);
        }
        // All three past pictures are at least 127 steps away. The nearest
        // two must still be chosen in descending display order.
        hdr.display_order_hint = 381;
        find_motion_field_refs(&mut hdr, &references([254, 0, 127])).unwrap();
        assert_eq!(hdr.motion_field_order[..3], [1, 2, 0]);
        assert_eq!(hdr.tip.r#ref, [0, 2]);
        hdr.display_order_hint = 2;
        let refs = references([2, 2, 1]);
        assert!(matches!(
            find_motion_field_refs(&mut hdr, &refs),
            Err(Rav2dError::InvalidData)
        ));
        hdr.tip.frame_mode = 0;
        find_motion_field_refs(&mut hdr, &refs).unwrap();
        assert_eq!(hdr.tip.r#ref, [0, 0]);
    }

    #[test]
    fn restricted_list_positions_cannot_supply_a_future_or_an_entropy_source() {
        let refs = make_refs_with(&[
            (0, make_ref_hdr(1, FrameType::Switch, 64, 64, 80)),
            (1, make_ref_hdr(0, FrameType::Inter, 64, 64, 90)),
            (2, make_ref_hdr(4, FrameType::Inter, 64, 64, 70)),
        ]);
        let mut hdr = make_ref_hdr(2, FrameType::Inter, 64, 64, 70);
        hdr.n_ref_frames = 3;
        hdr.refidx[..3].copy_from_slice(&[2, 0, 1]);
        hdr.restricted_references = 1;
        hdr.tip.frame_mode = 2;
        find_motion_field_refs(&mut hdr, &refs).unwrap();
        assert_eq!(hdr.switch_references, 1 << 1);
        assert_eq!(hdr.motion_field_order[..3], [2, 1, 0]);
        assert_eq!(hdr.tip.r#ref, [1, 2]);
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [2, PRIMARY_REF_NONE]);

        // A single past picture and a restricted source cannot form a pair.
        hdr.n_ref_frames = 2;
        assert!(matches!(
            find_motion_field_refs(&mut hdr, &refs),
            Err(Rav2dError::InvalidData)
        ));
        hdr.restricted_references = 0;
        find_motion_field_refs(&mut hdr, &refs).unwrap();
        assert_eq!(hdr.tip.r#ref, [1, 0]);
    }

    #[test]
    fn test_derive_pri_sec_ref_no_valid_refs() {
        let mut hdr = FrameHeader::default();
        hdr.n_ref_frames = 2;
        hdr.refidx[0] = 0;
        hdr.refidx[1] = 1;
        // all refs are key frames → filtered out
        let refs = make_refs_with(&[
            (0, make_ref_hdr(1, FrameType::Key, 320, 240, 50)),
            (1, make_ref_hdr(2, FrameType::Key, 320, 240, 50)),
        ]);
        let result = derive_pri_sec_ref(&hdr, &refs, None);
        assert_eq!(result[0], PRIMARY_REF_NONE);
    }

    #[test]
    fn test_derive_pri_sec_ref_inter_refs() {
        let mut hdr = FrameHeader::default();
        hdr.frame_offset = 4;
        hdr.display_order_hint = 4;
        hdr.quant.yac = 100;
        hdr.n_ref_frames = 3;
        hdr.refidx[0] = 0;
        hdr.refidx[1] = 1;
        hdr.refidx[2] = 2;
        let mut seqhdr = SequenceHeader::default();
        seqhdr.order_hint_n_bits = 8;
        let refs = make_refs_with(&[
            (0, make_ref_hdr(2, FrameType::Inter, 320, 240, 95)),
            (1, make_ref_hdr(3, FrameType::Inter, 320, 240, 200)),
            (2, make_ref_hdr(1, FrameType::Inter, 320, 240, 98)),
        ]);
        let result = derive_pri_sec_ref(&hdr, &refs, None);
        // ref 2 (qidx=98, qdiff=2) is closest in quality, should be primary
        assert_eq!(result[0], 2);
    }

    #[test]
    fn implicit_cdf_sources_exclude_aliases_but_keep_distinct_coincident_layers() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Inter;
        hdr.n_ref_frames = 3;
        hdr.quant.yac = 100;
        hdr.refidx[..3].copy_from_slice(&[2, 3, 4]);
        let mut refs = make_refs_with(&[
            (0, make_ref_hdr(1, FrameType::Inter, 64, 64, 100)),
            (3, make_ref_hdr(1, FrameType::Inter, 64, 64, 101)),
            (4, make_ref_hdr(1, FrameType::Inter, 64, 64, 101)),
        ]);
        refs[2].p.frame_hdr = refs[0].p.frame_hdr.clone();
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [1, 2]);
        let view = OrderHintContext {
            valid_slots: 0b11100,
            temporal_layers: 1,
            embedded_layers: 1,
            restricted_references: 0,
        };
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, Some(view)), [0, 1]);
        hdr.primary_ref_signaled = 1;
        hdr.primary_ref_frame = 0;
        select_primary_refs(&mut hdr, &refs, None);
        assert_eq!([hdr.primary_ref_frame, hdr.secondary_ref_frame], [0, 2]);
    }

    #[test]
    fn implicit_cdf_order_accounts_for_area_and_breaks_ties_by_display_order() {
        let mut hdr = FrameHeader::default();
        hdr.frame_type = FrameType::Inter;
        hdr.n_ref_frames = 4;
        hdr.display_order_hint = 10;
        hdr.refidx[..4].copy_from_slice(&[0, 1, 2, 3]);
        let refs = make_refs_with(&[
            (0, make_ref_hdr(9, FrameType::Inter, 64, 64, 100)),
            (1, make_ref_hdr(6, FrameType::Inter, 128, 128, 100)),
            (2, make_ref_hdr(14, FrameType::Inter, 128, 128, 100)),
            (3, make_ref_hdr(10, FrameType::Switch, 128, 128, 0)),
        ]);
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [2, 1]);
        // A later inter frame can see a mixture of previously restricted
        // and unrestricted slots. The switch itself never imports a CDF.
        hdr.restricted_references = 1 << 2;
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [1, 0]);
        hdr.restricted_references = 0b111;
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [PRIMARY_REF_NONE; 2]);
        hdr.restricted_references = 0;
        hdr.frame_type = FrameType::Switch;
        assert_eq!(derive_pri_sec_ref(&hdr, &refs, None), [PRIMARY_REF_NONE; 2]);
    }

    #[test]
    fn test_parse_ci_hdr_minimal() {
        // scan_type=1 (progressive), all flags=0, reserved=0
        // 01_0_0_0_0_0_0 = 0b01000000 = 0x40
        let data = [0x40, 0x00, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        let mut ci = ContentInterpretation::default();
        parse_ci_hdr(&mut ci, &mut gb).unwrap();
        assert_eq!(ci.scan_type, ScanType::Progressive);
        assert!(!ci.color_description_present);
        assert!(!ci.timing_info_present);
        assert_eq!(ci.color.pri, ColorPrimaries::Unknown);
    }

    #[test]
    fn test_parse_ci_hdr_bt709sdr() {
        // scan_type=1, color_desc_present=1, rest flags=0, reserved=0
        // 01_1_0_0_0_0_0 = 0b01100000 = 0x60
        // color.type = golomb(2) for BT709SDR (=1)
        // golomb(2): for value 1, unary = 0b0, then 2 bits = 01 → "0 01"
        // But get_golomb encodes as: prefix 0s + 1 + k bits
        // For k=2, value=1: bits = 1_01 (prefix length 0 since 1 < 4)
        // Actually let me check: golomb coding with k=2
        // value 1: quotient=0, remainder=1 → unary: 1 (for q=0), k bits: 01
        // So bits: 1_01 = 0b101
        // Then color.range = 1 bit
        // Full: 0110_0000 | 101_r_0000
        // Byte 0: 0110_0000 = 0x60
        // golomb(2) for val 1: prefix 0 (stop), remainder 01 → "0_01"
        // then range=0
        // Byte 1: 001_0_0000 = 0x20
        let data = [0x60, 0x20, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        let mut ci = ContentInterpretation::default();
        parse_ci_hdr(&mut ci, &mut gb).unwrap();
        assert_eq!(ci.scan_type, ScanType::Progressive);
        assert!(ci.color_description_present);
        assert_eq!(ci.color.desc_type, ColorDescription::Bt709Sdr);
        assert_eq!(ci.color.pri, ColorPrimaries::Bt709);
        assert_eq!(ci.color.trc, TransferCharacteristics::Bt709);
        assert_eq!(ci.color.mtrx, MatrixCoefficients::Bt470Bg);
    }

    #[test]
    fn test_parse_ci_hdr_timing_zero_error() {
        // scan_type=0, flags: timing_info_present=1 only
        // 00_0_0_0_1_0_0 = 0b00000100 = 0x04
        // timing: num_units=0 (32 bits) → error
        let mut data = [0u8; 12];
        data[0] = 0x04;
        let mut gb = GetBits::new(&data);
        let mut ci = ContentInterpretation::default();
        assert!(parse_ci_hdr(&mut ci, &mut gb).is_err());
    }

    #[test]
    fn test_parse_ci_hdr_bad_sar() {
        // scan_type=0, aspect_ratio_info_present=1 only
        // 00_0_0_1_0_0_0 = 0b00001000 = 0x08
        // sar_type = 200 (invalid, not 0-16 or 255) → error
        let data = [0x08, 200, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        let mut ci = ContentInterpretation::default();
        assert!(parse_ci_hdr(&mut ci, &mut gb).is_err());
    }

    #[test]
    fn layer_maps_include_diagonals_and_the_final_row() {
        let mut seq = SequenceHeader {
            max_mlayer_id: 1,
            max_tlayer_id: 2,
            ..Default::default()
        };
        // M=[1,01], separate T maps [1,11,101] and [1,01,110], sentinel 1.
        let mut gb = GetBits::new(&[0b10111111, 0b01011101]);
        parse_layer_dependencies(&mut seq, &mut gb);
        assert_eq!(gb.get_bit(), 1);
        assert!(seq.multi_tlayer_dependency_map_present);
        assert_eq!(&seq.mlayer_dependencies[..2], &[1, 1]);
        assert_eq!(seq.tlayer_dependencies[0], [1, 3, 5, 0]);
        assert_eq!(seq.tlayer_dependencies[1], [1, 1, 6, 0]);
        let current = FrameHeader {
            mlayer_id: 1,
            tlayer_id: 2,
            ..Default::default()
        };
        assert!(!seq.allows_reference(&current, &current));
        assert!(!seq.allows_reference(&current, &FrameHeader::default()));
        assert!(seq.allows_reference(
            &current,
            &FrameHeader {
                tlayer_id: 1,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn sparse_ids_share_or_infer_all_dependency_rows() {
        let mut seq = SequenceHeader {
            max_mlayer_id: 7,
            max_tlayer_id: 3,
            ..Default::default()
        };
        // Default M, one shared T map [1,10,011,1010], sentinel 101.
        let mut gb = GetBits::new(&[0b01010011, 0b10101010]);
        parse_layer_dependencies(&mut seq, &mut gb);
        assert_eq!(gb.get_bits(3), 5);
        assert_eq!(seq.mlayer_dependencies, [1, 3, 7, 15, 31, 63, 127, 255]);
        assert_eq!(seq.tlayer_dependencies, [[1, 2, 3, 10]; 8]);
        let mut gb = GetBits::new(&[0b00100000]);
        parse_layer_dependencies(&mut seq, &mut gb);
        assert_eq!(gb.get_bit(), 1);
        assert_eq!(seq.tlayer_dependencies, [[1, 3, 7, 15]; 8]);
    }

    fn default_refs() -> [RefState; crate::headers::NUM_REF_FRAMES] {
        std::array::from_fn(|_| RefState::default())
    }

    #[test]
    fn empty_global_motion_lists_select_identity_without_a_predictor_bit() {
        // AVM 1.0.0 sequence and two M1 frame headers. A switch signals
        // zero references and the regular frame derives an empty list.
        let sh = [
            0x88, 0x0a, 0x00, 0xca, 0xbf, 0xfe, 0x21, 0xe6, 0x00, 0x00, 0x00, 0xe6, 0xee, 0x6a,
            0x09, 0xab, 0xf1, 0xbf, 0xf5, 0x26, 0xe6, 0x56, 0x90,
        ];
        let seq = parse_seq_hdr(&mut GetBits::new(&sh), true).unwrap();
        assert!(seq.global_motion);
        for (kind, payload, end) in [
            (
                ObuType::TileGrp,
                &[0xf8, 0x09, 0xf1, 0x9d, 0xc3, 0xc0, 0x0c, 0x80][..],
                57,
            ),
            (
                ObuType::Switch,
                &[0xf8, 0x18, 0x01, 0xff, 0xe6, 0x80, 0x1e, 0x00, 0xc8][..],
                69,
            ),
        ] {
            let mut gb = GetBits::new(payload);
            assert_eq!(gb.get_bit(), 1); // is_first_tile_group
            let hdr = parse_frame_hdr(
                &seq,
                &default_refs(),
                &Default::default(),
                kind,
                &mut gb,
                (0, 1, 0),
                None,
            )
            .unwrap();
            assert_eq!(hdr.n_ref_frames, 0);
            assert_eq!(hdr.gmv.r#ref, 0);
            assert!(
                hdr.gmv
                    .m
                    .iter()
                    .all(|m| m.wm_type == WarpedMotionType::Identity)
            );
            assert_eq!(gb.pos(), end); // immediately after use_global_motion
            assert!(!gb.has_error());
        }
    }

    #[test]
    fn test_parse_frame_hdr_invalid_id() {
        // get_vlc returns 1: bits 0,1,0 → n_bits=1, data=0, result=1
        let data = [0x40, 0x00];
        let mut gb = GetBits::new(&data);
        let seqhdr = SequenceHeader::default();
        let refs = default_refs();
        let result = parse_frame_hdr(
            &seqhdr,
            &refs,
            &Default::default(),
            ObuType::ClosedLoopKf,
            &mut gb,
            (0, 0, 0),
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_frame_hdr_seqhdr_mismatch() {
        // Both vlcs return 0 (bits: 1,1) but seqhdr.id=1 → mismatch
        let data = [0xC0, 0x00];
        let mut gb = GetBits::new(&data);
        let mut seqhdr = SequenceHeader::default();
        seqhdr.id = 1;
        let refs = default_refs();
        let result = parse_frame_hdr(
            &seqhdr,
            &refs,
            &Default::default(),
            ObuType::ClosedLoopKf,
            &mut gb,
            (0, 0, 0),
            None,
        );
        assert!(result.is_err());
    }

    /// A show-existing-frame header with an implicit POC: the flag bit is set
    /// and nothing follows it.
    #[test]
    fn test_parse_frame_hdr_show_existing_frame() {
        let mut seqhdr = SequenceHeader::default();
        seqhdr.id = 0;
        seqhdr.ref_frames_log2 = 3;
        seqhdr.ref_frames = 8;
        seqhdr.order_hint_n_bits = 3;
        // vlc(0)=1, vlc(0)=1, existing_frame_idx=000, poc_is_implicit=1
        // 0b11_000_1_00 = 0xC4
        let data = [0xC4, 0x00];
        let mut refs = default_refs();
        refs[0].p.frame_hdr = Some(Arc::new(FrameHeader {
            display_order_hint: 3,
            mlayer_id: 1,
            ..Default::default()
        }));
        refs[0].p.showable = true;
        seqhdr.max_mlayer_id = 1;
        for kind in [ObuType::LeadingSef, ObuType::Sef] {
            let mut gb = GetBits::new(&data);
            let hdr = parse_frame_hdr(
                &seqhdr,
                &refs,
                &Default::default(),
                kind,
                &mut gb,
                (0, 0, 0),
                None,
            )
            .unwrap();
            assert_eq!(hdr.show_existing_frame, 1);
            assert_eq!((hdr.display_order_hint, hdr.mlayer_id), (3, 1));
            assert_eq!(hdr.existing_frame_idx, 0);
        }
    }

    /// An explicit order is independent of the selected picture's hint.
    #[test]
    fn test_parse_frame_hdr_show_existing_frame_explicit_poc() {
        let mut seqhdr = SequenceHeader::default();
        seqhdr.id = 0;
        seqhdr.ref_frames_log2 = 3;
        seqhdr.ref_frames = 8;
        seqhdr.order_hint_n_bits = 3;

        let mut refs = default_refs();
        let mut ref_hdr = crate::headers::FrameHeader::default();
        ref_hdr.frame_offset = 5;
        ref_hdr.display_order_hint = 5;
        refs[0].p.frame_hdr = Some(std::sync::Arc::new(ref_hdr));

        // vlc(0)=1, vlc(0)=1, idx=000, poc_is_implicit=0, poc=101 (5)
        // 0b11_000_0_10 0b1... = 0xC2, 0x80
        let data = [0xC2, 0x80];
        let mut gb = GetBits::new(&data);
        let hdr = parse_frame_hdr(
            &seqhdr,
            &refs,
            &Default::default(),
            ObuType::Sef,
            &mut gb,
            (0, 0, 0),
            None,
        )
        .unwrap();
        assert_eq!(hdr.existing_frame_idx, 0);

        assert_eq!(hdr.display_order_hint, 5);
        let data = [0xC3, 0x00]; // poc=110 (6), slot holds 5
        let mut gb = GetBits::new(&data);
        let hdr = parse_frame_hdr(
            &seqhdr,
            &refs,
            &Default::default(),
            ObuType::Sef,
            &mut gb,
            (0, 0, 0),
            None,
        )
        .unwrap();
        assert_eq!(hdr.display_order_hint, 6);
    }

    #[test]
    fn test_parse_frame_hdr_sef_invalid_ref_idx() {
        let mut seqhdr = SequenceHeader::default();
        seqhdr.id = 0;
        seqhdr.ref_frames_log2 = 2;
        seqhdr.ref_frames = 4;
        // Bits: vlc(0)=1, vlc(0)=1, existing_frame_idx=11(2bits)=3, poc_bit=0
        // 3 < 4, so valid. But idx=4 would fail. Let's make idx=4 impossible with 2 bits.
        // Use ref_frames_log2=3, ref_frames=4, idx=111(3bits)=7 >= 4 → error
        seqhdr.ref_frames_log2 = 3;
        // Bits: vlc(0)=1, vlc(0)=1, idx=111(3bits)=7, ...
        // 0b11_111_000 = 0xF8
        let data = [0xF8, 0x00];
        let refs = default_refs();
        for kind in [ObuType::LeadingSef, ObuType::Sef] {
            let mut gb = GetBits::new(&data);
            assert!(
                parse_frame_hdr(
                    &seqhdr,
                    &refs,
                    &Default::default(),
                    kind,
                    &mut gb,
                    (0, 0, 0),
                    None
                )
                .is_err()
            );
        }
    }

    #[test]
    fn test_parse_cll() {
        // max_content=1000 (0x03E8), max_frame_avg=400 (0x0190)
        let data = [0x03, 0xE8, 0x01, 0x90];
        let mut gb = GetBits::new(&data);
        let cll = parse_cll(&mut gb);
        assert_eq!(cll.max_content_light_level, 1000);
        assert_eq!(cll.max_frame_average_light_level, 400);
    }

    #[test]
    fn test_parse_mdcv() {
        let mut data = [0u8; 24];
        // primaries[0] = (100, 200)
        data[0] = 0;
        data[1] = 100;
        data[2] = 0;
        data[3] = 200;
        // primaries[1] = (300, 400)
        data[4] = 1;
        data[5] = 44; // 300
        data[6] = 1;
        data[7] = 144; // 400
        // primaries[2] = (0, 0)
        // white_point = (500, 600)
        data[12] = 1;
        data[13] = 244; // 500
        data[14] = 2;
        data[15] = 88; // 600
        // max_luminance = 1000 (4 bytes big endian from get_bits(32))
        data[16] = 0;
        data[17] = 0;
        data[18] = 0x03;
        data[19] = 0xE8;
        // min_luminance = 50
        data[20] = 0;
        data[21] = 0;
        data[22] = 0;
        data[23] = 50;
        let mut gb = GetBits::new(&data);
        let md = parse_mdcv(&mut gb);
        assert_eq!(md.primaries[0], [100, 200]);
        assert_eq!(md.max_luminance, 1000);
        assert_eq!(md.min_luminance, 50);
    }

    #[test]
    fn test_parse_fgm_hdr_empty_mask() {
        // mask=0x00, layout vlc=0 (bit 1) → I420
        // 0b00000000_1_0000000 = [0x00, 0x80]
        let data = [0x00, 0x80];
        let mut gb = GetBits::new(&data);
        assert!(parse_fgm_hdr(&mut gb).is_err());
    }

    #[test]
    fn test_parse_fgm_hdr_uses_its_own_layout() {
        let data = [0x20, 0x40, 0, 0x20];
        let mut gb = GetBits::new(&data);
        let (layout, models) = parse_fgm_hdr(&mut gb).unwrap();
        assert_eq!(layout, PixelLayout::I400);
        assert!(models[5].is_some());
    }

    #[test]
    fn film_grain_selection_checks_the_activating_obu_layers() {
        let mut slots = crate::internal::FilmGrainModels::default();
        let seq = SequenceHeader {
            layout: PixelLayout::I400,
            ..Default::default()
        };
        let mut sef = FrameHeader {
            obu_type: Some(ObuType::LeadingSef),
            ..Default::default()
        };
        sef.film_grain.present = 1;
        sef.film_grain.id = 5;
        let mut updates = [None; 8];
        updates[5] = Some(FilmGrainData::default());
        let source = (1, 1, 2);
        slots.stage(updates, seq.layout, source).unwrap();
        // The producer's derived M layer is 0. The SEF itself is in M=1.
        assert!(slots.select(&seq, &sef, source, true).unwrap().is_some());
        for layers in [(0, 1, 2), (1, 0, 2), (1, 1, 3)] {
            assert!(slots.select(&seq, &sef, layers, true).is_err());
        }
        slots.commit(sef.obu_type, true);
        assert!(slots.select(&seq, &sef, source, true).unwrap().is_some());
        // §7.3.8.1 requires availability even if leading units were dropped.
        sef.obu_type = Some(ObuType::Sef);
        assert!(slots.select(&seq, &sef, source, true).is_err());
        slots.stage(updates, seq.layout, source).unwrap();
        slots.commit(sef.obu_type, true);
        assert!(slots.select(&seq, &sef, source, true).unwrap().is_some());
    }

    #[test]
    fn test_parse_fgm_hdr_invalid_layout() {
        // mask=0x01, layout vlc > 3 → error
        // vlc for 4: bits 0,0,1 (n_bits=2), then 2 data bits = 01 → (1<<2)-1+1 = 4
        // 0b00000001_00101_000 = [0x01, 0x28]
        let data = [0x01, 0x28, 0x00, 0x00];
        let mut gb = GetBits::new(&data);
        assert!(parse_fgm_hdr(&mut gb).is_err());
    }

    fn make_decoder_ctx() -> DecoderContext {
        use crate::dsp::{DSPContext, PalDSPContext, RefmvsDSPContext};
        DecoderContext {
            allocator: std::sync::Arc::new(crate::picture::DefaultPicAllocator::new()),
            hls: Default::default(),
            entry: Default::default(),
            frame_hdr: None,
            tile: Vec::new(),
            n_tile_data: 0,
            n_tiles: 0,
            tile_header: None,
            refs: std::array::from_fn(|_| RefState::default()),
            cdf: Vec::new(),
            dsp: Arc::new(std::array::from_fn(|_| DSPContext::default())),
            pal_dsp: PalDSPContext::default(),
            refmvs_dsp: RefmvsDSPContext::default(),
            apply_grain: false,
            operating_point: 0,
            operating_point_idc: 0,
            all_layers: false,
            max_spatial_id: 0,
            frame_size_limit: 0,
            strict_std_compliance: false,
            output_invisible_frames: false,
            n_passes: 1,
            inloop_filters: 0,
            run_decode: false,
            frame_out: Default::default(),
            #[cfg(feature = "block-map")]
            block_request: None,
            first_in_tu: true,
            open_key: None,
            order_context: None,
            n_tc: 1,
        }
    }

    #[test]
    fn test_parse_obus_td() {
        // TD OBU: ULEB128(1)=0x01, body: has_ext=0, type=2(00010), tlayer=00
        // 0b0_00010_00 = 0x08
        let data = [0x01, 0x08];
        let mut c = make_decoder_ctx();
        let consumed = parse_obus(&mut c, &data, None).unwrap();
        assert_eq!(consumed, 2);
    }

    #[test]
    fn test_parse_obus_padding() {
        // Padding OBU: ULEB128(3)=0x03, body: has_ext=0, type=25(11001), tlayer=00
        // 0b0_11001_00 = 0x64, then 2 padding bytes
        let data = [0x03, 0x64, 0x00, 0x00];
        let mut c = make_decoder_ctx();
        let consumed = parse_obus(&mut c, &data, None).unwrap();
        assert_eq!(consumed, 4);
    }

    #[test]
    fn test_parse_obus_unknown_type() {
        // Unknown type=0: ULEB128(1)=0x01, body: has_ext=0, type=0(00000), tlayer=00
        // 0b0_00000_00 = 0x00
        let data = [0x01, 0x00];
        let mut c = make_decoder_ctx();
        let consumed = parse_obus(&mut c, &data, None).unwrap();
        assert_eq!(consumed, 2);
    }

    #[test]
    fn test_parse_obus_truncated() {
        // ULEB128 says body is 100 bytes but we only have 2
        let data = [0x64, 0xFF];
        let mut c = make_decoder_ctx();
        assert!(parse_obus(&mut c, &data, None).is_err());
    }

    #[test]
    fn test_parse_obus_real_file() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/media/avm-v14.1.0-bus.352x288.l5.seg1.obu"
        );
        let data = std::fs::read(path).expect("Failed to read test OBU file");
        let mut c = make_decoder_ctx();
        c.frame_size_limit = 352 * 288;
        c.all_layers = true;

        let mut offset = 0;
        let mut parsed_seq = false;
        while offset < data.len() {
            match parse_obus(&mut c, &data[offset..], None) {
                Ok(consumed) => {
                    assert!(consumed > 0);
                    if c.hls.seq_hdr.is_some() {
                        parsed_seq = true;
                    }
                    offset += consumed;
                }
                Err(_) => break,
            }
        }
        assert!(parsed_seq, "Should have parsed a sequence header");
        let seq = c.hls.seq_hdr.unwrap();
        assert_eq!(seq.max_width, 352);
        assert_eq!(seq.max_height, 288);
    }

    // Runs the single-threaded decode pipeline (submit_frame -> decode_frame ->
    // decode_tile_sbrow -> decode_sb/decode_b) on a real keyframe stream with
    // `run_decode` enabled. The leading keyframe's block SYNTAX (partition tree,
    // modes, MVs, tx-part) parses without panic or symbol-decoder overread. NOTE:
    // residual coefficient reading is not yet wired (decode_b calls no coefficient
    // decoder), so this guards the block-syntax parse + decode path, not a complete
    // entropy decode. Reconstruction/coefficients are a later milestone.
    #[test]
    fn test_decode_keyframe_entropy() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/media/avm-v14.1.0-bus.64x64.l5.obu"
        );
        let data = std::fs::read(path).expect("Failed to read test OBU file");
        let mut c = make_decoder_ctx();
        c.frame_size_limit = 64 * 64;
        c.all_layers = true;
        c.run_decode = true;

        let mut offset = 0;
        while offset < data.len() {
            match parse_obus(&mut c, &data[offset..], None) {
                Ok(consumed) => {
                    assert!(consumed > 0);
                    offset += consumed;
                }
                Err(_) => break,
            }
        }
    }

    fn try_parse_obu_file(filename: &str) -> (bool, Option<(i32, i32)>) {
        let path = format!(
            "{}/tests/data/media/{}",
            env!("CARGO_MANIFEST_DIR"),
            filename
        );
        let data = std::fs::read(&path).unwrap_or_default();
        if data.is_empty() {
            return (false, None);
        }
        let mut c = make_decoder_ctx();
        c.frame_size_limit = 1920 * 1080;
        c.all_layers = true;

        let mut offset = 0;
        while offset < data.len() {
            let prev_fh = c.frame_hdr.clone();
            match parse_obus(&mut c, &data[offset..], None) {
                Ok(consumed) => {
                    assert!(consumed > 0);
                    offset += consumed;
                    // Maintain ref state: if a frame was parsed and cleared,
                    // update refs so subsequent inter frames can find valid refs
                    if prev_fh.is_none() {
                        if let Some(ref fh) = c.frame_hdr {
                            let flags = fh.refresh_frame_flags;
                            for i in 0..8u8 {
                                if flags & (1 << i) != 0 {
                                    c.refs[i as usize].p.frame_hdr = Some(fh.clone());
                                    c.refs[i as usize].p.showable = true;
                                }
                            }
                        }
                    } else if let (true, Some(fh)) = (c.frame_hdr.is_none(), prev_fh.as_ref()) {
                        // parse_obus consumed the frame — update refs from what was parsed
                        let flags = fh.refresh_frame_flags;
                        for i in 0..8u8 {
                            if flags & (1 << i) != 0 {
                                c.refs[i as usize].p.frame_hdr = Some(fh.clone());
                                c.refs[i as usize].p.showable = true;
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let dims = c.hls.seq_hdr.as_ref().map(|s| (s.max_width, s.max_height));
        (c.hls.seq_hdr.is_some(), dims)
    }

    #[test]
    fn test_parse_obus_all_media_files() {
        let media_dir = format!("{}/tests/data/media", env!("CARGO_MANIFEST_DIR"));
        let entries = std::fs::read_dir(&media_dir);
        if entries.is_err() {
            return;
        }
        let mut tested = 0;
        let mut failures = Vec::new();
        for entry in entries.unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.ends_with(".obu") {
                continue;
            }
            let result = std::panic::catch_unwind(|| try_parse_obu_file(&name));
            match result {
                Ok((parsed_seq, _)) => {
                    if !parsed_seq {
                        failures.push(format!("{name}: no seq_hdr"));
                    }
                }
                Err(_) => {
                    failures.push(format!("{name}: panic"));
                }
            }
            tested += 1;
        }
        assert!(failures.is_empty(), "Parse failures: {failures:?}");
        assert!(tested > 0, "No OBU test files found");
    }

    #[test]
    fn test_parse_obus_frame_without_seq() {
        // ClosedLoopKf OBU without seq_hdr → error
        // ULEB128(4)=0x04, body: has_ext=0, type=4(00100), tlayer=00
        // 0b0_00100_00 = 0x10
        let data = [0x04, 0x10, 0x00, 0x00, 0x00];
        let mut c = make_decoder_ctx();
        assert!(parse_obus(&mut c, &data, None).is_err());
    }
}
