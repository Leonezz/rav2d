//! Optional luma coding blocks observed while decoding one picture.
//!
//! Blocks use coded luma coordinates before any crop. Sample reads use the
//! chosen plane's grid. A leaf can extend into padding. No bitstream ranges
//! are assigned to spatial leaves.

use crate::headers::{FrameHeader, MAX_SEGMENTS, PixelLayout, REFS_PER_FRAME, SequenceHeader};
use crate::internal::FrameContext;
use crate::levels::{
    Av2Block, CompInterPredMode, CompInterType, INVALID_MV, InterPredMode, MotionMode, TIP_FRAME,
};
use std::fmt;
use std::sync::Arc;

mod affine;
mod sample;
pub use crate::headers::FilterMode;
pub use affine::{AffinePlan, AffineSource, WarpKernel};
pub use sample::{
    CompoundBlend, CompoundSample, MaskLumaPoints, PreparedSample, SamplePlan, SampleTap,
    ScaledGrid,
};

/// A native block motion vector in eighths of a luma sample. A scaled
/// reference additionally requires coordinate scaling during prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Translation {
    pub dx_8: i32,
    pub dy_8: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockReference {
    /// Index in this frame's local, ranked reference list.
    pub ref_idx: u8,
    /// Reference buffer index before this frame's refresh.
    pub slot: u8,
    /// The reference has a different coded extent. In this case the raw
    /// vector alone does not give the displacement between picture grids.
    pub scaled: bool,
    /// Omitted on a warp leg and for subblock refinement. A mixed pair
    /// reports only its observed translation. A masked leaf reports
    /// translations only for an observed wedge or difference mask.
    pub translation: Option<Translation>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prediction {
    Intra,
    Palette,
    IntraBlockCopy,
    Inter,
    InterIntra,
    Warp,
    Refined,
    Masked,
    Tip,
    /// Inferred copy in a partially active buffer region update.
    BruCopy,
}

/// One luma leaf, including inferred values (AV2 §§5.20.3–5.20.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Zero-based tile index in raster order.
    pub tile: u32,
    pub segment_id: u8,
    /// Segment-adjusted QIndex before plane-specific deltas (§7.14.2).
    pub q_index: u16,
    pub skip_mode: bool,
    pub skip_txfm: bool,
    pub prediction: Prediction,
    /// Decoder luma prediction mode, when available.
    pub intra_mode: Option<u8>,
    /// Inter mode before any implicit optical-flow refinement (§5.20.7.6).
    pub inter_mode: Option<u8>,
    /// Resolved filter selector for translational inter prediction. Use
    /// [BlockMap::sample_at], [BlockMap::compound_at] or
    /// [BlockMap::mixed_affine_at] to check eligibility.
    pub interpolation_filter: Option<FilterMode>,
    /// Local inter references only. Neither IBC nor TIP names a normal slot.
    pub references: [Option<BlockReference>; 2],
    // Inter: effective signed first CWP weight, including skip inheritance.
    // Masked and Warp: 0/1 = difference mask sign. Warp: -1 = average.
    // For a wedge on either prediction kind the magnitude is
    // WedgeIndex + 2 and a negative sign swaps the inputs. This stores
    // all 68 choices and both signs without growing the leaf.
    blend_parameter: i8,
}

// Masked values 0 and 1 are reserved for difference masks.
const WEDGE_BIAS: u8 = 2;
const WARP_AVERAGE: i8 = -1;

// Keep the filter and weight in existing padding, including on 32-bit targets.
const _: () = assert!(size_of::<Block>() <= 64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMapError {
    /// This output did not have its own luma leaf traversal in this call.
    Unsupported,
    /// The map would exceed the requested limit, or storage was unavailable.
    BudgetExceeded,
    /// The recorded data did not describe a complete, unambiguous picture.
    Inconsistent,
}

impl fmt::Display for BlockMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unsupported => "no luma block traversal for this output",
            Self::BudgetExceeded => "insufficient memory budget for luma block map",
            Self::Inconsistent => "inconsistent luma block map",
        })
    }
}

impl std::error::Error for BlockMapError {}

#[derive(PartialEq, Eq)]
struct Storage {
    stride: usize,
    cells: Vec<u32>,
    blocks: Vec<Block>,
    // Sorted by (leaf index << 1) | reference list. Only warp legs
    // have entries. A mixed pair can have just a list-1 entry.
    affine: Vec<(u32, affine::Model)>,
    // Unpadded luma sizes for scaled references. Charged once in FIXED_BYTES.
    scaled_sizes: [[u32; 2]; REFS_PER_FRAME],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Sampling {
    bit_depth: u8,
    ss_hor: u8,
    ss_ver: u8,
    // One bit for each unfiltered, available plane.
    unfiltered: u8,
}

/// A complete map. Cloning shares the index and block storage.
#[derive(Clone, PartialEq, Eq)]
pub struct BlockMap {
    pub coded_width: u32,
    pub coded_height: u32,
    /// Superblock side length in luma samples.
    pub sb_size: u32,
    sampling: Sampling,
    storage: Arc<Storage>,
}

impl fmt::Debug for BlockMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockMap")
            .field("coded_width", &self.coded_width)
            .field("coded_height", &self.coded_height)
            .field("sb_size", &self.sb_size)
            .field("blocks", &self.storage.blocks.len())
            .finish()
    }
}

const FIXED_BYTES: usize = size_of::<Storage>() + 2 * size_of::<usize>();
const EMPTY: u32 = u32::MAX;
// AV2 picture dimensions leave spare bits in each 4x4 cell address.
// Keep the evidence in the existing index, without growing public leaves.
const PLAIN_LUMA: u32 = 1 << 31;
const PLAIN_CHROMA: u32 = 1 << 30;
const BACP_LUMA: u32 = 1 << 29;
const BACP_CHROMA: u32 = 1 << 28;
const INDEX_MASK: u32 = !(PLAIN_LUMA | PLAIN_CHROMA | BACP_LUMA | BACP_CHROMA);

impl BlockMap {
    /// Leaves in decode order, with no duplicate chroma or reconstruction pass.
    pub fn blocks(&self) -> &[Block] {
        &self.storage.blocks
    }

    /// Find the leaf containing a coded luma sample in constant time.
    pub fn at(&self, x: u32, y: u32) -> Option<&Block> {
        self.entry(x, y).map(|(_, block)| block)
    }

    fn entry(&self, x: u32, y: u32) -> Option<(u32, &Block)> {
        if x >= self.coded_width || y >= self.coded_height {
            return None;
        }
        let index = (y as usize / 4)
            .checked_mul(self.storage.stride)?
            .checked_add(x as usize / 4)?;
        let address = *self.storage.cells.get(index)?;
        Some((address, self.blocks().get((address & INDEX_MASK) as usize)?))
    }

    /// Return the owning luma leaf and a single, unweighted translation
    /// plan without residuals, loop filtering or output grain.
    /// Inputs and returned coordinates use coded plane samples (0 = Y,
    /// 1 = Cb, 2 = Cr). The leaf's MV is still in eighths of a luma sample.
    /// Requires an 8- or 10-bit reconstruction. A chroma block shared across
    /// different luma leaves has no single owner and is not reported.
    /// A split reconstruction keeps one prediction grid across the
    /// kernel calls. For a scaled reference use
    /// [SamplePlan::scaled_grid] even when both phases are zero.
    pub fn sample_at(&self, plane: usize, x: u32, y: u32) -> Option<(&Block, SamplePlan)> {
        let (block, plan, false) = self.input_at(plane, x, y, None)? else {
            return None;
        };
        Some((block, plan))
    }

    /// Two translations with averaging, signed CWP, a wedge or a luma difference
    /// mask (§§7.13.3.14, 7.13.3.27–30). Either reference can be scaled.
    /// An implicit border mask requires two unscaled references. The same
    /// plane, filtering and residual checks as [Self::sample_at] apply.
    /// Prepare both inputs before combining, even for a zero weight.
    /// For chroma, also prepare the luma pairs at the positions returned
    /// by [SamplePlan::mask_luma_points] before applying a difference mask.
    /// Excludes refinement. Wedge masks require an unsplit luma leaf.
    pub fn compound_at(&self, plane: usize, x: u32, y: u32) -> Option<(&Block, [SamplePlan; 2])> {
        let (block, mut first, masked) = self.input_at(plane, x, y, Some(0))?;
        let (_, mut second, _) = self.input_at(plane, x, y, Some(1))?;
        if masked {
            if block.blend_parameter != crate::decode::CWP_EQUAL
                || first.scaled_grid().is_some()
                || second.scaled_grid().is_some()
            {
                return None;
            }
            first.apply_implicit_mask(&mut second);
        }
        Some((block, [first, second]))
    }

    fn input_at(
        &self,
        plane: usize,
        x: u32,
        y: u32,
        leg: Option<u8>,
    ) -> Option<(&Block, SamplePlan, bool)> {
        let (block, sub, masked, _) = self.observed(plane, x, y, leg)?;
        let plan = SamplePlan::new(self, block, plane, [x, y], sub, leg, None)?;
        Some((block, plan, masked))
    }

    fn observed(
        &self,
        plane: usize,
        x: u32,
        y: u32,
        leg: Option<u8>,
    ) -> Option<(&Block, [i32; 2], bool, u32)> {
        let s = self.sampling;
        if plane >= 3 || s.unfiltered & (1 << plane) == 0 {
            return None;
        }
        let (sx, sy, plain, mask) = if plane == 0 {
            (0, 0, PLAIN_LUMA, BACP_LUMA)
        } else {
            (
                i32::from(s.ss_hor),
                i32::from(s.ss_ver),
                PLAIN_CHROMA,
                BACP_CHROMA,
            )
        };
        let (address, block) = self.entry(x.checked_mul(1 << sx)?, y.checked_mul(1 << sy)?)?;
        let masked = address & mask != 0;
        if (address & plain != 0) == masked
            || leg.is_some() != block.references[1].is_some()
            || (block.prediction == Prediction::Masked
                && (address & PLAIN_LUMA == 0 || masked || leg.is_none()))
            || (block.difference_mask() && address & PLAIN_LUMA == 0)
        {
            return None;
        }
        Some((block, [sx, sy], masked, address & INDEX_MASK))
    }

    /// Shared allocation in bytes, including all vector capacities and Arc
    /// counters, excluding allocator overhead. Charge once across clones.
    pub fn retained_bytes(&self) -> usize {
        FIXED_BYTES
            + self.storage.cells.capacity() * size_of::<u32>()
            + self.storage.blocks.capacity() * size_of::<Block>()
            + self.storage.affine.capacity() * size_of::<(u32, affine::Model)>()
    }
}

pub(crate) enum Request {
    Pending(usize),
    Ready(Arc<FrameHeader>, Result<BlockMap, BlockMapError>),
}

pub(crate) struct Capture(Result<Builder, BlockMapError>);

struct Builder {
    storage: Storage,
    max_block_bytes: usize,
    models: [Option<affine::Model>; 2],
    warp_pair: Option<[bool; 2]>,
    global_warp: [u8; REFS_PER_FRAME],
    sampling: Sampling,
    units: McUnits,
}

// Each plane can choose a different blend for each kernel call. Stage
// only the current leaf (up to 4x4 units), then fold the flags into
// the existing cell index. Indices 0/1 record plain/implicit blending.
#[derive(Default)]
struct McUnits {
    luma: [u16; 2],
    chroma: [u16; 2],
}

const UNIT_SIDE: usize = 64;
const UNIT_MI: usize = UNIT_SIDE / 4;
const UNITS: usize = SamplePlan::MAX_FRACTIONAL_LUMA_SIDE as usize / UNIT_SIDE;
const _: () = assert!(UNITS * UNITS <= u16::BITS as usize);

impl McUnits {
    fn bit(x: usize, y: usize) -> u16 {
        let (col, row) = (x / UNIT_MI, y / UNIT_MI);
        if col < UNITS && row < UNITS {
            1 << (row * UNITS + col)
        } else {
            0
        }
    }

    fn flags(&self, x: usize, y: usize) -> u32 {
        let bit = Self::bit(x, y);
        let flag = |mask, value| if mask & bit != 0 { value } else { 0 };
        flag(self.luma[0], PLAIN_LUMA)
            | flag(self.luma[1], BACP_LUMA)
            | flag(self.chroma[0], PLAIN_CHROMA)
            | flag(self.chroma[1], BACP_CHROMA)
    }
}

impl Capture {
    pub(crate) fn new(fc: &FrameContext, max_bytes: usize, grain: bool) -> Self {
        Self(Builder::new(fc, max_bytes, grain))
    }

    pub(crate) fn record_luma(&mut self, [ox, oy]: [i32; 2], bx: i32, by: i32, masked: bool) {
        if let Ok(builder) = &mut self.0 {
            builder.units.luma[masked as usize] |=
                McUnits::bit((bx - ox) as usize, (by - oy) as usize);
        }
    }

    pub(crate) fn record_chroma(
        &mut self,
        [ox, oy]: [i32; 2],
        [bx, by, bw, bh]: [i32; 4],
        masked: bool,
    ) {
        // Lossy subsampled chroma can cover two luma units on either axis.
        let Ok(builder) = &mut self.0 else { return };
        for y in (0..bh).step_by(UNIT_MI) {
            for x in (0..bw).step_by(UNIT_MI) {
                builder.units.chroma[masked as usize] |=
                    McUnits::bit((bx - ox + x) as usize, (by - oy + y) as usize);
            }
        }
    }

    /// Never propagate an observation failure into the decoder. Discard even a
    /// partially populated map immediately and stop recording for this picture.
    pub(crate) fn record(
        &mut self,
        seq: &SequenceHeader,
        frame: &FrameHeader,
        q: i32,
        b: &Av2Block,
        [bx, by, bw, bh]: [i32; 4],
        tile: u32,
        bru_copy: bool,
        compound_mode: Option<u8>,
        same_chroma_leaf: bool,
    ) {
        let Ok(builder) = &mut self.0 else { return };
        if !same_chroma_leaf {
            builder.units.chroma = [0; 2];
        }
        if bx < 0 || by < 0 || bw <= 0 || bh <= 0 || b.seg_id as usize >= MAX_SEGMENTS {
            self.0 = Err(BlockMapError::Inconsistent);
            return;
        }
        let mut block = Block {
            x: bx as u32 * 4,
            y: by as u32 * 4,
            width: bw as u32 * 4,
            height: bh as u32 * 4,
            tile,
            segment_id: b.seg_id,
            q_index: frame
                .segmentation
                .q_index(q, b.seg_id as usize, i32::from(seq.hbd)) as u16,
            skip_mode: b.skip_mode != 0,
            skip_txfm: b.skip_txfm != 0,
            prediction: Prediction::Intra,
            intra_mode: None,
            inter_mode: compound_mode,
            interpolation_filter: None,
            references: [None; 2],
            blend_parameter: crate::decode::CWP_EQUAL,
        };
        let result = block
            .read_prediction(seq, frame, b, bru_copy, builder)
            .and_then(|()| builder.push(block));
        if let Err(e) = result {
            self.0 = Err(e);
        }
    }

    pub(crate) fn finish(self, frame: &FrameHeader) -> Result<BlockMap, BlockMapError> {
        let Builder {
            storage, sampling, ..
        } = self.0?;
        if storage.cells.contains(&EMPTY) {
            return Err(BlockMapError::Inconsistent);
        }
        Ok(BlockMap {
            coded_width: frame.width as u32,
            coded_height: frame.height as u32,
            sb_size: 64 << frame.sb128,
            sampling,
            storage: Arc::new(storage),
        })
    }
}

// All retained vectors share the same hard cap. Charge capacity rather
// than length and bound even the first growth by the 4x4 grid.
fn reserve_next<T>(
    entries: &mut Vec<T>,
    bytes: usize,
    count: usize,
    initial: usize,
) -> Result<(), BlockMapError> {
    use BlockMapError::BudgetExceeded;
    let max = count.min(bytes / size_of::<T>());
    let n = entries.len();
    if n >= max {
        return Err(BudgetExceeded);
    }
    if n == entries.capacity() {
        let target = (n * 2).max(initial).min(max);
        entries
            .try_reserve_exact(target - n)
            .map_err(|_| BudgetExceeded)?;
        if entries.capacity() > max {
            return Err(BudgetExceeded);
        }
    }
    Ok(())
}

impl Builder {
    fn new(fc: &FrameContext, max_bytes: usize, grain: bool) -> Result<Self, BlockMapError> {
        use BlockMapError::{BudgetExceeded, Inconsistent};

        let (cols, rows) = (fc.bw, fc.bh);
        if cols <= 0 || rows <= 0 {
            return Err(Inconsistent);
        }
        let stride = cols as usize;
        let count = stride.checked_mul(rows as usize).ok_or(BudgetExceeded)?;
        let bytes = max_bytes.saturating_sub(FIXED_BYTES);
        // At most one leaf per cell. A plane uses at most one of its two
        // flags, so even the final cell index can be distinct from EMPTY.
        if count > INDEX_MASK as usize + 1
            || count > (bytes.saturating_sub(size_of::<Block>()) / size_of::<u32>())
        {
            return Err(BudgetExceeded);
        }
        let mut cells = Vec::new();
        cells.try_reserve_exact(count).map_err(|_| BudgetExceeded)?;
        let max_block_bytes = bytes.saturating_sub(cells.capacity() * size_of::<u32>());
        if max_block_bytes < size_of::<Block>() {
            return Err(BudgetExceeded);
        }
        cells.resize(count, EMPTY);
        let header = &fc.frame_hdr;
        let mut scaled_sizes = [[0; 2]; REFS_PER_FRAME];
        for (i, size) in scaled_sizes
            .iter_mut()
            .enumerate()
            .take(header.n_ref_frames as usize)
        {
            if fc.svc[i].iter().any(|axis| axis.scale != 0) {
                let pic = fc.refp[i].pic.as_ref().ok_or(Inconsistent)?;
                *size = [pic.p.w as u32, pic.p.h as u32];
            }
        }
        // §§7.17–7.21. Chroma deblocking, CCSO and restoration are selected
        // per plane. A luma translation says nothing about chroma BAWP.
        let restore = crate::decode::compute_restore_planes(header);
        let unfiltered = |plane: usize, deblock_off: bool| {
            let enabled = deblock_off
                && matches!(fc.cur_pic.p.bpc, 8 | 10)
                && (plane == 0 || fc.cur_pic.p.layout != PixelLayout::I400)
                && !grain
                && header.cdef.enabled == 0
                && header.ccso.p[plane].enabled == 0
                && restore & (1 << plane) == 0;
            u8::from(enabled) << plane
        };
        Ok(Self {
            storage: Storage {
                stride,
                cells,
                blocks: Vec::new(),
                affine: Vec::new(),
                scaled_sizes,
            },
            max_block_bytes,
            models: [None; 2],
            warp_pair: None,
            global_warp: fc.gmv_warp_allowed,
            sampling: Sampling {
                bit_depth: fc.cur_pic.p.bpc as u8,
                ss_hor: fc.ss_hor as u8,
                ss_ver: fc.ss_ver as u8,
                unfiltered: unfiltered(0, header.deblock.level_y == [0; 2])
                    | unfiltered(1, header.deblock.level_u == 0)
                    | unfiltered(2, header.deblock.level_v == 0),
            },
            units: McUnits::default(),
        })
    }

    fn push(&mut self, block: Block) -> Result<(), BlockMapError> {
        use BlockMapError::Inconsistent;

        let Storage {
            stride,
            cells,
            blocks,
            affine,
            ..
        } = &mut self.storage;
        let col = block.x as usize / 4;
        let row = block.y as usize / 4;
        let rows = cells.len() / *stride;
        if col >= *stride || row >= rows {
            return Err(Inconsistent);
        }
        let index = blocks.len();
        let units = std::mem::take(&mut self.units);
        let models = std::mem::take(&mut self.models);
        let pair = self.warp_pair.take();
        let mut eligible = block.skip_txfm
            && block.references[0].is_some()
            && block.width.max(block.height) <= SamplePlan::MAX_FRACTIONAL_LUMA_SIDE;
        if eligible
            && block.prediction == Prediction::Warp
            && (!block.difference_mask()
                || (units.luma[0] != 0 && self.sampling.unfiltered & 1 != 0))
            && block.references[1].is_some() == pair.is_some()
            && models.each_ref().map(Option::is_some) == pair.unwrap_or([true, false])
            && ((units.luma[0] != 0 && self.sampling.unfiltered & 1 != 0)
                || (units.chroma[0] != 0 && self.sampling.unfiltered & 6 != 0))
        {
            let bytes = self
                .max_block_bytes
                .saturating_sub(blocks.capacity().max(index + 1) * size_of::<Block>());
            // Both global and local warp pairs require at least 8x8, so the
            // one-entry-per-4x4-cell upper bound still holds.
            for (list, model) in models.into_iter().enumerate() {
                let Some(model) = model else { continue };
                reserve_next(affine, bytes, cells.len(), 1)?;
                affine.push(((index as u32) << 1 | list as u32, model));
            }
        } else {
            eligible &= matches!(block.prediction, Prediction::Inter | Prediction::Masked);
        }
        let bytes = self
            .max_block_bytes
            .saturating_sub(affine.capacity() * size_of::<(u32, affine::Model)>());
        reserve_next(blocks, bytes, cells.len(), 16)?;
        // Retain the actual leaf dimensions, clipping only the 4x4 lookup grid.
        let end = (col + block.width as usize / 4).min(*stride);
        for y in row..(row + block.height as usize / 4).min(rows) {
            let start = y * *stride;
            let span = &mut cells[start + col..start + end];
            if span.iter().any(|&v| v != EMPTY) {
                return Err(Inconsistent);
            }
            for (i, chunk) in span.chunks_mut(UNIT_MI).enumerate() {
                let flags = if eligible {
                    units.flags(i * UNIT_MI, y - row)
                } else {
                    0
                };
                let address = index as u32 | flags;
                if address == EMPTY {
                    return Err(Inconsistent);
                }
                chunk.fill(address);
            }
        }
        blocks.push(block);
        Ok(())
    }
}

impl Block {
    fn difference_mask(&self) -> bool {
        matches!(self.prediction, Prediction::Masked | Prediction::Warp)
            && matches!(self.blend_parameter, 0 | 1)
    }

    fn read_prediction(
        &mut self,
        seq: &SequenceHeader,
        frame: &FrameHeader,
        b: &Av2Block,
        bru_copy: bool,
        builder: &Builder,
    ) -> Result<(), BlockMapError> {
        use BlockMapError::Inconsistent;
        use Prediction::*;

        if b.intrabc != 0 {
            self.prediction = IntraBlockCopy;
            return Ok(());
        }
        if b.is_intra != 0 {
            // SAFETY: decode_b populated the intra arm for this luma leaf.
            let intra = unsafe { b.data.intra };
            if intra.pal_sz != 0 {
                self.prediction = Palette;
            } else if intra.dip == 0 {
                self.intra_mode = Some(intra.y_mode);
            }
            return Ok(());
        }

        // SAFETY: this is an inter leaf, with both local references resolved.
        let (inter, refs) = unsafe { (b.data.inter, b.ref_pair.r) };
        self.inter_mode.get_or_insert(inter.inter_mode);
        if refs[0] == TIP_FRAME as i8 {
            self.prediction = Tip;
            return Ok(());
        }
        let global = inter.inter_mode == InterPredMode::GlobalMv as u8
            || inter.inter_mode == CompInterPredMode::GlobalMvGlobalMv as u8;
        let mut warp = inter.motion_mode >= MotionMode::WarpCausal as u8
            || inter.inter_mode == InterPredMode::WarpMv as u8
            || inter.inter_mode == InterPredMode::WarpNewMv as u8;
        for (i, r) in refs.into_iter().enumerate() {
            if i == 1 && r == -1 {
                break;
            }
            let ref_idx = u8::try_from(r).map_err(|_| Inconsistent)?;
            let slot = *frame.refidx.get(ref_idx as usize).ok_or(Inconsistent)? as u8;
            if ref_idx >= frame.n_ref_frames || slot >= seq.ref_frames {
                return Err(Inconsistent);
            }
            // Match global warp eligibility decided during reference setup.
            warp |= global
                && self.width.min(self.height) >= 8
                && builder.global_warp[ref_idx as usize] != 0;
            self.references[i] = Some(BlockReference {
                ref_idx,
                slot,
                scaled: builder.storage.scaled_sizes[ref_idx as usize] != [0; 2],
                translation: None,
            });
        }
        self.prediction = if bru_copy {
            BruCopy
        } else if warp {
            Warp
        } else if inter.inter_mode >= CompInterPredMode::OpflNearMvNearMv as u8
            || (inter.refine_mv != 0 && inter.comp_type == CompInterType::Avg as u8)
        {
            Refined
        } else if inter.comp_type == CompInterType::Wedge as u8
            || inter.comp_type == CompInterType::Seg as u8
        {
            Masked
        } else if inter.motion_mode == MotionMode::InterIntra as u8 {
            InterIntra
        } else {
            Inter
        };
        // Only difference masks depend on the observed luma samples.
        let wedge = inter.comp_type == CompInterType::Wedge as u8;
        let masked = self.prediction == Masked
            && (wedge || builder.sampling.unfiltered & 1 != 0)
            && builder.units.luma[0] != 0
            && self.skip_txfm
            && self.references[1].is_some()
            // §5.20.7.16. Wedge_Bits is zero on split leaves, where
            // comp_group_idx selects the difference mask directly.
            && (!wedge || self.width.max(self.height) <= SamplePlan::MAX_WEDGE_LUMA_SIDE);
        let mixed = self.prediction == Warp
            && self.skip_txfm
            && builder.warp_pair.is_some_and(|[a, b]| a != b)
            && (builder.units.luma[0] != 0 || builder.units.chroma[0] != 0);
        let warp_pair = self.prediction == Warp && builder.warp_pair.is_some();
        if wedge && (masked || warp_pair) {
            let code = inter
                .wedge_idx
                .checked_add_unsigned(WEDGE_BIAS)
                .filter(|&x| x >= WEDGE_BIAS as i8)
                .ok_or(Inconsistent)?;
            self.blend_parameter = match inter.wedge_sign {
                0 => code,
                1 => -code,
                _ => return Err(Inconsistent),
            };
        } else if masked || (warp_pair && inter.comp_type == CompInterType::Seg as u8) {
            self.blend_parameter = inter.mask_sign as i8;
        } else if self.prediction == Warp {
            // The signed wedge code can coincide with the equal CWP weight.
            self.blend_parameter = WARP_AVERAGE;
        } else if self.prediction == Inter && self.references[1].is_some() {
            self.blend_parameter = inter.cwp_idx;
        }
        if self.prediction == Inter || masked || mixed {
            use FilterMode::*;
            self.interpolation_filter = [Regular8Tap, Smooth8Tap, Sharp8Tap, Bilinear]
                .get(inter.filter as usize)
                .copied();
        }
        if matches!(self.prediction, Inter | InterIntra | BruCopy) || masked || mixed {
            for (i, reference) in self.references.iter_mut().enumerate() {
                if mixed && builder.warp_pair.is_some_and(|pair| pair[i]) {
                    continue;
                }
                if let Some(r) = reference {
                    // SAFETY: both views of Mv have the same initialized bits.
                    let mv = unsafe { inter.mv[i].c };
                    if mv.x == INVALID_MV || mv.y == INVALID_MV {
                        return Err(Inconsistent);
                    }
                    r.translation = Some(Translation {
                        dx_8: mv.x,
                        dy_8: mv.y,
                    });
                }
            }
        }
        Ok(())
    }
}
