//! Per-sample evidence for translational prediction (§§7.13.3.16–18).

use super::{AffineSource, Block, BlockMap, BlockReference, FilterMode, Prediction, Translation};
use crate::decode::{self, CWP_EQUAL, CWP_WEIGHTING_FACTOR, emulated_axis};
use crate::headers::{NUM_REF_FRAMES, REFS_PER_FRAME};
use crate::mc;
use crate::pixel::{BitDepth, BitDepth8, BitDepth16, Pixel};

/// One logical input of the decoder's separable kernel, not a SIMD load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleTap {
    /// Coded reference coordinates including the decoded 8-aligned overhang.
    pub at: (u32, u32),
    /// Requested coordinates before edge extension, when different.
    pub extended_from: Option<(i32, i32)>,
    /// Signed horizontal and vertical coefficients. Each axis sums to 64
    /// for translation and 128 for affine prediction.
    /// A zero in either axis means the value does not affect the result.
    pub weights: [i16; 2],
}

/// Edge extension is applied independently of the selected filter.
/// Even a zero-weight read must resolve to a sample of the right depth.
#[inline]
pub(super) fn load_tap<BD: BitDepth>(
    bd: BD,
    read: &mut impl FnMut(SampleTap) -> Option<u16>,
    bounds: [[u32; 2]; 2],
    [x, y]: [i32; 2],
    weights: [i16; 2],
) -> Option<BD::Pixel> {
    let clip = |pos: i32, [lo, hi]: [u32; 2]| {
        lo + emulated_axis(pos - lo as i32, (hi - lo) as usize) as u32
    };
    let u = clip(x, bounds[0]);
    let v = clip(y, bounds[1]);
    let value = read(SampleTap {
        at: (u, v),
        extended_from: ((u as i32, v as i32) != (x, y)).then_some((x, y)),
        weights,
    })?;
    (i32::from(value) <= bd.bitdepth_max()).then(|| BD::Pixel::from_i32(i32::from(value)))
}

/// Actual per-plane blend in AV2 §7.13.3.14.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompoundBlend {
    EqualAverage,
    /// Weight of this input in halves (0, 1, or 2). An implicit mask
    /// can give both inputs equal weights, including outside both pictures.
    ImplicitMask {
        weight: u8,
    },
    /// Luma-derived difference mask (§§7.13.3.28, 7.13.3.30), weight in
    /// sixty-fourths. Both luma inputs determine the mask even at 0/64.
    /// A zero-weight chroma input is read but does not affect the result.
    /// Both inputs report the same inversion flag (mask_type).
    DifferenceMask {
        weight: u8,
        inverted: bool,
    },
    /// Wedge weight in sixty-fourths after component subsampling and
    /// reference ordering (§§7.13.3.27, 7.13.3.30). Both inputs report
    /// the same WedgeIndex and wedge_sign. No luma pixels are inputs to
    /// the fixed mask. A zero-weight input is loaded only.
    WedgeMask {
        weight: u8,
        index: u8,
        inverted: bool,
    },
    /// Signed weight of this input in sixteenths. In skip mode the
    /// selected motion candidate supplies the weight instead of cwp_idx.
    Cwp {
        weight: i8,
        inherited: bool,
    },
}

/// The effective weights are known only after both inputs are prepared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompoundSample {
    pub value: u16,
    /// Per-input blend in reference order.
    pub inputs: [CompoundBlend; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlendPlan {
    EqualAverage,
    // Keep a compound warp distinct from a pair of translations. Both
    // inputs must describe the same ordered local references and plane.
    WarpAverage {
        pair: WarpPair,
        plane: u8,
    },
    ImplicitMask {
        first: u8,
    },
    Cwp {
        first: i8,
        inherited: bool,
    },
    DifferenceMask {
        inverted: bool,
        plane: MaskPlane,
        warp: Option<WarpPair>,
    },
    WedgeMask {
        index: u8,
        inverted: bool,
        mask: u8,
        plane: u8,
        warp: Option<WarpPair>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskPlane {
    Luma,
    Cb444,
    Cr444,
    Cb422,
    Cr422,
    Cb420,
    Cr420,
}

/// Coded luma coordinates for one chroma difference mask, in row-major
/// order. A plane requires zero, one, two or four positions (§7.13.3.30).
#[derive(Clone, Debug, Default)]
pub struct MaskLumaPoints {
    origin: [u32; 2],
    width: u32,
    indices: std::ops::Range<u32>,
}

impl Iterator for MaskLumaPoints {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        let i = self.indices.next()?;
        Some((
            self.origin[0] + i % self.width,
            self.origin[1] + i / self.width,
        ))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl ExactSizeIterator for MaskLumaPoints {}

impl BlendPlan {
    fn masked(
        block: &Block,
        plane: usize,
        point: [u32; 2],
        sub: [i32; 2],
        warp: Option<WarpPair>,
    ) -> Option<Self> {
        let code = block.blend_parameter;
        if block.difference_mask() {
            return Some(Self::DifferenceMask {
                inverted: code != 0,
                warp,
                plane: match (plane, sub) {
                    (0, [0, 0]) => MaskPlane::Luma,
                    (1, [0, 0]) => MaskPlane::Cb444,
                    (2, [0, 0]) => MaskPlane::Cr444,
                    (1, [1, 0]) => MaskPlane::Cb422,
                    (2, [1, 0]) => MaskPlane::Cr422,
                    (1, [1, 1]) => MaskPlane::Cb420,
                    (2, [1, 1]) => MaskPlane::Cr420,
                    _ => return None,
                },
            });
        }
        let index = code.unsigned_abs().checked_sub(super::WEDGE_BIAS)?;
        let local = [
            point[0].checked_sub(block.x >> sub[0])?,
            point[1].checked_sub(block.y >> sub[1])?,
        ];
        let mask =
            crate::wedge::masks().wedge_sample([block.width, block.height], index, sub, local)?;
        Some(Self::WedgeMask {
            index,
            inverted: code < 0,
            mask,
            plane: plane as u8,
            warp,
        })
    }

    // A chroma sample consumes 1, 2 or 4 distinct luma masks (§7.13.3.30).
    fn mask_size(self) -> [u32; 2] {
        use MaskPlane::*;
        match self {
            Self::DifferenceMask { plane, .. } => match plane {
                Luma => [0, 0],
                Cb444 | Cr444 => [1, 1],
                Cb422 | Cr422 => [2, 1],
                Cb420 | Cr420 => [2, 2],
            },
            _ => [0, 0],
        }
    }

    fn mask_points(self, at: [u16; 2]) -> MaskLumaPoints {
        let [x, y] = at.map(u32::from);
        let [w, h] = self.mask_size();
        MaskLumaPoints {
            origin: [x * w, y * h],
            width: w,
            indices: 0..w * h,
        }
    }
}

/// Scaled translation (§7.13.3.17). Sizes of pictures are unpadded luma
/// dimensions. The prediction and its reference grid use the selected plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaledGrid {
    pub current_size: [u32; 2],
    pub reference_size: [u32; 2],
    pub block_origin: [u32; 2],
    pub block_size: [u32; 2],
    /// Signed reference position of the block origin, including the
    /// phase rounding bias, in 1/1024 of a reference plane sample.
    pub start_1024: [i32; 2],
    /// Advance per output sample in the same units.
    pub step_1024: [u16; 2],
}

/// Self-contained input geometry. This does not retain a picture or block map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePlan {
    bit_depth: u8,
    leg: Option<u8>,
    blend: BlendPlan,
    // AV2 frame_width_bits_minus_1 and frame_height_bits_minus_1 are four-bit fields.
    at: [u16; 2],
    source: u8,
    origin: [i32; 2],
    phase: [u8; 2],
    extent: [u32; 2],
    scaled: Option<ScaledGrid>,
    filter: Option<FilterMode>,
    taps: [Option<[i8; 8]>; 2],
}

const _: () = assert!(NUM_REF_FRAMES * REFS_PER_FRAME <= u8::MAX as usize + 1);

// Bind the local selection and its DPB slot in one byte.
fn source_key(reference: BlockReference) -> Option<u8> {
    u8::try_from(usize::from(reference.slot) * REFS_PER_FRAME + usize::from(reference.ref_idx)).ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarpPair {
    sources: [u8; 2],
    binding: Option<WarpBinding>,
}

// The transform, actual translation and their grids must agree even when
// two different predictions use the same ranked references and DPB slots.
// This is per-query state, never retained in the leaf or the frame map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarpBinding {
    models: WarpModels,
    subsampling: [u8; 2],
    block: [u32; 4],
    current: [u32; 2],
    references: [[u32; 2]; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarpModels {
    Warps {
        sources: [AffineSource; 2],
        matrices: [[i32; 6]; 2],
    },
    Mixed {
        matrix: [i32; 6],
        translation: Translation,
        filter: FilterMode,
        warp_list: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WarpInput {
    pub(super) leg: u8,
    at: [u16; 2],
    source: u8,
    blend: BlendPlan,
}

impl WarpInput {
    pub(super) fn new(
        block: &Block,
        plane: usize,
        [x, y]: [u32; 2],
        sub: [i32; 2],
        leg: u8,
    ) -> Option<Self> {
        let [a, b] = block.references;
        let pair = WarpPair {
            sources: [source_key(a?)?, source_key(b?)?],
            binding: None,
        };
        let blend = if block.blend_parameter == super::WARP_AVERAGE {
            BlendPlan::WarpAverage {
                pair,
                plane: plane as u8,
            }
        } else {
            BlendPlan::masked(block, plane, [x, y], sub, Some(pair))?
        };
        Some(Self {
            leg,
            at: [u16::try_from(x).ok()?, u16::try_from(y).ok()?],
            source: pair.sources[usize::from(leg)],
            blend,
        })
    }

    pub(super) fn mask_luma_points(self) -> MaskLumaPoints {
        self.blend.mask_points(self.at)
    }

    // Compare the luma-space models and grids, not the per-plane filter
    // branch, which can legitimately differ between luma and chroma.
    pub(super) fn bind_warps(
        &mut self,
        map: &BlockMap,
        block: &Block,
        sources: [AffineSource; 2],
        matrices: [[i32; 6]; 2],
    ) -> Option<()> {
        self.bind(map, block, WarpModels::Warps { sources, matrices })
    }

    pub(super) fn bind_translation(
        &mut self,
        map: &BlockMap,
        block: &Block,
        matrix: [i32; 6],
    ) -> Option<()> {
        self.bind(
            map,
            block,
            WarpModels::Mixed {
                matrix,
                translation: block.references[usize::from(1 - self.leg)]?.translation?,
                filter: block.interpolation_filter?,
                warp_list: self.leg,
            },
        )
    }

    fn bind(&mut self, map: &BlockMap, block: &Block, models: WarpModels) -> Option<()> {
        let current = [map.coded_width, map.coded_height];
        let size = |r: BlockReference| {
            if r.scaled {
                map.storage
                    .scaled_sizes
                    .get(usize::from(r.ref_idx))
                    .copied()
            } else {
                Some(current)
            }
        };
        let [a, b] = block.references;
        let pair = match &mut self.blend {
            BlendPlan::WarpAverage { pair, .. }
            | BlendPlan::DifferenceMask {
                warp: Some(pair), ..
            }
            | BlendPlan::WedgeMask {
                warp: Some(pair), ..
            } => pair,
            _ => return None,
        };
        pair.binding = Some(WarpBinding {
            models,
            subsampling: [map.sampling.ss_hor, map.sampling.ss_ver],
            block: [block.x, block.y, block.width, block.height],
            current,
            references: [size(a?)?, size(b?)?],
        });
        Some(())
    }

    pub(super) fn prepare(self, raw: i16, bit_depth: u8) -> PreparedSample {
        PreparedSample {
            raw,
            at: self.at,
            source: self.source,
            bit_depth,
            leg: self.leg,
            blend: self.blend,
        }
    }
}

impl SamplePlan {
    /// Maximum AV2 luma prediction side, including split kernel calls.
    pub const MAX_FRACTIONAL_LUMA_SIDE: u32 = 256;
    /// Maximum wedge side (§5.20.7.16, Wedge_Bits).
    pub const MAX_WEDGE_LUMA_SIDE: u32 = 64;

    pub(super) fn new(
        map: &BlockMap,
        block: &Block,
        plane: usize,
        point: [u32; 2],
        sub: [i32; 2],
        leg: Option<u8>,
        mixed: Option<&WarpInput>,
    ) -> Option<Self> {
        let reference = block.references[usize::from(leg.unwrap_or(0))]?;
        let mv = reference.translation?;
        let delta = [mv.dx_8, mv.dy_8];
        let [w, h] = [block.width >> sub[0], block.height >> sub[1]];
        let mut origin = [0; 2];
        let mut phase = [0; 2];
        let mut extent = [0; 2];
        let scaled = if reference.scaled {
            let mut grid = ScaledGrid {
                current_size: [map.coded_width, map.coded_height],
                reference_size: map.storage.scaled_sizes[reference.ref_idx as usize],
                block_origin: [block.x >> sub[0], block.y >> sub[1]],
                block_size: [w, h],
                start_1024: [0; 2],
                step_1024: [0; 2],
            };
            for i in 0..2 {
                let current = i32::try_from(grid.current_size[i]).ok()?;
                let size = i32::try_from(grid.reference_size[i]).ok()?;
                let offset = point[i].checked_sub(grid.block_origin[i])?;
                if current == 0 || size == 0 || offset >= grid.block_size[i] {
                    return None;
                }
                let svc = decode::scaled_motion(size, current);
                grid.start_1024[i] =
                    decode::scaled_start(grid.block_origin[i] as i32, delta[i], sub[i], svc.scale);
                grid.step_1024[i] = u16::try_from(svc.step).ok()?;
                let q = grid.start_1024[i].checked_add(svc.step * offset as i32)?;
                origin[i] = q >> 10;
                phase[i] = ((q >> 6) & 15) as u8;
                extent[i] = decode::ref_axis_extent(size, sub[i]) as u32;
            }
            Some(grid)
        } else {
            // The index spans exactly fc.bw * fc.bh, including padding.
            let width = map.storage.stride;
            let height = map.storage.cells.len() / width;
            for i in 0..2 {
                let (start, frac) = decode::unscaled_axis(point[i] as i32, delta[i], sub[i]);
                origin[i] = start;
                phase[i] = frac as u8;
                extent[i] = u32::try_from((4 * [width, height][i]) >> sub[i]).ok()?;
            }
            None
        };
        let filter = if scaled.is_none() && phase == [0, 0] {
            None
        } else {
            // §7.13.3.18 substitutes filters only for axes <= 4 samples.
            // Every split unit is at least 32 samples even on chroma.
            Some(block.interpolation_filter?)
        };
        let taps = match filter {
            None | Some(FilterMode::Bilinear) => [None; 2],
            Some(FilterMode::Switchable) => return None,
            Some(mode) => [
                mc::get_h_filter(i32::from(phase[0]), mode as i32, w as usize),
                mc::get_v_filter(i32::from(phase[1]), mode as i32, h as usize),
            ],
        };
        let blend = match (block.prediction, block.blend_parameter) {
            (Prediction::Masked, _) => BlendPlan::masked(block, plane, point, sub, None)?,
            (Prediction::Warp, _) => mixed?.blend,
            (Prediction::Inter, CWP_EQUAL) => BlendPlan::EqualAverage,
            (Prediction::Inter, first)
                if leg.is_some() && CWP_WEIGHTING_FACTOR.iter().any(|row| row.contains(&first)) =>
            {
                BlendPlan::Cwp {
                    first,
                    inherited: block.skip_mode,
                }
            }
            _ => return None,
        };
        Some(Self {
            bit_depth: map.sampling.bit_depth,
            scaled,
            leg,
            blend,
            at: [u16::try_from(point[0]).ok()?, u16::try_from(point[1]).ok()?],
            source: source_key(reference)?,
            origin,
            phase,
            extent,
            filter,
            taps,
        })
    }

    /// Actual per-leaf selection. None for an unscaled integer copy, never
    /// Switchable. Scaled kernels also run at zero phase.
    /// The returned tap weights reflect any narrow-block substitution.
    pub fn filter(&self) -> Option<FilterMode> {
        self.filter
    }

    /// Present for each scaled input, even at phase zero.
    pub fn scaled_grid(&self) -> Option<ScaledGrid> {
        self.scaled
    }

    /// Reference order (0 or 1), None for a single prediction.
    pub fn ref_list(&self) -> Option<u8> {
        self.leg
    }

    /// Extra coded luma positions for a chroma difference mask, in row-major
    /// order. Empty for all other plans. For each point, prepare both luma
    /// inputs from the same map using the original compound or mixed query
    /// on plane 0. Points outside the coded picture cannot be verified.
    pub fn mask_luma_points(&self) -> MaskLumaPoints {
        self.blend.mask_points(self.at)
    }

    pub(super) fn apply_implicit_mask(&mut self, other: &mut Self) {
        // RefStart + sample offset precedes FIR support and edge extension.
        // Use the same plane-local mask generator as the MC branch.
        let [width, height] = self.reference_extent();
        let mut mask = [0];
        crate::recon::gen_mask(
            &mut mask,
            1,
            1,
            1,
            self.origin[0],
            self.origin[1],
            other.origin[0],
            other.origin[1],
            width,
            height,
        );
        self.blend = BlendPlan::ImplicitMask {
            first: mask[0] / 32,
        };
        other.blend = self.blend;
    }

    /// Horizontal and vertical phases in sixteenths of a component sample.
    pub fn phase(&self) -> [u8; 2] {
        self.phase
    }

    /// Coded reference plane extent used for edge extension, including
    /// padding to the decoder's 8-aligned luma grid.
    pub fn reference_extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Number of calls to the reader on success, including zero weights.
    pub fn tap_count(&self) -> usize {
        self.axis(0).len() * self.axis(1).len()
    }

    fn axis(&self, i: usize) -> Axis {
        if let Some(f) = self.taps[i] {
            Axis::Eight(f.map(i16::from))
        } else if self.phase[i] != 0
            || self.scaled.is_some() && self.filter == Some(FilterMode::Bilinear)
        {
            // Apply the decoder's bilinear primitive to two impulses,
            // normalizing its 4-bit coefficients to the 8-tap scale.
            let m = i32::from(self.phase[i]);
            Axis::Two([mc::bilin(4, 0, m) as i16, mc::bilin(0, 4, m) as i16])
        } else if self.scaled.is_some() && i == 1 {
            // The scaled ring always fills eight rows, even when the
            // output selects only row 3. Horizontal phase zero reads one.
            Axis::Eight([0, 0, 0, 64, 0, 0, 0, 0])
        } else {
            Axis::One(64)
        }
    }

    /// Replay one sample using the decoder's actual filters, rounding and
    /// clipping. Supply values from the indicated source plane in row-major
    /// order. Missing or out-of-range input stops the query and returns None.
    /// A compound input has no independent rounded result.
    pub fn predict(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<u16> {
        if self.leg.is_some() {
            return None;
        }
        match self.bit_depth {
            8 => self.predict_with(BitDepth8, read),
            10 => self.predict_with(BitDepth16::new(10), read),
            _ => None,
        }
    }

    /// Unrounded input for [PreparedSample::combine]. Only plans from
    /// [super::BlockMap::compound_at] or [super::BlockMap::mixed_affine_at]
    /// can be used for this operation.
    pub fn prepare(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<PreparedSample> {
        let leg = self.leg?;
        match self.bit_depth {
            8 => self.prepare_with(BitDepth8, leg, read),
            10 => self.prepare_with(BitDepth16::new(10), leg, read),
            _ => None,
        }
    }

    fn load<BD: BitDepth>(
        &self,
        bd: BD,
        read: impl FnMut(SampleTap) -> Option<u16>,
    ) -> Option<([BD::Pixel; 64], usize, usize)> {
        load_inputs(
            bd,
            read,
            self.extent.map(|v| [0, v]),
            self.origin,
            [self.axis(0), self.axis(1)],
        )
    }

    fn predict_with<BD: BitDepth>(
        &self,
        bd: BD,
        read: impl FnMut(SampleTap) -> Option<u16>,
    ) -> Option<u16> {
        let (src, off, stride) = self.load(bd, read)?;
        let mut dst = [BD::Pixel::default()];
        if let Some(grid) = self.scaled {
            // Only the upper four fractional bits select a kernel. One
            // output starts at its own integer anchor in the input window.
            let [mx, my] = self.phase.map(|v| i32::from(v) << 6);
            let [dx, dy] = grid.step_1024.map(i32::from);
            let mode = self.filter?;
            if mode == FilterMode::Bilinear {
                mc::put_bilin_scaled(
                    bd,
                    &mut dst,
                    1,
                    &src,
                    off,
                    stride as isize,
                    1,
                    1,
                    mx,
                    my,
                    dx,
                    dy,
                );
            } else {
                mc::put_8tap_scaled_unit(
                    bd,
                    &mut dst,
                    1,
                    &src,
                    off,
                    stride as isize,
                    1,
                    1,
                    mx,
                    my,
                    dx,
                    dy,
                    mode as i32,
                    grid.block_size.map(|v| v as usize),
                );
            }
            return Some(dst[0].as_u16());
        }
        match self.filter {
            None => return Some(src[0].as_u16()),
            Some(FilterMode::Bilinear) => {
                let [mx, my] = self.phase.map(i32::from);
                mc::put_bilin(bd, &mut dst, 1, &src, stride, 1, 1, mx, my);
            }
            Some(mode) => {
                mc::put_8tap_filtered(
                    bd,
                    &mut dst,
                    1,
                    &src,
                    off,
                    stride,
                    1,
                    1,
                    mode as i32,
                    self.taps[0],
                    self.taps[1],
                );
            }
        }
        Some(dst[0].as_u16())
    }

    fn prepare_with<BD: BitDepth>(
        &self,
        bd: BD,
        leg: u8,
        read: impl FnMut(SampleTap) -> Option<u16>,
    ) -> Option<PreparedSample> {
        let (src, off, stride) = self.load(bd, read)?;
        let mut tmp = [0i16];
        match (self.scaled, self.filter) {
            (Some(grid), mode) => {
                // Preserve each input's intermediate precision. A rounded
                // put followed by averaging would lose the low bits.
                let [mx, my] = self.phase.map(|v| i32::from(v) << 6);
                let [dx, dy] = grid.step_1024.map(i32::from);
                let mode = mode?;
                if mode == FilterMode::Bilinear {
                    mc::prep_bilin_scaled(
                        bd,
                        &mut tmp,
                        1,
                        &src,
                        off,
                        stride as isize,
                        1,
                        1,
                        mx,
                        my,
                        dx,
                        dy,
                    );
                } else {
                    mc::prep_8tap_scaled_unit(
                        bd,
                        &mut tmp,
                        1,
                        &src,
                        off,
                        stride as isize,
                        1,
                        1,
                        mx,
                        my,
                        dx,
                        dy,
                        mode as i32,
                        grid.block_size.map(|v| v as usize),
                    );
                }
            }
            (None, None) => mc::prep(bd, &mut tmp, 1, &src, stride, 1, 1),
            (None, Some(FilterMode::Bilinear)) => {
                let [mx, my] = self.phase.map(i32::from);
                mc::prep_bilin(bd, &mut tmp, 1, &src, stride, 1, 1, mx, my);
            }
            (None, Some(mode)) => mc::prep_8tap_filtered(
                bd,
                &mut tmp,
                1,
                &src,
                off,
                stride,
                1,
                1,
                mode as i32,
                self.taps[0],
                self.taps[1],
            ),
        }
        Some(PreparedSample {
            raw: tmp[0],
            at: self.at,
            source: self.source,
            bit_depth: self.bit_depth,
            leg,
            blend: self.blend,
        })
    }
}

/// One high-precision input of a compound prediction (§7.13.3.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedSample {
    raw: i16,
    at: [u16; 2],
    source: u8,
    bit_depth: u8,
    leg: u8,
    blend: BlendPlan,
}

impl PreparedSample {
    /// Signed prediction before final rounding and clipping, with the
    /// decoder's internal storage bias removed.
    pub fn interpolated(self) -> i32 {
        i32::from(self.raw)
            + if self.bit_depth == 8 {
                mc::prep_bias(BitDepth8)
            } else {
                mc::prep_bias(BitDepth16::new(10))
            }
    }

    pub fn fractional_bits(self) -> u8 {
        if self.bit_depth == 8 {
            mc::intermediate_bits(BitDepth8) as u8
        } else {
            mc::intermediate_bits(BitDepth16::new(10)) as u8
        }
    }

    /// Supply both prepared inputs of the same sample in reference order.
    /// Returns None when either plan's `mask_luma_points()` is nonempty.
    pub fn combine(self, other: Self) -> Option<CompoundSample> {
        self.combine_checked(other, &[])
    }

    /// Apply the chroma difference mask derived from exactly the luma pairs
    /// in [SamplePlan::mask_luma_points] or [super::AffinePlan::mask_luma_points]
    /// order. Use one map and its original references for all inputs.
    /// Both luma legs are needed even at 0/64.
    pub fn combine_with_luma(self, other: Self, luma: &[[Self; 2]]) -> Option<CompoundSample> {
        if luma.is_empty() {
            return None;
        }
        self.combine_checked(other, luma)
    }

    fn paired(self, other: Self) -> bool {
        (self.leg, other.leg) == (0, 1)
            && self.bit_depth == other.bit_depth
            && self.at == other.at
            && self.blend == other.blend
    }

    fn combine_checked(self, other: Self, luma: &[[Self; 2]]) -> Option<CompoundSample> {
        if !self.paired(other) || self.blend.mask_points(self.at).len() != luma.len() {
            return None;
        }
        match self.bit_depth {
            8 => self.combine_with(BitDepth8, other, luma),
            10 => self.combine_with(BitDepth16::new(10), other, luma),
            _ => None,
        }
    }

    fn combine_with<BD: BitDepth>(
        self,
        bd: BD,
        other: Self,
        luma: &[[Self; 2]],
    ) -> Option<CompoundSample> {
        let mut dst = [BD::Pixel::default(); 4];
        let (a, b) = ([self.raw], [other.raw]);
        let inputs = match self.blend {
            BlendPlan::ImplicitMask { first } => {
                mc::mask_fn(bd, &mut dst, 1, &a, &b, 1, 1, &[first * 32]);
                [first, 2 - first].map(|weight| CompoundBlend::ImplicitMask { weight })
            }
            BlendPlan::Cwp { first, inherited } => {
                mc::w_avg(bd, &mut dst, 1, &a, &b, 1, 1, i32::from(first));
                [first, 16 - first].map(|weight| CompoundBlend::Cwp { weight, inherited })
            }
            BlendPlan::EqualAverage | BlendPlan::WarpAverage { .. } => {
                mc::avg(bd, &mut dst, 1, &a, &b, 1, 1);
                [CompoundBlend::EqualAverage; 2]
            }
            BlendPlan::WedgeMask {
                index,
                inverted,
                mask,
                ..
            } => {
                let (x, y) = if inverted { (&b, &a) } else { (&a, &b) };
                mc::mask_fn(bd, &mut dst, 1, x, y, 1, 1, &[mask]);
                let first = if inverted { 64 - mask } else { mask };
                [first, 64 - first].map(|weight| CompoundBlend::WedgeMask {
                    weight,
                    index,
                    inverted,
                })
            }
            BlendPlan::DifferenceMask { inverted, warp, .. } => {
                let mut p = [self.raw; 4];
                let mut q = [other.raw; 4];
                for (i, (at, &[x, y])) in self.blend.mask_points(self.at).zip(luma).enumerate() {
                    if !x.paired(y)
                        || x.bit_depth != self.bit_depth
                        || [x.source, y.source] != [self.source, other.source]
                        || x.at.map(u32::from) != [at.0, at.1]
                        || x.blend
                            != (BlendPlan::DifferenceMask {
                                inverted,
                                plane: MaskPlane::Luma,
                                warp,
                            })
                    {
                        return None;
                    }
                    p[i] = x.raw;
                    q[i] = y.raw;
                }
                // Reproduce the luma MC operand order and the decoder's
                // sign-aware mask subsampling. Rounding before inversion
                // would differ on ties. For luma retain the individual mask.
                let (x, y) = if inverted { (&q, &p) } else { (&p, &q) };
                let [w, h] = self.blend.mask_size().map(|n| n.max(1) as usize);
                let mut mask = [0];
                mc::w_mask(
                    bd,
                    &mut dst,
                    w,
                    x,
                    y,
                    w,
                    h,
                    &mut mask,
                    1,
                    i32::from(inverted),
                    w == 2,
                    h == 2,
                );
                if !luma.is_empty() {
                    let (x, y) = if inverted { (&b, &a) } else { (&a, &b) };
                    mc::mask_fn(bd, &mut dst, 1, x, y, 1, 1, &mask);
                }
                let first = if inverted { 64 - mask[0] } else { mask[0] };
                [first, 64 - first].map(|weight| CompoundBlend::DifferenceMask { weight, inverted })
            }
        };
        Some(CompoundSample {
            value: dst[0].as_u16(),
            inputs,
        })
    }
}

pub(super) fn load_inputs<BD: BitDepth>(
    bd: BD,
    mut read: impl FnMut(SampleTap) -> Option<u16>,
    bounds: [[u32; 2]; 2],
    origin: [i32; 2],
    [horizontal, vertical]: [Axis; 2],
) -> Option<([BD::Pixel; 64], usize, usize)> {
    let mut src = [BD::Pixel::default(); 64];
    let mut inputs = src.iter_mut();
    for (j, &wy) in vertical.weights().iter().enumerate() {
        let y = origin[1] + j as i32 - vertical.before();
        for (i, &wx) in horizontal.weights().iter().enumerate() {
            let x = origin[0] + i as i32 - horizontal.before();
            *inputs.next()? = load_tap(bd, &mut read, bounds, [x, y], [wx, wy])?;
        }
    }
    let stride = horizontal.len();
    let off = horizontal.before() as usize + stride * vertical.before() as usize;
    Some((src, off, stride))
}

pub(super) enum Axis {
    One(i16),
    Two([i16; 2]),
    Eight([i16; 8]),
}

impl Axis {
    fn weights(&self) -> &[i16] {
        match self {
            Self::One(value) => std::slice::from_ref(value),
            Self::Two(pair) => pair,
            Self::Eight(taps) => taps,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.weights().len()
    }

    fn before(&self) -> i32 {
        if matches!(self, Self::Eight(_)) { 3 } else { 0 }
    }
}

#[test]
fn signed_cwp_extrapolates_before_clipping() {
    for bit_depth in [8, 10] {
        let max = (1 << bit_depth) - 1;
        let sample = |leg, weight, value: i32| PreparedSample {
            bit_depth,
            leg,
            at: [0; 2],
            source: leg,
            raw: ((value << 4)
                - if bit_depth == 8 {
                    0
                } else {
                    mc::prep_bias(BitDepth16::new(10))
                }) as i16,
            blend: BlendPlan::Cwp {
                first: weight,
                inherited: false,
            },
        };
        for (x, y, expected) in [(88, 115, 122), (max, 0, 0), (0, max, max)] {
            let a = sample(0, -4, x);
            let b = sample(1, -4, y);
            let c = sample(0, 20, y);
            let d = sample(1, 20, x);
            assert_eq!(a.combine(b).unwrap().value, expected as u16);
            assert_eq!(c.combine(d).unwrap().value, a.combine(b).unwrap().value);
            assert_eq!(a.combine(d), None);
        }
    }
}

#[test]
fn saturated_difference_mask_still_reads_both_predictors() {
    let mode = FilterMode::Sharp8Tap;
    for bit_depth in [8, 10] {
        let max = (1 << bit_depth) - 1;
        let pair = |inverted| {
            [0, 1].map(|leg| {
                let plan = SamplePlan {
                    bit_depth,
                    scaled: None,
                    leg: Some(leg),
                    blend: BlendPlan::DifferenceMask {
                        inverted,
                        plane: MaskPlane::Luma,
                        warp: None,
                    },
                    at: [0; 2],
                    source: leg,
                    origin: [3, 0],
                    phase: [8, 0],
                    extent: [8, 8],
                    filter: Some(mode),
                    taps: [mc::get_h_filter(8, mode as i32, 8), None],
                };
                // Opposite high-contrast patterns overshoot the pixel
                // range in both directions before the final clipping.
                assert_eq!(plan.prepare(|tap| (tap.at.0 != 7).then_some(max)), None);
                let mut reads = 0;
                let prepared = plan
                    .prepare(|tap| {
                        reads += 1;
                        Some(if (tap.weights[0] > 0) == (leg == 0) {
                            max
                        } else {
                            0
                        })
                    })
                    .unwrap();
                assert_eq!(reads, 8);
                prepared
            })
        };
        let [a, b] = pair(false);
        let [c, d] = pair(true);
        assert!(a.interpolated() > i32::from(max) << 4 && b.interpolated() < 0);
        assert_eq!(a.combine(d), None);
        for ([x, y], inverted, first, value) in [([a, b], false, 64, max), ([c, d], true, 0, 0)] {
            let sample = x.combine(y).unwrap();
            assert_eq!(sample.value, value);
            assert_eq!(
                sample.inputs,
                [first, 64 - first]
                    .map(|weight| CompoundBlend::DifferenceMask { weight, inverted })
            );
            for plane in [MaskPlane::Cb444, MaskPlane::Cr422, MaskPlane::Cb420] {
                let blend = BlendPlan::DifferenceMask {
                    inverted,
                    plane,
                    warp: None,
                };
                let luma: Vec<_> = blend
                    .mask_points([0; 2])
                    .map(|(u, v)| {
                        [x, y].map(|s| PreparedSample {
                            at: [u as u16, v as u16],
                            ..s
                        })
                    })
                    .collect();
                let [u, v] = [x, y].map(|s| PreparedSample { blend, ..s });
                assert_eq!(u.combine(v), None);
                assert_eq!(u.combine_with_luma(v, &luma), Some(sample));
                assert_eq!(u.combine_with_luma(v, &luma[1..]), None);
                assert_eq!(u.combine_with_luma(v, &[[u, v]]), None);
                assert_eq!(
                    u.combine_with_luma(PreparedSample { source: 2, ..v }, &luma),
                    None
                );
            }
        }
    }
}

#[test]
fn scaled_bilinear_loads_the_full_window_including_zero_phase() {
    for (phase, expected) in [([0, 0], 100), ([0, 12], 700), ([4, 0], 125), ([4, 12], 725)] {
        let plan = SamplePlan {
            bit_depth: 10,
            at: [0; 2],
            source: 0,
            scaled: Some(ScaledGrid {
                current_size: [64, 56],
                reference_size: [43, 37],
                block_origin: [0; 2],
                block_size: [16; 2],
                start_1024: phase.map(|p| i32::from(p) << 6),
                step_1024: [688, 677],
            }),
            leg: None,
            blend: BlendPlan::EqualAverage,
            origin: [0, 0],
            phase,
            extent: [48, 40],
            filter: Some(FilterMode::Bilinear),
            taps: [None; 2],
        };
        let mut reads = 0;
        let sample = plan.predict(|tap| {
            let (x, y) = tap.at;
            assert_eq!(tap.weights[0] == 0, phase[0] == 0 && x == 1);
            assert_eq!(tap.weights[1] == 0, phase[1] == 0 && y == 1);
            reads += 1;
            Some((100 + 100 * x + 800 * y) as u16)
        });
        assert_eq!(sample, Some(expected));
        assert_eq!(reads, 4);
        let leg = SamplePlan {
            leg: Some(0),
            ..plan
        };
        let mut reads = 0;
        let prepared = leg
            .prepare(|tap| {
                let (x, y) = tap.at;
                reads += 1;
                Some((100 + 101 * x + 800 * y) as u16)
            })
            .unwrap();
        assert_eq!(reads, 4);
        assert_eq!(prepared.fractional_bits(), 4);
        assert_eq!(
            prepared.interpolated(),
            i32::from(expected) * 16 + i32::from(phase[0])
        );
        assert_eq!(leg.prepare(|tap| (tap.at != (1, 1)).then_some(100)), None);
    }
}

#[test]
fn bilinear_reads_only_two_positions_per_fractional_axis() {
    for (phase, weights, expected) in [
        ([4, 0], &[[48, 64], [16, 64]][..], 200),
        ([0, 12], &[[64, 16], [64, 48]][..], 700),
        ([4, 12], &[[48, 16], [16, 16], [48, 48], [16, 48]][..], 725),
    ] {
        let plan = SamplePlan {
            bit_depth: 10,
            at: [0; 2],
            source: 0,
            scaled: None,
            leg: None,
            blend: BlendPlan::EqualAverage,
            origin: [0, 0],
            phase,
            extent: [2, 2],
            filter: Some(FilterMode::Bilinear),
            taps: [None; 2],
        };
        let mut observed = Vec::new();
        let result = plan.predict(|tap| {
            observed.push(tap.weights);
            let (x, y) = tap.at;
            Some([[100, 500], [900, 900]][y as usize][x as usize])
        });
        assert_eq!(plan.tap_count(), weights.len());
        assert_eq!(observed, weights);
        assert_eq!(result, Some(expected));
        assert_eq!(plan.predict(|_| Some(1024)), None);
    }
}
