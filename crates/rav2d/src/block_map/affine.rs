//! One unblended, single-reference affine prediction (§7.13.3.19).

use super::{Block, BlockMap, Capture, Prediction, SampleTap};
use crate::headers::WarpedMotionParams;
use crate::pixel::{BitDepth, BitDepth8, BitDepth16, Pixel};
use crate::{decode, mc};

/// Origin of the matrix selected by the decoder for this prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineSource {
    Local,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Model {
    matrix: [i32; 6],
    shear: [i16; 4],
    source: AffineSource,
}

impl Capture {
    /// A split leaf keeps a single model. Do not mark a unit if the
    /// prediction it used cannot be represented by that model.
    pub(crate) fn affine(&mut self, wmp: &WarpedMotionParams, local: bool) -> bool {
        let Ok(builder) = &mut self.0 else {
            return false;
        };
        let model = Model {
            matrix: wmp.matrix,
            shear: wmp.abcd,
            source: if local {
                AffineSource::Local
            } else {
                AffineSource::Global
            },
        };
        *builder.model.get_or_insert(model) == model
    }
}

impl BlockMap {
    /// Actual 8x8 affine prediction at one coded component sample.
    /// Excludes extended warp, blended prediction, residuals and filtering.
    pub fn affine_at(&self, plane: usize, x: u32, y: u32) -> Option<(&Block, AffinePlan)> {
        let (block, sub, false, index) = self.observed(plane, x, y, None)? else {
            return None;
        };
        if block.prediction != Prediction::Warp {
            return None;
        }
        let models = &self.storage.affine;
        let i = models.binary_search_by_key(&index, |entry| entry.0).ok()?;
        let model = models[i].1;
        let mut unit = [0; 2];
        let mut point = [0; 2];
        for (axis, pos) in [x, y].into_iter().enumerate() {
            let start = [block.x, block.y][axis] >> sub[axis];
            let offset = pos.checked_sub(start)? & 7;
            unit[axis] = pos - offset;
            point[axis] = offset as i32;
        }
        let extent = [self.coded_width, self.coded_height];
        let extent =
            std::array::from_fn(|i| decode::ref_axis_extent(extent[i] as i32, sub[i]) as u32);
        let center = std::array::from_fn(|i| ((unit[i] + 4) << sub[i]) as i32);
        let (origin, phase) = decode::affine_grid(&model.matrix, &model.shear, center, sub);
        Some((
            block,
            AffinePlan {
                model,
                unit,
                point,
                extent,
                origin,
                phase,
                bit_depth: self.sampling.bit_depth,
            },
        ))
    }
}

/// Read-only inputs to the native 8x8 affine filter for one output sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinePlan {
    model: Model,
    unit: [u32; 2],
    point: [i32; 2],
    extent: [u32; 2],
    origin: [i32; 2],
    phase: [i32; 2],
    bit_depth: u8,
}

impl AffinePlan {
    pub fn source(&self) -> AffineSource {
        self.model.source
    }

    /// Selected Q16 matrix in AV2 warpParams order, before subsampling.
    pub fn matrix(&self) -> [i32; 6] {
        self.model.matrix
    }

    /// Reduced alpha, beta, gamma and delta from §7.13.3.21.
    pub fn shear(&self) -> [i16; 4] {
        self.model.shear
    }

    /// Origin of this 8x8 prediction unit in coded component samples.
    pub fn unit_origin(&self) -> [u32; 2] {
        self.unit
    }

    /// Reference plane dimensions including decoded MI padding.
    pub fn reference_extent(&self) -> [u32; 2] {
        self.extent
    }

    /// All eight rows of eight taps, including zero weights.
    pub fn tap_count(&self) -> usize {
        64
    }

    /// Supply one coded reference value per tap in row-major order. The
    /// horizontal phase can change on every row. Each axis sums to 128.
    pub fn predict(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<u16> {
        match self.bit_depth {
            8 => self.predict_with(BitDepth8, read),
            10 => self.predict_with(BitDepth16::new(10), read),
            _ => None,
        }
    }

    fn predict_with<BD: BitDepth>(
        &self,
        bd: BD,
        mut read: impl FnMut(SampleTap) -> Option<u16>,
    ) -> Option<u16> {
        let [x, y] = self.point;
        let [mx, my] = self.phase;
        let [a, b, c, d] = self.model.shear.map(i32::from);
        let [ox, oy] = self.origin;
        let ib = mc::intermediate_bits(bd);
        let vertical = mc::warp_filter(my + c * x + d * y);
        let mut mid = [0i16; 8];
        // This output only needs rows y..y+8 of the native 15x8
        // intermediate. Its horizontal phases include the top three taps.
        for (j, &wy) in vertical.iter().enumerate() {
            let row = y + j as i32;
            let horizontal = mc::warp_filter(mx + a * x + b * row);
            let mut src = [BD::Pixel::default(); 8];
            for (i, &wx) in horizontal.iter().enumerate() {
                let rx = ox + x + i as i32 - 3;
                let ry = oy + row - 3;
                src[i] = super::sample::load_tap(bd, &mut read, self.extent, [rx, ry], [wx, wy])?;
            }
            mid[j] = mc::warp_horizontal(&src, 3, horizontal, ib);
        }
        Some(mc::warp_vertical(bd, &mid, 3, vertical, 1, ib).as_u16())
    }
}
