//! Single and compound affine predictions (§§7.13.3.14, 7.13.3.19–20).

use super::sample::{Axis, MaskLumaPoints, PreparedSample, WarpInput, load_inputs, load_tap};
use super::{Block, BlockMap, Capture, Prediction, SamplePlan, SampleTap};
use crate::headers::WarpedMotionParams;
use crate::levels::BlockSize;
use crate::pixel::{BitDepth, BitDepth8, BitDepth16, Pixel};
use crate::{decode, mc};

/// Origin of the matrix selected by the decoder for this prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineSource {
    Local,
    Global,
}

/// Filter actually used on the queried component. A single luma leaf
/// can use the 8x8 kernel on Y and the extended kernel on U and V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpKernel {
    /// Reduced alpha, beta, gamma and delta from §7.13.3.21.
    Affine8x8 { shear: [i16; 4] },
    /// §7.13.3.20. Per-sample phases in sixty-fourths and half-open
    /// reference bounds [[left, right], [top, bottom]] in component units.
    /// Step is 1024 on both axes for an unscaled reference.
    Extended4x4 {
        phase_64: [u8; 2],
        bounds: [[u32; 2]; 2],
        step_1024: [u16; 2],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Branch {
    Affine,
    Extended(BlockSize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Model {
    matrix: [i32; 6],
    shear: [i16; 4],
    source: AffineSource,
    // Retain the actual MC subdivision in the existing model padding.
    branches: [Option<Branch>; 2],
}

const _: () = assert!(size_of::<Model>() <= 36);

impl Capture {
    // Record dispatch explicitly. Absence of a captured warp model alone
    // never establishes that the other leg used translation.
    pub(crate) fn warp_pair(&mut self, selected: [bool; 2]) -> bool {
        let Ok(builder) = &mut self.0 else {
            return false;
        };
        *builder.warp_pair.get_or_insert(selected) == selected
    }

    /// A split leaf keeps one matrix per list. Each component must consistently
    /// use one kind of filter and the same MC chunk geometry.
    pub(crate) fn warp(
        &mut self,
        list: usize,
        wmp: &WarpedMotionParams,
        local: bool,
        plane: usize,
        affine: bool,
        bs: BlockSize,
    ) -> bool {
        let Ok(builder) = &mut self.0 else {
            return false;
        };
        let source = if local {
            AffineSource::Local
        } else {
            AffineSource::Global
        };
        let model = builder.models[list].get_or_insert(Model {
            matrix: wmp.matrix,
            shear: wmp.abcd,
            source,
            branches: [None; 2],
        });
        let branch = if affine {
            Branch::Affine
        } else {
            Branch::Extended(bs)
        };
        model.matrix == wmp.matrix
            && model.shear == wmp.abcd
            && model.source == source
            && *model.branches[plane].get_or_insert(branch) == branch
    }
}

impl BlockMap {
    /// Actual affine or extended prediction at one coded component sample.
    /// Excludes blended prediction, residuals and filtering.
    pub fn affine_at(&self, plane: usize, x: u32, y: u32) -> Option<(&Block, AffinePlan)> {
        self.warp_at(plane, x, y, None)
    }

    /// Two observed warps with averaging, a wedge or a difference mask.
    /// Each leg can use a different matrix, kernel and grid. Prepare both
    /// in list order, even for a zero weight. For a chroma difference mask
    /// also prepare both legs at each [AffinePlan::mask_luma_points] position.
    pub fn compound_affine_at(
        &self,
        plane: usize,
        x: u32,
        y: u32,
    ) -> Option<(&Block, [AffinePlan; 2])> {
        let (block, a) = self.warp_at(plane, x, y, Some(0))?;
        let (_, b) = self.warp_at(plane, x, y, Some(1))?;
        let mut plans = [a, b];
        if block.difference_mask() {
            for plan in &mut plans {
                plan.compound.as_mut()?.bind_warps(
                    self,
                    block,
                    [a.source, b.source],
                    [a.matrix, b.matrix],
                )?;
            }
        }
        Some((block, plans))
    }

    /// One translation and one global warp with averaging, a wedge or a
    /// difference mask. Plans are returned by kind. Use their ref_list()
    /// values to prepare both legs in the original reference order.
    /// Both plans return the same [MaskLumaPoints].
    pub fn mixed_affine_at(
        &self,
        plane: usize,
        x: u32,
        y: u32,
    ) -> Option<(&Block, SamplePlan, AffinePlan)> {
        let (block, sub, false, _) = self.observed(plane, x, y, Some(0))? else {
            return None;
        };
        let [a, b] = block.references;
        let list = match (a?.translation, b?.translation) {
            (Some(_), None) => 0,
            (None, Some(_)) => 1,
            _ => return None,
        };
        let (_, mut warp) = self.warp_at(plane, x, y, Some(1 - list))?;
        let input = warp.compound.as_mut()?;
        input.bind_translation(self, block, warp.matrix)?;
        let translation =
            SamplePlan::new(self, block, plane, [x, y], sub, Some(list), Some(input))?;
        Some((block, translation, warp))
    }

    fn warp_at(
        &self,
        plane: usize,
        x: u32,
        y: u32,
        list: Option<u8>,
    ) -> Option<(&Block, AffinePlan)> {
        let (block, sub, false, index) = self.observed(plane, x, y, list)? else {
            return None;
        };
        if block.prediction != Prediction::Warp {
            return None;
        }
        let leg = list.unwrap_or(0);
        let key = index << 1 | u32::from(leg);
        let models = &self.storage.affine;
        let i = models.binary_search_by_key(&key, |entry| entry.0).ok()?;
        let model = models[i].1;
        let branch = model.branches[usize::from(plane != 0)]?;
        let side = if branch == Branch::Affine { 8 } else { 4 };
        let mut unit = [0; 2];
        let mut point = [0; 2];
        for (axis, pos) in [x, y].into_iter().enumerate() {
            let start = [block.x, block.y][axis] >> sub[axis];
            let offset = pos.checked_sub(start)? & (side - 1);
            unit[axis] = pos - offset;
            point[axis] = offset as i32;
        }
        let r = block.references[usize::from(leg)]?;
        let current = [self.coded_width, self.coded_height];
        // Use the original padded MC grid. Public map dimensions alone
        // cannot establish the decoder's clipping window.
        let stride = self.storage.stride;
        let frame = [stride, self.storage.cells.len() / stride].map(|mi| 4 * mi as i32);
        if current
            .iter()
            .zip(frame)
            .any(|(&n, padded)| n.div_ceil(8) != padded as u32 / 8)
        {
            return None;
        }
        let reference = if r.scaled {
            *self.storage.scaled_sizes.get(usize::from(r.ref_idx))?
        } else {
            current
        };
        let extent =
            std::array::from_fn(|i| decode::ref_axis_extent(reference[i] as i32, sub[i]) as u32);
        let (origin, projection) = match branch {
            Branch::Affine if r.scaled => return None,
            Branch::Affine => {
                let center = std::array::from_fn(|i| ((unit[i] + 4) << sub[i]) as i32);
                let (origin, phase) = decode::affine_grid(&model.matrix, &model.shear, center, sub);
                (
                    origin,
                    Projection::Affine {
                        shear: model.shear,
                        phase,
                        point,
                    },
                )
            }
            Branch::Extended(bs) => {
                let dims = crate::tables::BLOCK_DIMENSIONS.get(bs as usize)?;
                let mut warp = decode::ExtendedWarp {
                    reference: extent.map(|v| v as i32),
                    origin: [0; 2],
                    block: [0; 2],
                    frame,
                    sub,
                    mat: &model.matrix,
                    svc: Default::default(),
                };
                let mut local = [0; 2];
                let mut step = [1024; 2];
                for i in 0..2 {
                    let chunk = 4 * u32::from(dims[i]);
                    let start = [block.x, block.y][i] >> sub[i];
                    let span = chunk >> sub[i];
                    if span < 4 || extent[i] == 0 {
                        return None;
                    }
                    // Scaled MV clipping uses this MC chunk, not a whole
                    // unsplit leaf or the 4x4 prediction unit.
                    local[i] = ((unit[i] - start) % span) as i32;
                    warp.origin[i] = (unit[i] as i32 - local[i]) << sub[i];
                    warp.block[i] = span as i32;
                    if r.scaled {
                        warp.svc[i] = decode::scaled_motion(reference[i] as i32, current[i] as i32);
                        step[i] = u16::try_from(warp.svc[i].step).ok()?;
                    }
                }
                let bounds = warp
                    .bounds(local.map(|v| v & !7))
                    .map(|axis| axis.map(|v| v as u32));
                let mut q = warp.start(local);
                for i in 0..2 {
                    q[i] = q[i].checked_add(point[i] * i32::from(step[i]))?;
                }
                (
                    q.map(|v| v >> 10),
                    Projection::Extended {
                        phase_64: q.map(|v| ((v >> 4) & 63) as u8),
                        bounds,
                        scaled: r.scaled.then_some(step),
                    },
                )
            }
        };
        Some((
            block,
            AffinePlan {
                source: model.source,
                matrix: model.matrix,
                current,
                reference,
                unit,
                extent,
                origin,
                projection,
                bit_depth: self.sampling.bit_depth,
                compound: match list {
                    Some(leg) => Some(WarpInput::new(block, plane, [x, y], sub, leg)?),
                    None => None,
                },
            },
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Projection {
    Affine {
        shear: [i16; 4],
        phase: [i32; 2],
        point: [i32; 2],
    },
    Extended {
        phase_64: [u8; 2],
        bounds: [[u32; 2]; 2],
        scaled: Option<[u16; 2]>,
    },
}

/// Read-only inputs to the native warp filter for one output sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinePlan {
    source: AffineSource,
    matrix: [i32; 6],
    current: [u32; 2],
    reference: [u32; 2],
    unit: [u32; 2],
    extent: [u32; 2],
    origin: [i32; 2],
    projection: Projection,
    bit_depth: u8,
    compound: Option<WarpInput>,
}

impl AffinePlan {
    /// Reference order (0 or 1), None for a single prediction.
    pub fn ref_list(&self) -> Option<u8> {
        self.compound.map(|input| input.leg)
    }

    /// Additional luma inputs for a chroma difference mask. Use the same
    /// query on plane 0 and supply both legs to [PreparedSample::combine_with_luma].
    /// Empty for single predictions and all other blends.
    pub fn mask_luma_points(&self) -> MaskLumaPoints {
        self.compound
            .map_or_else(MaskLumaPoints::default, WarpInput::mask_luma_points)
    }

    pub fn source(&self) -> AffineSource {
        self.source
    }

    /// Selected Q16 matrix in AV2 warpParams order, before subsampling.
    pub fn matrix(&self) -> [i32; 6] {
        self.matrix
    }

    pub fn kernel(&self) -> WarpKernel {
        match self.projection {
            Projection::Affine { shear, .. } => WarpKernel::Affine8x8 { shear },
            Projection::Extended {
                phase_64,
                bounds,
                scaled,
            } => WarpKernel::Extended4x4 {
                phase_64,
                bounds,
                step_1024: scaled.unwrap_or([1024; 2]),
            },
        }
    }

    /// Origin of this 8x8 or 4x4 prediction unit in coded component samples.
    pub fn unit_origin(&self) -> [u32; 2] {
        self.unit
    }

    /// Coded luma dimensions before padding or chroma subsampling.
    pub fn current_size(&self) -> [u32; 2] {
        self.current
    }

    /// Reference luma dimensions used to derive the sampling step, before padding.
    pub fn reference_size(&self) -> [u32; 2] {
        self.reference
    }

    /// Reference plane dimensions including decoded MI padding.
    pub fn reference_extent(&self) -> [u32; 2] {
        self.extent
    }

    fn extended_axes([mx, my]: [u8; 2], scaled: bool) -> [Axis; 2] {
        let horizontal = mc::get_h_filter(i32::from(mx), mc::EXT_WARP, 4);
        let vertical = mc::get_v_filter(i32::from(my), mc::EXT_WARP, 4);
        [
            horizontal.map_or(Axis::One(128), |f| Axis::Eight(f.map(i16::from))),
            match vertical {
                Some(f) => Axis::Eight(f.map(i16::from)),
                // Scaled prediction fills every row of the vertical ring.
                None if scaled => Axis::Eight([0, 0, 0, 128, 0, 0, 0, 0]),
                None => Axis::One(128),
            },
        ]
    }

    /// Number of rows times columns loaded, including zero weights.
    pub fn tap_count(&self) -> usize {
        match self.projection {
            Projection::Affine { .. } => 64,
            Projection::Extended {
                phase_64, scaled, ..
            } => Self::extended_axes(phase_64, scaled.is_some())
                .iter()
                .map(Axis::len)
                .product(),
        }
    }

    /// Supply one coded reference value per tap in row-major order. The
    /// horizontal phase can change on every row. Each axis sums to 128.
    /// Compound inputs have no independently rounded result.
    pub fn predict(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<u16> {
        if self.compound.is_some() {
            return None;
        }
        u16::try_from(self.filter(read)?).ok()
    }

    /// Preserve four fractional bits for an observed compound pair.
    /// A single prediction cannot be prepared for blending.
    pub fn prepare(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<PreparedSample> {
        let input = self.compound?;
        Some(input.prepare(self.filter(read)?, self.bit_depth))
    }

    // A single output is already clipped to 8 or 10 bits. A compound
    // input stays in the decoder's signed, biased intermediate format.
    fn filter(&self, read: impl FnMut(SampleTap) -> Option<u16>) -> Option<i16> {
        match self.bit_depth {
            8 => self.filter_with(BitDepth8, read),
            10 => self.filter_with(BitDepth16::new(10), read),
            _ => None,
        }
    }

    fn filter_with<BD: BitDepth>(
        &self,
        bd: BD,
        mut read: impl FnMut(SampleTap) -> Option<u16>,
    ) -> Option<i16> {
        let (shear, [x, y], [mx, my]) = match self.projection {
            Projection::Affine {
                shear,
                phase,
                point,
            } => (shear, point, phase),
            Projection::Extended {
                phase_64,
                bounds,
                scaled,
            } => {
                let axes = Self::extended_axes(phase_64, scaled.is_some());
                let (src, off, stride) = load_inputs(bd, read, bounds, self.origin, axes)?;
                let [mx, my] = phase_64.map(i32::from);
                if self.compound.is_some() {
                    let mut tmp = [0i16];
                    if let Some([dx, dy]) = scaled {
                        mc::prep_8tap_scaled_unit(
                            bd,
                            &mut tmp,
                            1,
                            &src,
                            off,
                            stride as isize,
                            1,
                            1,
                            mx << 4,
                            my << 4,
                            i32::from(dx),
                            i32::from(dy),
                            mc::EXT_WARP,
                            [4, 4],
                        );
                    } else {
                        mc::prep_8tap(
                            bd,
                            &mut tmp,
                            1,
                            &src,
                            off,
                            stride,
                            1,
                            1,
                            mx,
                            my,
                            mc::EXT_WARP,
                        );
                    }
                    return Some(tmp[0]);
                }
                let mut dst = [BD::Pixel::default()];
                if let Some([dx, dy]) = scaled {
                    mc::put_8tap_scaled_unit(
                        bd,
                        &mut dst,
                        1,
                        &src,
                        off,
                        stride as isize,
                        1,
                        1,
                        mx << 4,
                        my << 4,
                        i32::from(dx),
                        i32::from(dy),
                        mc::EXT_WARP,
                        [4, 4],
                    );
                } else {
                    mc::put_8tap(
                        bd,
                        &mut dst,
                        1,
                        &src,
                        off,
                        stride,
                        1,
                        1,
                        mx,
                        my,
                        mc::EXT_WARP,
                    );
                }
                return Some(dst[0].as_u16() as i16);
            }
        };
        let [a, b, c, d] = shear.map(i32::from);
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
                src[i] = load_tap(
                    bd,
                    &mut read,
                    self.extent.map(|v| [0, v]),
                    [rx, ry],
                    [wx, wy].map(i16::from),
                )?;
            }
            mid[j] = mc::warp_horizontal(&src, 3, horizontal, ib);
        }
        Some(if self.compound.is_some() {
            mc::warp_vertical_prep(&mid, 3, vertical, 1, mc::prep_bias(bd) as i16)
        } else {
            mc::warp_vertical(bd, &mid, 3, vertical, 1, ib).as_u16() as i16
        })
    }
}

#[test]
fn extended_rounding_and_collapsed_edges_select_actual_rows() {
    // The first displacement rounds up to an integer, the second is one
    // Q16 unit below that threshold. Both windows clip to one column/row.
    let warp = decode::ExtendedWarp {
        reference: [8; 2],
        origin: [0; 2],
        block: [4; 2],
        frame: [8; 2],
        sub: [0; 2],
        mat: &[-(32 << 16) - 512, (32 << 16) - 513, 1 << 16, 0, 0, 1 << 16],
        svc: Default::default(),
    };
    assert_eq!(warp.start([0; 2]), [-32768, 32767]);
    let bounds = warp.bounds([0; 2]).map(|pair| pair.map(|v| v as u32));
    assert_eq!(bounds, [[0, 1], [7, 8]]);
    for (phase_64, scaled, count) in [
        ([0, 0], None, 1),
        ([0, 0], Some([1024; 2]), 8),
        ([31, 0], None, 8),
        ([31, 0], Some([1024; 2]), 64),
    ] {
        let plan = AffinePlan {
            source: AffineSource::Local,
            matrix: *warp.mat,
            current: [8; 2],
            reference: [8; 2],
            unit: [0; 2],
            extent: [8; 2],
            origin: [-32, 32],
            projection: Projection::Extended {
                phase_64,
                bounds,
                scaled,
            },
            bit_depth: 10,
            compound: None,
        };
        let mut loaded = 0;
        assert_eq!(
            plan.predict(|tap| {
                assert_eq!(tap.at, (0, 7));
                assert!(tap.extended_from.is_some());
                loaded += 1;
                Some(1023)
            }),
            Some(1023)
        );
        assert_eq!(plan.tap_count(), count);
        assert_eq!(loaded, count);
    }
}
