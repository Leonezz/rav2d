//! One unblended single-reference affine prediction (§§7.13.3.19–20).

use super::sample::{Axis, load_inputs, load_tap};
use super::{Block, BlockMap, Capture, Prediction, SampleTap};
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
    /// A split leaf keeps one matrix. Each component must consistently
    /// use one kind of filter and the same MC chunk geometry.
    pub(crate) fn warp(
        &mut self,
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
        let model = builder.model.get_or_insert(Model {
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
        let (block, sub, false, index) = self.observed(plane, x, y, None)? else {
            return None;
        };
        if block.prediction != Prediction::Warp {
            return None;
        }
        let models = &self.storage.affine;
        let i = models.binary_search_by_key(&index, |entry| entry.0).ok()?;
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
        let r = block.references[0]?;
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
                unit,
                extent,
                origin,
                projection,
                bit_depth: self.sampling.bit_depth,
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
    unit: [u32; 2],
    extent: [u32; 2],
    origin: [i32; 2],
    projection: Projection,
    bit_depth: u8,
}

impl AffinePlan {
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
                let mut dst = [BD::Pixel::default()];
                let [mx, my] = phase_64.map(i32::from);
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
                return Some(dst[0].as_u16());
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
        Some(mc::warp_vertical(bd, &mid, 3, vertical, 1, ib).as_u16())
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
            unit: [0; 2],
            extent: [8; 2],
            origin: [-32, 32],
            projection: Projection::Extended {
                phase_64,
                bounds,
                scaled,
            },
            bit_depth: 10,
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
