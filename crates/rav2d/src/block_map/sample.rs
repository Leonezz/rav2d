//! Per-sample evidence for the unscaled translation branch (§§7.13.3.16–18).

use super::{Block, FilterMode};
use crate::decode::emulated_axis;
use crate::mc;
use crate::pixel::{BitDepth, BitDepth8, BitDepth16, Pixel};

/// One logical input of the decoder's separable kernel, not a SIMD load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleTap {
    /// Coded reference coordinates including the decoded 8-aligned overhang.
    pub at: (u32, u32),
    /// Requested coordinates before edge extension, when different.
    pub extended_from: Option<(i32, i32)>,
    /// Signed horizontal and vertical coefficients. Each axis sums to 64.
    /// A zero in either axis means the value does not affect the result.
    pub weights: [i8; 2],
}

/// Self-contained input geometry. This does not retain a picture or block map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePlan {
    bit_depth: u8,
    origin: [i32; 2],
    phase: [u8; 2],
    extent: [usize; 2],
    filter: Option<FilterMode>,
    taps: [Option<[i8; 8]>; 2],
}

impl SamplePlan {
    /// Maximum luma leaf side with an unsplit fractional MC unit.
    pub const MAX_FRACTIONAL_LUMA_SIDE: u32 = 64;

    pub(super) fn new(
        block: &Block,
        bit_depth: u8,
        origin: [i32; 2],
        phase: [u8; 2],
        extent: [usize; 2],
        [w, h]: [u32; 2],
    ) -> Option<Self> {
        let filter = if phase == [0, 0] {
            None
        } else {
            // A larger leaf is reconstructed in smaller MC units. Do not
            // infer their effective filter widths from the outer leaf.
            if block.width.max(block.height) > Self::MAX_FRACTIONAL_LUMA_SIDE {
                return None;
            }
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
        Some(Self {
            bit_depth,
            origin,
            phase,
            extent,
            filter,
            taps,
        })
    }

    /// Actual per-leaf selection. None for an integer copy, never Switchable.
    /// The returned tap weights reflect any narrow-block substitution.
    pub fn filter(&self) -> Option<FilterMode> {
        self.filter
    }

    /// Horizontal and vertical phases in sixteenths of a component sample.
    pub fn phase(&self) -> [u8; 2] {
        self.phase
    }

    /// Coded reference plane extent used for edge extension, including
    /// padding to the decoder's 8-aligned luma grid.
    pub fn reference_extent(&self) -> [u32; 2] {
        self.extent.map(|v| v as u32)
    }

    /// Number of calls to the reader on success, including zero weights.
    pub fn tap_count(&self) -> usize {
        self.axis(0).len() * self.axis(1).len()
    }

    fn axis(&self, i: usize) -> Axis {
        if let Some(f) = self.taps[i] {
            Axis::Eight(f)
        } else if self.phase[i] != 0 {
            // Apply the decoder's bilinear primitive to two impulses,
            // normalizing its 4-bit coefficients to the 8-tap scale.
            let m = i32::from(self.phase[i]);
            Axis::Two([mc::bilin(4, 0, m) as i8, mc::bilin(0, 4, m) as i8])
        } else {
            Axis::One
        }
    }

    /// Replay one sample using the decoder's actual filters, rounding and
    /// clipping. Supply values from the indicated source plane in row-major
    /// order. Missing or out-of-range input stops the query and returns None.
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
        let horizontal = self.axis(0);
        let vertical = self.axis(1);
        let mut src = [BD::Pixel::default(); 64];
        let mut inputs = src.iter_mut();
        for (j, &wy) in vertical.weights().iter().enumerate() {
            let y = self.origin[1] + j as i32 - vertical.before();
            for (i, &wx) in horizontal.weights().iter().enumerate() {
                let x = self.origin[0] + i as i32 - horizontal.before();
                let u = emulated_axis(x, self.extent[0]) as u32;
                let v = emulated_axis(y, self.extent[1]) as u32;
                let value = read(SampleTap {
                    at: (u, v),
                    extended_from: ((u as i32, v as i32) != (x, y)).then_some((x, y)),
                    weights: [wx, wy],
                })?;
                if i32::from(value) > bd.bitdepth_max() {
                    return None;
                }
                *inputs.next()? = BD::Pixel::from_i32(i32::from(value));
            }
        }
        let mut dst = [BD::Pixel::default()];
        let stride = horizontal.len();
        match self.filter {
            None => return Some(src[0].as_u16()),
            Some(FilterMode::Bilinear) => {
                let [mx, my] = self.phase.map(i32::from);
                mc::put_bilin(bd, &mut dst, 1, &src, stride, 1, 1, mx, my);
            }
            Some(mode) => {
                let off = horizontal.before() as usize + stride * vertical.before() as usize;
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
}

enum Axis {
    One,
    Two([i8; 2]),
    Eight([i8; 8]),
}

impl Axis {
    fn weights(&self) -> &[i8] {
        match self {
            Self::One => &[64],
            Self::Two(pair) => pair,
            Self::Eight(taps) => taps,
        }
    }

    fn len(&self) -> usize {
        self.weights().len()
    }

    fn before(&self) -> i32 {
        if matches!(self, Self::Eight(_)) { 3 } else { 0 }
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
