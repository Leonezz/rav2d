//! Backwards reference updates (AV2 §§5.20.2.1, 7.2).
use crate::lf_mask::{Av2Filter, BruMode};
use std::collections::BTreeMap;

impl Av2Filter {
    pub fn set_bru(&mut self, bx: i32, by: i32, size4: i32, mode: BruMode) {
        let n = (size4 >> 4) as usize;
        let start = Self::bru_index(bx, by);
        for y in 0..n {
            self.bru[start + 4 * y..start + 4 * y + n].fill(mode);
        }
    }

    fn bru_index(bx: i32, by: i32) -> usize {
        (((by >> 4) & 3) * 4 + ((bx >> 4) & 3)) as usize
    }

    pub fn bru_mode(&self, bx: i32, by: i32) -> BruMode {
        self.bru[Self::bru_index(bx, by)]
    }
}

// Inclusive coordinates in superblocks. Clip only when indexing the frame.
// A boundary lying outside the picture need not consist of support blocks.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Region {
    left: i32,
    right: i32,
    top: i32,
    bottom: i32,
}

impl Region {
    fn rows(self, height: i32) -> std::ops::RangeInclusive<usize> {
        self.top.max(0) as usize..=self.bottom.min(height - 1) as usize
    }

    fn merge(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            right: self.right.max(other.right),
            top: self.top.min(other.top),
            bottom: self.bottom.max(other.bottom),
        }
    }
}

/// §7.2 bru_region_valid. Intervals already stored in a row are disjoint.
/// After each merge, look up overlaps again across the entire new rectangle,
/// including corners that belong to neither of its two inputs.
pub fn valid_regions(width: i32, height: i32, mode: impl Fn(i32, i32) -> BruMode) -> bool {
    let mut rows = vec![BTreeMap::<i32, Region>::new(); height as usize];
    for y in 0..height {
        let mut x = 0;
        while x < width {
            if mode(x, y) != BruMode::Active {
                x += 1;
                continue;
            }
            let left = x - 1;
            while x < width && mode(x, y) == BruMode::Active {
                x += 1;
            }
            let mut r = Region {
                left,
                right: x,
                top: y - 1,
                bottom: y + 1,
            };
            while let Some(other) = r.rows(height).find_map(|row| {
                let (&_, &other) = rows[row].range(..=r.right).next_back()?;
                (other.right >= r.left).then_some(other)
            }) {
                for row in other.rows(height) {
                    rows[row].remove(&other.left);
                }
                r = r.merge(other);
            }
            for row in r.rows(height) {
                rows[row].insert(r.left, r);
            }
        }
    }
    for (y, row) in rows.iter().enumerate() {
        let y = y as i32;
        for r in row.values() {
            for x in r.left.max(0)..=r.right.min(width - 1) {
                let edge = x == r.left || x == r.right || y == r.top || y == r.bottom;
                let m = mode(x, y);
                if m == BruMode::Inactive || (edge && m != BruMode::Support) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{Av2Filter, BruMode::*, valid_regions};

    #[test]
    fn bru_region_bounds_are_clipped_only_after_merging() {
        assert!(valid_regions(1, 1, |_, _| Active));
        assert!(valid_regions(4, 3, |_, _| Inactive));
        let map = |x, y| match (x, y) {
            (0, 0) | (2, 2) => Active,
            (0, 3) => Inactive,
            _ => Support,
        };
        // The padded rectangles intersect in just one SB. (0,3) is
        // outside both inputs, but within the merged support ring.
        assert!(!valid_regions(4, 4, map));
        assert!(valid_regions(4, 3, map));
        assert!(!valid_regions(5, 3, |x, y| match (x, y) {
            (1, 1) | (3, 1) => Active,
            (2, 1) => Inactive,
            _ => Support,
        }));
        assert!(valid_regions(5, 3, |x, y| match (x, y) {
            (0, 1) | (4, 1) => Active,
            (2, _) => Inactive,
            _ => Support,
        }));
    }

    #[test]
    fn bru_superblock_modes_cover_exactly_their_filter_cells() {
        let mut grid = Av2Filter::default();
        grid.set_bru(64, 0, 64, Inactive);
        grid.set_bru(96, 32, 32, Support);
        grid.set_bru(112, 48, 16, Active);
        for y in 0..64 {
            for x in 64..128 {
                let expected = if x < 96 || y < 32 {
                    Inactive
                } else if x < 112 || y < 48 {
                    Support
                } else {
                    Active
                };
                assert_eq!(grid.bru_mode(x, y), expected);
            }
        }
    }
}
