//! The geometry of Muse Glimmer's vision tower: which layers see the whole image, where each
//! patch sits, and which angle rotates which pair.
//!
//! This module holds the parts that decide **what is computed about which patch**, separately
//! from the arithmetic that computes it. They are here as their own functions because each one
//! is a place where following upstream's source literally produces a wrong answer from a
//! right-looking file, and because each is invisible in the easy case:
//!
//! - the layer table's last entry breaks the pattern (layer 49 of 50 is full, not window);
//! - the position table is read with the axes **swapped**, and so is the rotation, independently;
//! - positions are **one-based**;
//! - the GGUF's query and key weights are **permuted** relative to upstream's, so upstream's
//!   rotation pairs the wrong elements.
//!
//! A square image hides the two axis swaps completely, and a 32-patch-wide image hides the
//! windowing. The tests therefore use a non-square grid wider than one window.
//!
//! None of this is measured against a running tower yet: what is pinned here is the geometry.
//! The numbers it feeds are Phase M.3's own completion check.

/// Which layers of the tower attend over the whole image rather than within a window.
///
/// Upstream builds this list rather than reading it, and a file of this architecture carries no
/// copy: the projector's metadata has twenty entries and none of them is a layer table (measured,
/// revision `916bf4e6…`). So the rule is written here, and the only thing a file decides is how
/// many layers there are.
///
/// ⚠️ The rule is **not** "every fourth layer". The last layer is always full, and with 50 layers
/// that lands one step after the previous full layer instead of four:
///
/// ```text
/// full: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49
///                                               ^^  ^^  two apart
/// ```
///
/// `i % 4 == 3` alone drops layer 49, and layer 49 is the one whose output the projector reads.
#[must_use]
pub fn is_full_attention(layer: usize, block_count: usize) -> bool {
    debug_assert!(layer < block_count, "layer {layer} of {block_count}");
    (layer + 1).is_multiple_of(4) || layer + 1 == block_count
}

/// Where each patch of a `rows × cols` grid sits, as the pair the rotation consumes.
///
/// Returned in the order and the base the rotation expects, which is **not** the order the grid
/// is walked in:
///
/// - the pair is `(column, row)`, not `(row, column)` — upstream stacks row-then-column and then
///   reverses, and the comment above that line in upstream's own source says the opposite of what
///   the code does;
/// - both are **one-based**, because the reference implementation this was trained against
///   offsets by one.
///
/// ⚠️ On a square grid neither choice can be observed: swapping the axes permutes the patches
/// among themselves and the offset shifts every angle by the same amount. The tests use a
/// non-square grid for exactly this reason.
#[must_use]
pub fn patch_positions(rows: usize, cols: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            // (column, row), one-based.
            out.push((col as u32 + 1, row as u32 + 1));
        }
    }
    out
}

/// The angle that rotates pair `pair` of a head, for a patch at `(column, row)`.
///
/// A head is `head_dim` wide and rotates as `head_dim / 2` pairs. The first half of the pairs
/// turn with the column, the second half with the row, both against the same frequencies — which
/// is what "axial" means here: one set of frequencies, two axes, each taking half the head.
///
/// ⚠️ **The pairs are the GGUF's, not upstream's.** Upstream rotates element `i` against element
/// `i + head_dim/2`; the converter permutes the query and key weights so that the pair is instead
/// `(2i, 2i + 1)` (measured: every one of the 1536 entries of `attn_q.bias` and `attn_k.bias`
/// moves by `GGUF[h·96 + 2i] = HF[h·96 + i]`, `GGUF[h·96 + 2i + 1] = HF[h·96 + 48 + i]`, while
/// `attn_v.bias` and `attn_out.bias` do not move at all). Rotating upstream's pairs over these
/// weights would combine the wrong two numbers and return something finite and plausible.
///
/// This is the same convention the text side of the crate already uses for Llama and Mistral, so
/// the pairing itself is not new — what is new is that the angle differs per pair *and* per axis.
#[must_use]
pub fn pair_angle(pair: usize, head_dim: usize, column: u32, row: u32, theta: f32) -> f32 {
    let pairs = head_dim / 2;
    debug_assert!(pair < pairs, "pair {pair} of {pairs}");
    let per_axis = pairs / 2;
    // The first half of the pairs take the column, the second half the row.
    let (position, index) = if pair < per_axis {
        (column, pair)
    } else {
        (row, pair - per_axis)
    };
    // Frequencies are `theta^(-2k / pairs)` for k over the pairs of one axis, which is upstream's
    // `arange(0, spatial_dim, 2) / spatial_dim` with `spatial_dim = head_dim / 2`.
    let exponent = (2 * index) as f32 / pairs as f32;
    let inv_freq = 1.0 / crate::lawmath::powf(theta, exponent);
    position as f32 * inv_freq
}

/// How many windows a grid is cut into along one axis, and the width of the last one.
///
/// The window is measured in patches and is the side of the position table, not the merge size:
/// upstream passes one where the merge size would go, and merges only later. A grid no wider than
/// one window is a single window, which is the same thing as full attention — so a test that
/// wants to see windowing at all needs a grid wider than this.
#[must_use]
pub fn windows_along(extent: usize, window: usize) -> usize {
    debug_assert!(window > 0, "a window of no patches cuts nothing");
    extent.div_ceil(window)
}

#[cfg(test)]
mod the_layer_table_is_not_every_fourth_layer {
    use super::is_full_attention;

    /// The 50-layer tower's full layers, as upstream's rule produces them.
    #[test]
    fn the_fifty_layer_tower_matches_the_measured_list() {
        let full: Vec<usize> = (0..50).filter(|&i| is_full_attention(i, 50)).collect();
        assert_eq!(
            full,
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49],
            "the list measured in the configuration of the real model"
        );
    }

    /// The last layer is full however many there are, and that is where the rule stops being
    /// periodic.
    #[test]
    fn the_last_layer_is_always_full() {
        for count in [1, 2, 3, 4, 5, 49, 50, 51] {
            assert!(
                is_full_attention(count - 1, count),
                "the last of {count} layers must be full"
            );
        }
    }

    /// What `i % 4 == 3` would have given, and where it differs.
    ///
    /// A positive control: it names the one layer the simpler rule drops, so this test fails if
    /// the rule is ever simplified back.
    #[test]
    fn the_periodic_rule_alone_drops_the_last_layer() {
        let by_rule: Vec<usize> = (0..50).filter(|&i| is_full_attention(i, 50)).collect();
        let periodic: Vec<usize> = (0..50).filter(|i| i % 4 == 3).collect();
        let dropped: Vec<usize> = by_rule
            .iter()
            .filter(|i| !periodic.contains(i))
            .copied()
            .collect();
        assert_eq!(
            dropped,
            vec![49],
            "the periodic rule drops exactly layer 49, whose output the projector reads"
        );
        // And it adds nothing: the simpler rule is a subset, not a different set.
        assert!(periodic.iter().all(|i| by_rule.contains(i)));
    }

    /// A count that happens to make the last layer periodic as well.
    #[test]
    fn a_count_divisible_by_four_has_no_extra_entry() {
        let full: Vec<usize> = (0..48).filter(|&i| is_full_attention(i, 48)).collect();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]);
        assert_eq!(
            full.len(),
            12,
            "with 48 layers the last is already periodic, so there is no thirteenth"
        );
    }
}

#[cfg(test)]
mod the_axes_are_swapped_and_one_based {
    use super::{pair_angle, patch_positions, windows_along};

    /// A grid that is not square, so swapping the axes is observable.
    const ROWS: usize = 3;
    const COLS: usize = 5;

    #[test]
    fn the_pair_is_column_then_row() {
        let positions = patch_positions(ROWS, COLS);
        assert_eq!(positions.len(), ROWS * COLS);
        // The patch at row 0, column 4 is the fifth one walked.
        assert_eq!(
            positions[4],
            (5, 1),
            "column 4 and row 0, one-based, in that order"
        );
        // The patch at row 2, column 0 is the eleventh.
        assert_eq!(positions[2 * COLS], (1, 3), "column 0 and row 2, one-based");
    }

    /// Swapping the axes is a different answer on this grid.
    ///
    /// A positive control for the test above. On a square grid the swapped list is a permutation
    /// of the right one and every assertion about the set of positions still holds — which is why
    /// the grid here is 3 by 5.
    #[test]
    fn swapping_the_axes_is_observable_only_because_the_grid_is_not_square() {
        let positions = patch_positions(ROWS, COLS);
        let swapped: Vec<(u32, u32)> = positions.iter().map(|&(c, r)| (r, c)).collect();
        assert_ne!(positions, swapped, "on 3 by 5 the two differ");

        // The same check on a square grid cannot tell them apart as sets, which is the trap.
        let square = patch_positions(4, 4);
        let square_swapped: Vec<(u32, u32)> = square.iter().map(|&(c, r)| (r, c)).collect();
        let mut a = square;
        let mut b = square_swapped;
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "on a square grid the swap is only a permutation");
    }

    /// Positions start at one.
    #[test]
    fn the_first_patch_is_one_and_not_zero() {
        let positions = patch_positions(2, 2);
        assert_eq!(positions[0], (1, 1), "the reference offsets by one");
        assert!(
            positions.iter().all(|&(c, r)| c >= 1 && r >= 1),
            "no position is zero"
        );
    }

    /// The offset is not a relabelling: it changes every angle.
    ///
    /// A positive control for the one-based choice. The angle is linear in the position, so
    /// adding one adds one frequency's worth — which the first pair, whose frequency is one,
    /// shows as a difference of exactly one radian.
    #[test]
    fn the_offset_changes_the_angle() {
        let theta = 10_000.0_f32;
        let zero_based = pair_angle(0, 96, 0, 1, theta);
        let one_based = pair_angle(0, 96, 1, 1, theta);
        assert!(
            (one_based - zero_based - 1.0).abs() < 1e-6,
            "the lowest frequency is one, so one step of position is one radian: {zero_based} to \
             {one_based}"
        );
    }

    /// The first half of a head's pairs turn with the column, the second half with the row.
    #[test]
    fn each_half_of_the_head_takes_one_axis() {
        let theta = 10_000.0_f32;
        let (column, row) = (7, 3);
        // Pair 0 and pair 24 share a frequency and differ only in which position they take.
        let first_of_columns = pair_angle(0, 96, column, row, theta);
        let first_of_rows = pair_angle(48 / 2, 96, column, row, theta);
        assert!(
            (first_of_columns - column as f32).abs() < 1e-5,
            "pair 0 turns with the column at frequency one: {first_of_columns}"
        );
        assert!(
            (first_of_rows - row as f32).abs() < 1e-5,
            "pair 24 turns with the row at the same frequency: {first_of_rows}"
        );
        assert_ne!(
            first_of_columns.to_bits(),
            first_of_rows.to_bits(),
            "with 7 columns and 3 rows the two halves must not agree"
        );
    }

    /// Frequencies fall with the pair index, over each half separately.
    #[test]
    fn the_frequencies_fall_across_each_half() {
        let theta = 10_000.0_f32;
        let angles: Vec<f32> = (0..48).map(|p| pair_angle(p, 96, 5, 5, theta)).collect();
        for half in [0usize, 24] {
            for p in half + 1..half + 24 {
                assert!(
                    angles[p] < angles[p - 1],
                    "pair {p} must turn slower than pair {}: {} vs {}",
                    p - 1,
                    angles[p],
                    angles[p - 1]
                );
            }
        }
        // The two halves are the same frequencies, applied to different positions — with equal
        // positions they agree exactly.
        for k in 0..24 {
            assert_eq!(
                angles[k].to_bits(),
                angles[24 + k].to_bits(),
                "pair {k} and pair {} share a frequency",
                24 + k
            );
        }
    }

    /// The frequencies are spaced by `theta^(-2k / pairs)`, not `theta^(-k / pairs)`.
    ///
    /// Falling and agreeing between the halves is not enough to pin the spacing: dropping the
    /// factor of two keeps both of those and still changes every angle but the first. Measured —
    /// that mutation passed the other tests here.
    ///
    /// Derived before running, from the exponent schedule rather than from the output: with 48
    /// pairs the slowest pair of a half is index 23, whose exponent is `2·23/48 = 46/48`, so the
    /// ratio of the fastest to the slowest is `theta^(46/48)`. For `theta = 10000` that is
    /// `10^(4·46/48) = 6812.92`. Halving the exponent would give `10^(4·23/48) = 82.54`, which
    /// is eighty times smaller — far outside any tolerance arithmetic needs.
    #[test]
    fn the_frequencies_are_spaced_by_twice_the_index() {
        let theta = 10_000.0_f32;
        // Position 1 makes the angle equal to the frequency itself.
        let fastest = pair_angle(0, 96, 1, 1, theta);
        let slowest = pair_angle(23, 96, 1, 1, theta);
        let ratio = f64::from(fastest) / f64::from(slowest);
        assert!(
            (ratio - 6812.92).abs() < 68.0,
            "the ratio of the fastest to the slowest frequency of a half must be theta^(46/48) =              6812.92, got {ratio}"
        );
    }

    /// A grid no wider than one window is a single window, which is full attention by another
    /// name.
    #[test]
    fn a_grid_inside_one_window_is_one_window() {
        for extent in 1..=32 {
            assert_eq!(
                windows_along(extent, 32),
                1,
                "a grid {extent} patches wide fits in one 32-patch window"
            );
        }
        assert_eq!(
            windows_along(33, 32),
            2,
            "33 patches is where a second window starts, so a test of windowing needs at least \
             that much"
        );
        assert_eq!(
            windows_along(64, 32),
            2,
            "896 pixels is exactly two windows"
        );
    }
}
