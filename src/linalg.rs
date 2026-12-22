//! linalg.

// Linear algebra helpers
// ---------------------------------------------------------------------------

/// Dot product of two slices.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Matrix-vector multiply: `mat[rows][cols] * vec[cols] -> out[rows]`.
#[must_use]
pub fn matvec(mat: &[Vec<f32>], vec: &[f32]) -> Vec<f32> {
    mat.iter().map(|row| dot(row, vec)).collect()
}

/// Matrix-matrix multiply: `a[m][k] * b[k][n] -> out[m][n]`.
#[must_use]
pub fn matmul(lhs: &[Vec<f32>], rhs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if lhs.is_empty() || rhs.is_empty() {
        return Vec::new();
    }
    let rows = lhs.len();
    let cols = rhs[0].len();
    let inner = rhs.len();
    let mut out = vec![vec![0.0f32; cols]; rows];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0f32;
            for idx in 0..inner {
                sum += lhs[row][idx] * rhs[idx][col];
            }
            out[row][col] = sum;
        }
    }
    out
}

/// Transpose a 2D matrix.
#[must_use]
pub fn transpose(mat: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if mat.is_empty() {
        return Vec::new();
    }
    let rows = mat.len();
    let cols = mat[0].len();
    let mut out = vec![vec![0.0f32; rows]; cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j][i] = mat[i][j];
        }
    }
    out
}

/// RMS normalization.
#[must_use]
pub fn rms_norm(v: &[f32], eps: f32) -> Vec<f32> {
    let sq_mean: f32 = v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32;
    let scale = 1.0 / (sq_mean + eps).sqrt();
    v.iter().map(|x| x * scale).collect()
}

/// Layer normalization.
#[must_use]
pub fn layer_norm(v: &[f32], eps: f32) -> Vec<f32> {
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
    let inv_std = 1.0 / (var + eps).sqrt();
    v.iter().map(|x| (x - mean) * inv_std).collect()
}

/// `SiLU` (Swish) activation.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + crate::lawmath::exp(-x))
}

/// Sigmoid activation `sigmoid(x) = 1 / (1 + exp(-x))`.
///
/// Public, and next to [`silu`], because two architectures multiply an attention output by it and
/// one constrains a projection with it: those bits reach a KV cache, so the identifier of this
/// build has to fold them. A copy of the expression kept private to a module would be pinned by
/// nothing, and a golden that restated the expression would only agree with itself.
///
/// `silu(x) = x * sigmoid(x)`; this is the bare factor, for the paths that multiply by one rather
/// than by `x`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + crate::lawmath::exp(-x))
}

/// `GeLU` activation, exactly: `0.5 · x · (1 + erf(x / √2))`.
///
/// ⚠️ Not the same function as [`gelu`], which is the tanh approximation. The two differ by
/// about 1e-3 at their worst, which is not rounding — it is a different activation. Which one a
/// model wants is a property of the model, not a performance choice: a configuration that names
/// `gelu` means this one, and the ones that want the approximation name it (`gelu_pytorch_tanh`,
/// `gelu_new`).
///
/// Measured need: Muse Glimmer's vision tower states `gelu`, and its upstream resolves that to
/// the exact function. Using the approximation across 50 layers of width 8960 would shift the
/// whole tower systematically — finite, plausible and wrong.
///
/// ⚠️ A GGUF flag of a similar name is not evidence either way: `clip.use_gelu` is one bit and
/// selects llama.cpp's own `ggml_gelu`, which is the tanh form. The question of which function
/// the model was trained with is settled upstream, not by that bit.
#[must_use]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + crate::lawmath::erf(x / std::f32::consts::SQRT_2))
}

/// `GeLU` activation (approximate).
///
/// The tanh form. See [`gelu_exact`] for the other one and for why the choice is the model's.
#[must_use]
pub fn gelu(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + crate::lawmath::tanh(c * (0.044_715 * x * x).mul_add(x, x)))
}

/// The exact GeLU is the one built on the normal distribution, and the approximation is not it.
#[cfg(test)]
mod the_exact_gelu_is_x_times_the_normal_cdf {
    use super::{gelu, gelu_exact};

    /// Φ(x) by integrating the gaussian density, with no error function anywhere.
    ///
    /// Independent of what is under test on purpose: computing the reference with `erf` would
    /// make the comparison agree with itself. Simpson over `[-12, x]`, where the density at the
    /// lower end is about 2e-32 and so below anything f64 keeps in the sum.
    #[expect(
        clippy::disallowed_methods,
        reason = "the reference must not be computed with the arithmetic the crate is being \
                  checked against: `lawmath::exp` is the same deterministic family as the `erf` \
                  under test, so a reference built on it would share whatever that family gets \
                  wrong. The standard library's `exp` is an independent implementation, and \
                  nothing here reaches a model's output — this is a test-only reference."
    )]
    fn normal_cdf_by_quadrature(x: f64) -> f64 {
        let lo = -12.0_f64;
        if x <= lo {
            return 0.0;
        }
        let n = 200_000_usize; // even, so Simpson's rule applies
        let h = (x - lo) / n as f64;
        let density = |t: f64| (-0.5 * t * t).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let mut sum = density(lo) + density(x);
        for i in 1..n {
            let t = lo + h * i as f64;
            sum += density(t) * if i % 2 == 0 { 2.0 } else { 4.0 };
        }
        sum * h / 3.0
    }

    /// The room f32 needs, derived before running: the kernel rounds the division, the error
    /// function (about one unit in the last place), the sum with one, and two products — five
    /// roundings of at most 2⁻²⁴, so about 3e-7 relative. On values of at most 4 in magnitude
    /// that is 1.2e-6 absolute; rounded to 2e-6. The quadrature's own error is around 1e-16.
    const F32_ROOM: f64 = 2e-6;

    #[test]
    fn the_quadrature_reproduces_the_values_the_distribution_is_known_by() {
        // Φ(0) = 1/2 exactly, and Φ(±1) / Φ(±2) are the figures the normal distribution is
        // tabulated by. If the reference itself were wrong, everything below would be too.
        for (x, want) in [
            (0.0, 0.5),
            (1.0, 0.841_344_746_068_542_9),
            (-1.0, 0.158_655_253_931_457_1),
            (2.0, 0.977_249_868_051_820_8),
            (-2.0, 0.022_750_131_948_179_2),
        ] {
            let got = normal_cdf_by_quadrature(x);
            assert!(
                (got - want).abs() < 1e-12,
                "the reference itself: Φ({x}) came out {got}, expected {want}"
            );
        }
    }

    #[test]
    fn the_exact_gelu_matches_x_times_the_normal_cdf() {
        let mut compared = 0;
        for step in -40..=40 {
            let x = f64::from(step) * 0.1;
            let want = x * normal_cdf_by_quadrature(x);
            let got = f64::from(gelu_exact(x as f32));
            assert!(
                (got - want).abs() < F32_ROOM,
                "gelu_exact({x}) = {got}, expected {want}, difference {:e}",
                (got - want).abs()
            );
            compared += 1;
        }
        assert_eq!(compared, 81, "the whole range must be compared");
    }

    /// The approximation is a different function, by far more than f32 rounding.
    ///
    /// A positive control for the test above: it shows the room left for arithmetic is nowhere
    /// near wide enough to let the two pass for each other, so matching the reference means the
    /// exact form and not the approximation.
    #[test]
    fn the_approximation_is_a_different_function() {
        let mut worst = 0.0_f64;
        let mut worst_at = 0.0_f64;
        for step in -40..=40 {
            let x = f64::from(step) * 0.1;
            let gap = (f64::from(gelu(x as f32)) - f64::from(gelu_exact(x as f32))).abs();
            if gap > worst {
                worst = gap;
                worst_at = x;
            }
        }
        assert!(
            worst > 100.0 * F32_ROOM,
            "the two forms must differ by much more than f32 rounding; worst was {worst:e} at \
             {worst_at}"
        );
    }

    /// Both forms agree at zero and keep the sign of their argument.
    #[test]
    fn the_shape_is_the_one_an_activation_needs() {
        assert_eq!(gelu_exact(0.0), 0.0, "Φ(0) = 1/2, so 0 · 1/2 = 0");
        for step in 1..=40 {
            let x = step as f32 * 0.1;
            assert!(gelu_exact(x) > 0.0, "positive at {x}");
            assert!(gelu_exact(-x) < 0.0, "negative at {}", -x);
            assert!(
                gelu_exact(x) < x,
                "below the identity at {x}: Φ(x) < 1 for every finite x"
            );
        }
    }
}
