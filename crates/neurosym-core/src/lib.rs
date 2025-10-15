#![forbid(unsafe_code)]

/// Stabilized LogSumExp with temperature tau (tau > 0):
/// LSE_tau(x) = m + tau * ln(sum_i exp((x_i - m)/tau)), where m = max(x)
pub fn lse(values: &[f32], tau: f32) -> f32 {
    assert!(tau > 0.0, "tau must be > 0");
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in values {
        if v > max_v {
            max_v = v;
        }
    }
    let inv_tau = 1.0f32 / tau;
    let mut sum_exp = 0.0f32;
    for &v in values {
        sum_exp += ((v - max_v) * inv_tau).exp();
    }
    max_v + tau * sum_exp.ln()
}

#[cfg(test)]
mod tests {
    use super::lse;

    #[test]
    fn lse_matches_naive() {
        let x = [0.1f32, -2.0, 3.0, 1.2];
        let tau = 0.7f32;
        let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let inv_tau = 1.0f32 / tau;
        let mut sum_exp = 0.0f32;
        for &v in &x {
            sum_exp += ((v - m) * inv_tau).exp();
        }
        let expect = m + tau * sum_exp.ln();
        let got = lse(&x, tau);
        assert!((expect - got).abs() < 1e-6);
    }
}


// ===== RC1: Binary composition kernels (product t-norm AND, probabilistic-sum OR) =====

const EPS_COMPOSE: f64 = 1e-7;

#[inline]
fn clamp_input(v: f64) -> f64 {
    // Clamp to (eps, 1 - eps) as in Python reference to avoid degenerate 0/1
    v.max(EPS_COMPOSE).min(1.0 - EPS_COMPOSE)
}

#[inline]
fn clamp_contrib(v: f64) -> f64 {
    // Clamp contribution to [0, 1 - eps] before log1p(-contrib)
    v.max(0.0).min(1.0 - EPS_COMPOSE)
}

/// Dense path:
/// Inputs:
///   - a: flattened row-major [X, Z]
///   - b: flattened row-major [Z, Y]
/// Returns:
///   - flattened row-major [X, Y] with:
///       T[x,y] = 1 - Π_z (1 - a[x,z] * b[z,y])
/// Accumulation is done stably in the log-domain with f64.
pub fn compose_binary_dense_prob_or(a: &[f32], x: usize, z: usize, b: &[f32], y: usize) -> Vec<f32> {
    assert_eq!(a.len(), x * z, "left size mismatch: a.len()={} != X*Z={}", a.len(), x * z);
    assert_eq!(b.len(), z * y, "right size mismatch: b.len()={} != Z*Y={}", b.len(), z * y);

    let mut sum_log = vec![0f64; x * y];

    for kz in 0..z {
        let b_row = &b[kz * y..(kz + 1) * y];
        for xi in 0..x {
            let aval = clamp_input(a[xi * z + kz] as f64);
            let row_off = xi * y;
            for yj in 0..y {
                let bval = clamp_input(b_row[yj] as f64);
                let contrib = clamp_contrib(aval * bval);
                sum_log[row_off + yj] += (-contrib).ln_1p(); // log1p(-contrib)
            }
        }
    }

    let mut out = vec![0f32; x * y];
    for idx in 0..(x * y) {
        let t = 1.0 - sum_log[idx].exp();
        let t = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
        out[idx] = t as f32;
    }
    out
}

/// Sparse path via typed COO "join":
/// R: [X, Z] given as coalesced COO (r_rows, r_cols, r_vals)
/// S: [Z, Y] given as coalesced COO (s_rows, s_cols, s_vals)
/// Output: dense flattened row-major [X, Y].
/// Accumulates per (x,y) only over present join pairs; uses f64 accumulation.
pub fn compose_binary_sparse_prob_or(
    r_rows: &[usize],
    r_cols: &[usize],
    r_vals: &[f32],
    x: usize,
    z: usize,
    s_rows: &[usize],
    s_cols: &[usize],
    s_vals: &[f32],
    y: usize,
) -> Vec<f32> {
    assert_eq!(r_rows.len(), r_cols.len(), "R rows/cols length mismatch");
    assert_eq!(r_rows.len(), r_vals.len(), "R rows/vals length mismatch");
    assert_eq!(s_rows.len(), s_cols.len(), "S rows/cols length mismatch");
    assert_eq!(s_rows.len(), s_vals.len(), "S rows/vals length mismatch");

    if r_rows.is_empty() || s_rows.is_empty() || x == 0 || y == 0 || z == 0 {
        return vec![0f32; x * y];
    }

    use std::collections::HashMap;

    // Build maps keyed by join dimension z
    let mut r_by_z: HashMap<usize, Vec<(usize, f64)>> = HashMap::new(); // z -> vec[(x, r_val)]
    let mut s_by_z: HashMap<usize, Vec<(usize, f64)>> = HashMap::new(); // z -> vec[(y, s_val)]

    for idx in 0..r_rows.len() {
        let xi = r_rows[idx];
        let zj = r_cols[idx];
        let rv = r_vals[idx];
        assert!(xi < x, "R row out of bounds: {} >= X={}", xi, x);
        assert!(zj < z, "R col(out-of-join) out of bounds: {} >= Z={}", zj, z);
        let rv = clamp_input(rv as f64);
        r_by_z.entry(zj).or_default().push((xi, rv));
    }
    for idx in 0..s_rows.len() {
        let zi = s_rows[idx];
        let yj = s_cols[idx];
        let sv = s_vals[idx];
        assert!(zi < z, "S row(join) out of bounds: {} >= Z={}", zi, z);
        assert!(yj < y, "S col out of bounds: {} >= Y={}", yj, y);
        let sv = clamp_input(sv as f64);
        s_by_z.entry(zi).or_default().push((yj, sv));
    }

    // Accumulate sum_log per (x,y)
    let mut sum_map: HashMap<(usize, usize), f64> = HashMap::new();
    for (join_z, r_list) in r_by_z.iter() {
        if let Some(s_list) = s_by_z.get(join_z) {
            for &(xi, rv) in r_list.iter() {
                for &(yj, sv) in s_list.iter() {
                    let contrib = clamp_contrib(rv * sv);
                    let delta = (-contrib).ln_1p();
                    *sum_map.entry((xi, yj)).or_insert(0.0) += delta;
                }
            }
        }
    }

    // Finalize dense output
    let mut out = vec![0f32; x * y];
    for ((xi, yj), sl) in sum_map.into_iter() {
        let t = 1.0 - sl.exp();
        let t = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
        out[xi * y + yj] = t as f32;
    }
    out
}

#[cfg(test)]
mod compose_tests {
    use super::{compose_binary_dense_prob_or, compose_binary_sparse_prob_or, clamp_contrib, clamp_input, EPS_COMPOSE};

    fn dense_naive(a: &[f32], x: usize, z: usize, b: &[f32], y: usize) -> Vec<f32> {
        let mut out = vec![0f32; x * y];
        for i in 0..x {
            for j in 0..y {
                let mut sum_log = 0f64;
                for k in 0..z {
                    let aval = clamp_input(a[i * z + k] as f64);
                    let bval = clamp_input(b[k * y + j] as f64);
                    let contrib = clamp_contrib(aval * bval);
                    sum_log += (-contrib).ln_1p();
                }
                let t = 1.0 - sum_log.exp();
                let t = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
                out[i * y + j] = t as f32;
            }
        }
        out
    }

    #[test]
    fn dense_2x2_matches_naive() {
        // a = [[0.5, 0.2],
        //      [0.1, 0.9]]
        // b = [[0.4, 0.7],
        //      [0.8, 0.3]]
        let a = vec![0.5f32, 0.2, 0.1, 0.9];
        let b = vec![0.4f32, 0.7, 0.8, 0.3];
        let x = 2usize;
        let z = 2usize;
        let y = 2usize;

        let got = compose_binary_dense_prob_or(&a, x, z, &b, y);
        let expect = dense_naive(&a, x, z, &b, y);

        for t in 0..(x * y) {
            let d = (got[t] as f64 - expect[t] as f64).abs();
            assert!(d <= 1e-7, "diff at {} = {}", t, d);
        }
    }

    #[test]
    fn sparse_empty_returns_zeros() {
        let x = 3usize;
        let z = 2usize;
        let y = 4usize;
        let out = compose_binary_sparse_prob_or(&[], &[], &[], x, z, &[], &[], &[], y);
        assert_eq!(out.len(), x * y);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sparse_small_3x3_basic() {
        // Construct a small example where only a few entries are present
        // R (X=3, Z=3): entries at (0,0)=0.5, (1,1)=0.6, (2,2)=0.7
        // S (Z=3, Y=2): entries at (0,1)=0.9, (1,0)=0.4, (2,1)=0.8
        let x = 3usize;
        let z = 3usize;
        let y = 2usize;

        let r_rows = vec![0usize, 1, 2];
        let r_cols = vec![0usize, 1, 2];
        let r_vals = vec![0.5f32, 0.6, 0.7];

        let s_rows = vec![0usize, 1, 2];
        let s_cols = vec![1usize, 0, 1];
        let s_vals = vec![0.9f32, 0.4, 0.8];

        let out = compose_binary_sparse_prob_or(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y);

        // Manual expected computation with the same sparse semantics:
        // Only join on matching z, accumulate log1p(-r*s)
        let mut expect = vec![0f32; x * y];
        let mut sum = vec![0f64; x * y];

        let entries_r = vec![(0usize, 0usize, 0.5f64), (1, 1, 0.6f64), (2, 2, 0.7f64)];
        let entries_s = vec![(0usize, 1usize, 0.9f64), (1, 0, 0.4f64), (2, 1, 0.8f64)];

        for &(xi, zi, rv) in &entries_r {
            for &(zj, yj, sv) in &entries_s {
                if zi == zj {
                    let rv = clamp_input(rv);
                    let sv = clamp_input(sv);
                    let c = clamp_contrib(rv * sv);
                    sum[xi * y + yj] += (-c).ln_1p();
                }
            }
        }
        for i in 0..x {
            for j in 0..y {
                let t = 1.0 - sum[i * y + j].exp();
                let t = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
                expect[i * y + j] = t as f32;
            }
        }

        for idx in 0..(x * y) {
            let d = (out[idx] as f64 - expect[idx] as f64).abs();
            assert!(d <= 1e-7, "diff at {} = {}", idx, d);
        }
    }
}
