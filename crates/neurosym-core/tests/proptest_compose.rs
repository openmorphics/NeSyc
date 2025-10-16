use proptest::prelude::*;
use rand::distributions::Uniform;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use neurosym_core::{compose_binary_dense_prob_or, compose_binary_sparse_prob_or};

const EPS: f32 = 1e-7;
const TOL: f32 = 1e-6;

#[inline]
fn clamp01(x: f32) -> f32 {
    if x < EPS {
        EPS
    } else if x > 1.0 - EPS {
        1.0 - EPS
    } else {
        x
    }
}

fn gen_dense(x: usize, z: usize, y: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let dist = Uniform::<f32>::new_inclusive(EPS, 1.0 - EPS);
    let mut a = vec![0f32; x * z];
    for v in &mut a {
        *v = rng.sample(dist);
    }
    let mut b = vec![0f32; z * y];
    for v in &mut b {
        *v = rng.sample(dist);
    }
    (a, b)
}

fn coalesce_coo(rows: Vec<usize>, cols: Vec<usize>, vals: Vec<f32>) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    assert_eq!(rows.len(), cols.len());
    assert_eq!(rows.len(), vals.len());
    let mut idxs: Vec<usize> = (0..rows.len()).collect();
    idxs.sort_unstable_by_key(|&i| (rows[i], cols[i]));
    let mut out_rows = Vec::new();
    let mut out_cols = Vec::new();
    let mut out_vals = Vec::new();
    let mut i = 0usize;
    while i < idxs.len() {
        let r = rows[idxs[i]];
        let c = cols[idxs[i]];
        let mut sum = 0f32;
        while i < idxs.len() && rows[idxs[i]] == r && cols[idxs[i]] == c {
            sum += vals[idxs[i]];
            i += 1;
        }
        let v = clamp01(sum);
        if v > 0.0 {
            out_rows.push(r);
            out_cols.push(c);
            out_vals.push(v);
        }
    }
    (out_rows, out_cols, out_vals)
}

fn gen_sparse_coo(x: usize, z: usize, p: f32, seed: u64) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let total = x * z;
    let nnz = ((total as f32) * p).ceil() as usize;
    let nnz = nnz.max(if total > 0 { 1 } else { 0 });
    let mut rows = Vec::with_capacity(nnz);
    let mut cols = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        rows.push(rng.gen_range(0..x));
        cols.push(rng.gen_range(0..z));
    }
    let dist = Uniform::<f32>::new_inclusive(EPS, 1.0 - EPS);
    let vals: Vec<f32> = (0..nnz).map(|_| rng.sample(dist)).collect();
    coalesce_coo(rows, cols, vals)
}

fn make_perm(z: usize, seed: u64) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..z).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    idxs.shuffle(&mut rng);
    idxs
}

fn permute_dense_z(a: &[f32], x: usize, z: usize, b: &[f32], y: usize, ord: &[usize]) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(ord.len(), z);
    let mut ap = vec![0f32; x * z];
    let mut bp = vec![0f32; z * y];
    for xi in 0..x {
        for k_new in 0..z {
            let old_k = ord[k_new];
            ap[xi * z + k_new] = a[xi * z + old_k];
        }
    }
    for k_new in 0..z {
        let old_k = ord[k_new];
        for yj in 0..y {
            bp[k_new * y + yj] = b[old_k * y + yj];
        }
    }
    (ap, bp)
}

fn permute_sparse_z(
    r_rows: &[usize],
    r_cols: &[usize],
    r_vals: &[f32],
    _x: usize,
    z: usize,
    s_rows: &[usize],
    s_cols: &[usize],
    s_vals: &[f32],
    _y: usize,
    ord: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f32>, Vec<usize>, Vec<usize>, Vec<f32>) {
    assert_eq!(ord.len(), z);
    let mut inv = vec![0usize; z];
    for (k_new, &old_k) in ord.iter().enumerate() {
        inv[old_k] = k_new;
    }
    let r_rows_p = r_rows.to_vec();
    let r_cols_p: Vec<usize> = r_cols.iter().map(|&c| inv[c]).collect();
    let r_vals_p = r_vals.to_vec();
    let s_rows_p: Vec<usize> = s_rows.iter().map(|&r| inv[r]).collect();
    let s_cols_p = s_cols.to_vec();
    let s_vals_p = s_vals.to_vec();
    (r_rows_p, r_cols_p, r_vals_p, s_rows_p, s_cols_p, s_vals_p)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn bounds_dense(seed in any::<u64>(), x in 1usize..=6, z in 1usize..=6, y in 1usize..=6) {
        let (a, b) = gen_dense(x, z, y, seed);
        let out = compose_binary_dense_prob_or(&a, x, z, &b, y);
        prop_assert_eq!(out.len(), x * y);
        for &v in &out {
            prop_assert!(v >= -TOL && v <= 1.0 + TOL, "value out of [0,1]: {}", v);
        }
    }

    #[test]
    fn bounds_sparse(seed_r in any::<u64>(), seed_s in any::<u64>(), x in 1usize..=16, z in 1usize..=16, y in 1usize..=16, p_r_i in 1u8..=20, p_s_i in 1u8..=20) {
        let p_r = (p_r_i as f32) / 100.0;
        let p_s = (p_s_i as f32) / 100.0;
        let (r_rows, r_cols, r_vals) = gen_sparse_coo(x, z, p_r, seed_r);
        let (s_rows, s_cols, s_vals) = gen_sparse_coo(z, y, p_s, seed_s);
        let out = compose_binary_sparse_prob_or(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y);
        prop_assert_eq!(out.len(), x * y);
        for &v in &out {
            prop_assert!(v >= -TOL && v <= 1.0 + TOL, "value out of [0,1]: {}", v);
        }
    }

    #[test]
    fn monotonicity_dense(seed in any::<u64>(), x in 1usize..=6, z in 1usize..=6, y in 1usize..=6, delta_i in 0u8..=50) {
        let (mut a, b) = gen_dense(x, z, y, seed);
        let base = compose_binary_dense_prob_or(&a, x, z, &b, y);
        let mut rng = StdRng::seed_from_u64(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
        let xi = rng.gen_range(0..x);
        let zi = rng.gen_range(0..z);
        let delta = (delta_i as f32) / 1000.0;
        let idx = xi * z + zi;
        let new_val = clamp01(a[idx] + delta);
        if new_val < a[idx] + 1e-12 {
            // no effective increase due to clamp
            prop_assert!(true);
        } else {
            a[idx] = new_val;
            let after = compose_binary_dense_prob_or(&a, x, z, &b, y);
            for j in 0..y {
                let t1 = base[xi * y + j];
                let t2 = after[xi * y + j];
                prop_assert!(t2 + 1e-6 >= t1, "decrease at (x={}, y={}) from {} to {}", xi, j, t1, t2);
            }
        }
    }

    #[test]
    fn monotonicity_sparse(seed in any::<u64>(), x in 1usize..=16, z in 1usize..=16, y in 1usize..=16, p_i in 5u8..=20, delta_i in 0u8..=50) {
        let p = (p_i as f32) / 100.0;
        let (mut r_rows, mut r_cols, mut r_vals) = gen_sparse_coo(x, z, p, seed);
        let (s_rows, s_cols, s_vals) = gen_sparse_coo(z, y, p, seed ^ 0xDEAD_BEEF_DEAD_BEEF);
        prop_assume!(!r_rows.is_empty());
        let base = compose_binary_sparse_prob_or(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y);
        let mut rng = StdRng::seed_from_u64(seed ^ 0xF0F0_EEEE_DDDD_CCCC);
        let ridx = rng.gen_range(0..r_vals.len());
        let xi = r_rows[ridx];
        let delta = (delta_i as f32) / 1000.0;
        let new_val = clamp01(r_vals[ridx] + delta);
        if new_val < r_vals[ridx] + 1e-12 {
            prop_assert!(true);
        } else {
            r_vals[ridx] = new_val;
            let after = compose_binary_sparse_prob_or(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y);
            for j in 0..y {
                let t1 = base[xi * y + j];
                let t2 = after[xi * y + j];
                prop_assert!(t2 + 1e-6 >= t1, "decrease at (x={}, y={}) from {} to {}", xi, j, t1, t2);
            }
        }
    }

    #[test]
    fn algebraic_sanity_permutation_z_dense(seed in any::<u64>(), perm_seed in any::<u64>(), x in 1usize..=6, z in 1usize..=6, y in 1usize..=6) {
        let (a, b) = gen_dense(x, z, y, seed);
        let ord = make_perm(z, perm_seed);
        let (ap, bp) = permute_dense_z(&a, x, z, &b, y, &ord);
        let out = compose_binary_dense_prob_or(&a, x, z, &b, y);
        let outp = compose_binary_dense_prob_or(&ap, x, z, &bp, y);
        for i in 0..(x * y) {
            prop_assert!((out[i] - outp[i]).abs() <= 5e-6, "perm diff at {}: {} vs {}", i, out[i], outp[i]);
        }
    }

    #[test]
    fn algebraic_sanity_permutation_z_sparse(seed in any::<u64>(), perm_seed in any::<u64>(), x in 1usize..=8, z in 1usize..=8, y in 1usize..=8, p_i in 5u8..=20) {
        let p = (p_i as f32) / 100.0;
        let (r_rows, r_cols, r_vals) = gen_sparse_coo(x, z, p, seed);
        let (s_rows, s_cols, s_vals) = gen_sparse_coo(z, y, p, seed ^ 0xBADC_0FFE_BADC_0FFE);
        let out = compose_binary_sparse_prob_or(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y);
        let ord = make_perm(z, perm_seed);
        let (rr_p, rc_p, rv_p, sr_p, sc_p, sv_p) =
            permute_sparse_z(&r_rows, &r_cols, &r_vals, x, z, &s_rows, &s_cols, &s_vals, y, &ord);
        let outp = compose_binary_sparse_prob_or(&rr_p, &rc_p, &rv_p, x, z, &sr_p, &sc_p, &sv_p, y);
        for i in 0..(x * y) {
            prop_assert!((out[i] - outp[i]).abs() <= 5e-6, "perm diff at {}: {} vs {}", i, out[i], outp[i]);
        }
    }
}