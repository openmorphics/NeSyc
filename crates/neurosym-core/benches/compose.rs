use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rand::distributions::Uniform;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Duration;

use neurosym_core::{compose_binary_dense_prob_or, compose_binary_sparse_prob_or};

const EPS: f32 = 1e-7;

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

fn bench_config() -> Criterion {
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(500))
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

    let mut i = 0;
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

    let mut rows = Vec::with_capacity(nnz);
    let mut cols = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        rows.push(rng.gen_range(0..x));
        cols.push(rng.gen_range(0..z));
    }

    let dist_val = Uniform::<f32>::new_inclusive(EPS, 1.0 - EPS);
    let vals: Vec<f32> = (0..nnz).map(|_| rng.sample(dist_val)).collect();

    coalesce_coo(rows, cols, vals)
}

fn bench_dense_small(c: &mut Criterion) {
    let (x, z, y) = (64usize, 64usize, 64usize);
    let (a, b) = gen_dense(x, z, y, 1);
    c.bench_function("compose_dense_small_64x64x64", |bch| {
        bch.iter(|| {
            let out = compose_binary_dense_prob_or(black_box(&a), x, z, black_box(&b), y);
            black_box(out);
        })
    });
}

fn bench_dense_medium(c: &mut Criterion) {
    let (x, z, y) = (128usize, 128usize, 128usize);
    let (a, b) = gen_dense(x, z, y, 2);
    c.bench_function("compose_dense_medium_128x128x128", |bch| {
        bch.iter(|| {
            let out = compose_binary_dense_prob_or(black_box(&a), x, z, black_box(&b), y);
            black_box(out);
        })
    });
}

fn bench_sparse_small_p001(c: &mut Criterion) {
    let (x, z, y) = (512usize, 512usize, 512usize);
    let p = 0.01f32;
    let (r_rows, r_cols, r_vals) = gen_sparse_coo(x, z, p, 3);
    let (s_rows, s_cols, s_vals) = gen_sparse_coo(z, y, p, 4);
    c.bench_function("compose_sparse_small_512_p001", |bch| {
        bch.iter(|| {
            let out = compose_binary_sparse_prob_or(
                black_box(&r_rows),
                black_box(&r_cols),
                black_box(&r_vals),
                x,
                z,
                black_box(&s_rows),
                black_box(&s_cols),
                black_box(&s_vals),
                y,
            );
            black_box(out);
        })
    });
}

fn bench_sparse_small_p005(c: &mut Criterion) {
    let (x, z, y) = (512usize, 512usize, 512usize);
    let p = 0.05f32;
    let (r_rows, r_cols, r_vals) = gen_sparse_coo(x, z, p, 5);
    let (s_rows, s_cols, s_vals) = gen_sparse_coo(z, y, p, 6);
    c.bench_function("compose_sparse_small_512_p005", |bch| {
        bch.iter(|| {
            let out = compose_binary_sparse_prob_or(
                black_box(&r_rows),
                black_box(&r_cols),
                black_box(&r_vals),
                x,
                z,
                black_box(&s_rows),
                black_box(&s_cols),
                black_box(&s_vals),
                y,
            );
            black_box(out);
        })
    });
}

criterion_group! {
    name = compose;
    config = bench_config();
    targets = bench_dense_small, bench_dense_medium, bench_sparse_small_p001, bench_sparse_small_p005
}
criterion_main!(compose);