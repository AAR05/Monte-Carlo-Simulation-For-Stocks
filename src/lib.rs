//! Multithreaded path simulation and percentile bands, called from mc_engine.py through ctypes.
use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};
use rand_distr::{Distribution, Poisson, StandardNormal};
use rayon::prelude::*;
use std::slice::{from_raw_parts, from_raw_parts_mut};

fn normal(rng: &mut Xoshiro256PlusPlus) -> f64 {
    StandardNormal.sample(rng)
}

/// Fill each row with one path. `log_return` builds a path's stepper: a closure that
/// returns the next log return.
fn fill_paths<S: FnMut(&mut Xoshiro256PlusPlus) -> f64>(
    out: &mut [f64],
    cols: usize,
    s0: f64,
    seed: u64,
    log_return: impl Fn() -> S + Sync,
) {
    // One stream per path, so results do not depend on the thread count. The seed is
    // scrambled first, otherwise seed 1 path 1 would repeat seed 2 path 0.
    let base = Xoshiro256PlusPlus::seed_from_u64(seed).next_u64();
    out.par_chunks_exact_mut(cols).enumerate().for_each(|(i, row)| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(base.wrapping_add(i as u64));
        let mut step = log_return();
        let mut x = 0.0;
        row[0] = s0;
        for price in &mut row[1..] {
            x += step(&mut rng);
            *price = s0 * x.exp();
        }
    });
}

/// Merton jump diffusion; `lambda = 0` is plain GBM.
///
/// # Safety
/// `out` must point to `n_paths * (steps + 1)` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn simulate_jumps(
    s0: f64, mu: f64, sigma: f64, lambda: f64, mu_jump: f64, sigma_jump: f64, dt: f64,
    n_paths: usize, steps: usize, seed: u64, out: *mut f64,
) {
    let out = unsafe { from_raw_parts_mut(out, n_paths * (steps + 1)) };
    let compensator = lambda * ((mu_jump + 0.5 * sigma_jump * sigma_jump).exp() - 1.0);
    let drift = (mu - compensator - 0.5 * sigma * sigma) * dt;
    let vol = sigma * dt.sqrt();
    let jumps = Poisson::new(lambda * dt).ok(); // None when lambda is 0
    fill_paths(out, steps + 1, s0, seed, || {
        |rng: &mut Xoshiro256PlusPlus| {
            let mut x = drift + vol * normal(rng);
            let count = jumps.map_or(0.0, |poisson| poisson.sample(rng));
            if count > 0.0 {
                x += count * mu_jump + count.sqrt() * sigma_jump * normal(rng);
            }
            x
        }
    });
}

/// Heston with full-truncation Euler variance steps.
///
/// # Safety
/// `out` must point to `n_paths * (steps + 1)` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn simulate_heston(
    s0: f64, mu: f64, v0: f64, kappa: f64, theta: f64, sigma_v: f64, rho: f64, dt: f64,
    n_paths: usize, steps: usize, seed: u64, out: *mut f64,
) {
    let out = unsafe { from_raw_parts_mut(out, n_paths * (steps + 1)) };
    let rho_bar = (1.0 - rho * rho).sqrt();
    fill_paths(out, steps + 1, s0, seed, || {
        let mut v = v0;
        move |rng: &mut Xoshiro256PlusPlus| {
            let z = normal(rng);
            let z_v = rho * z + rho_bar * normal(rng);
            let v_pos = v.max(0.0);
            let root = (v_pos * dt).sqrt();
            v += kappa * (theta - v_pos) * dt + sigma_v * root * z_v;
            (mu - 0.5 * v_pos) * dt + root * z
        }
    });
}

/// Mean, 5th, 50th and 95th percentile (np.percentile's linear interpolation) per time step.
///
/// # Safety
/// `paths` must point to `n_paths * cols` doubles and `out` to `cols * 4` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn path_bands(paths: *const f64, n_paths: usize, cols: usize, out: *mut f64) {
    const BLOCK: usize = 8; // copy one cache line of columns per pass over the rows
    let paths = unsafe { from_raw_parts(paths, n_paths * cols) };
    let out = unsafe { from_raw_parts_mut(out, cols * 4) };
    out.par_chunks_mut(BLOCK * 4).enumerate().for_each(|(block, bands)| {
        let (begin, width) = (block * BLOCK, bands.len() / 4);
        let mut buffer = vec![0.0; width * n_paths];
        for (i, row) in paths.chunks_exact(cols).enumerate() {
            for (c, price) in row[begin..begin + width].iter().enumerate() {
                buffer[c * n_paths + i] = *price;
            }
        }
        for (column, band) in buffer.chunks_exact_mut(n_paths).zip(bands.chunks_exact_mut(4)) {
            band[0] = column.iter().sum::<f64>() / n_paths as f64;
            for (value, quantile) in band[1..].iter_mut().zip([0.05, 0.50, 0.95]) {
                let position = quantile * (n_paths - 1) as f64;
                let (_, low, above) =
                    column.select_nth_unstable_by(position as usize, f64::total_cmp);
                let high = above.iter().copied().reduce(f64::min).unwrap_or(*low);
                *value = *low + position.fract() * (high - *low);
            }
        }
    });
}
