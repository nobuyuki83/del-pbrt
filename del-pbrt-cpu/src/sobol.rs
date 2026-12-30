//! Quasi-Monte Carlo sampling with the Owen-scrambled Sobol sequence
//!
//! The dimensions are padded: every pair of the dimensions is the 2D Sobol sequence, which is
//! shuffled and scrambled independently of the other pairs. Unlike the high-dimensional Sobol
//! sequence, all the pairs are well stratified even if the number of the samples is small.
//!
//! * Burley, "Practical Hash-based Owen Scrambling", JCGT 2020
//! * the hash function is the one of `FastOwenScrambler` in pbrt-v4

use std::convert::Infallible;

/// Random numbers for the sampling of a path
pub trait PathRng: rand::Rng {
    /// Called by the integrators at every vertex of a path before drawing the numbers for it.
    /// It keeps the correspondence between the dimensions and the decisions in the path,
    /// even if the number of the draws at a vertex depends on the path.
    /// Independent random numbers do not need it.
    fn start_vertex(&mut self, _i_vertex: usize) {}
}

impl PathRng for rand_chacha::ChaCha8Rng {}
impl PathRng for rand_chacha::ChaCha12Rng {}
impl PathRng for rand_chacha::ChaCha20Rng {}

/// The first two dimensions of the Sobol sequence, which are a (0,2)-sequence in base 2.
/// Divide by 2^32 to make them in `[0, 1)`.
pub fn sobol2(index: u32) -> [u32; 2] {
    let mut y = 0u32;
    let mut column = 1u32 << 31;
    let mut i = index;
    while i != 0 {
        if i & 1 != 0 {
            y ^= column;
        }
        i >>= 1;
        column ^= column >> 1;
    }
    [index.reverse_bits(), y]
}

/// Flip each bit depending on the seed and the bits higher than it (nested uniform scrambling)
pub fn owen_scramble(v: u32, seed: u32) -> u32 {
    let mut v = v.reverse_bits();
    v ^= v.wrapping_mul(0x3d20adea);
    v = v.wrapping_add(seed);
    v = v.wrapping_mul((seed >> 16) | 1);
    v ^= v.wrapping_mul(0x05526c56);
    v ^= v.wrapping_mul(0x53a22864);
    v.reverse_bits()
}

/// the finalizer of SplitMix64
fn mix(v: u64) -> u64 {
    let mut z = v.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Padded Sobol sampler with the Owen scrambling.
///
/// One draw of `f32` or `f64` is one dimension. It can be passed wherever `rand::Rng` is
/// expected, but the numbers have low discrepancy only across the sample indices:
/// call [`SobolRng::start_sample`] for each sample.
/// The number of samples had better be a power of two.
pub struct SobolRng {
    seed: u64,
    i_sample: u32,
    /// seed for the current vertex
    seed_vertex: u64,
    /// next dimension in the current vertex
    i_dim: u32,
}

impl SobolRng {
    /// * `seed` - different seeds (e.g., pixel indices) give independent randomizations
    pub fn new(seed: u64) -> Self {
        let mut rng = SobolRng {
            seed: mix(seed),
            i_sample: 0,
            seed_vertex: 0,
            i_dim: 0,
        };
        rng.start_sample(0);
        rng
    }

    /// Go to the first dimension of the sample.
    /// The dimensions until the first `start_vertex` are for the camera.
    pub fn start_sample(&mut self, i_sample: u32) {
        self.i_sample = i_sample;
        self.seed_vertex = mix(self.seed);
        self.i_dim = 0;
    }

    /// # Return
    /// the sample in the next dimension, and the seed specific to the dimension
    fn next_dim(&mut self) -> (u32, u64) {
        let (i_pair, i_axis) = (self.i_dim / 2, (self.i_dim % 2) as usize);
        self.i_dim += 1;
        let seed_pair = mix(self.seed_vertex ^ i_pair as u64);
        // Shuffling the order decorrelates the pairs. Scrambling the index maps every aligned
        // block of 2^k indices to such a block, so the stratification is kept.
        let index = owen_scramble(self.i_sample, seed_pair as u32);
        let seed_dim = mix(seed_pair ^ (1 + i_axis as u64));
        let v = owen_scramble(sobol2(index)[i_axis], seed_dim as u32);
        (v, seed_dim)
    }
}

impl PathRng for SobolRng {
    fn start_vertex(&mut self, i_vertex: usize) {
        self.seed_vertex = mix(self.seed ^ (1 + i_vertex as u64));
        self.i_dim = 0;
    }
}

impl rand::TryRng for SobolRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(self.next_dim().0)
    }

    /// one dimension, whose lower bits are just random
    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        let (v, seed_dim) = self.next_dim();
        let low = mix(seed_dim ^ self.i_sample as u64) >> 32;
        Ok(((v as u64) << 32) | low)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(4) {
            let v = self.next_dim().0.to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    /// every elementary interval of the area 1/2^m has exactly one of the 2^m points
    fn assert_is_net(points: &[[f32; 2]]) {
        let m = points.len().ilog2();
        assert_eq!(points.len(), 1 << m);
        for mx in 0..=m {
            let (nx, ny) = (1usize << mx, 1usize << (m - mx));
            let mut count = vec![0; points.len()];
            for p in points {
                assert!(p.iter().all(|v| (0f32..1f32).contains(v)));
                let ix = (p[0] * nx as f32) as usize;
                let iy = (p[1] * ny as f32) as usize;
                count[iy * nx + ix] += 1;
            }
            assert!(count.iter().all(|&c| c == 1), "{nx} {ny}");
        }
    }

    #[test]
    fn test_sobol2_first_points() {
        let points = [0, 1, 2, 3].map(|i| sobol2(i).map(|v| v as f64 / 2f64.powi(32)));
        assert_eq!(points, [[0., 0.], [0.5, 0.5], [0.25, 0.75], [0.75, 0.25]]);
    }

    /// the stratification survives the scrambling, in all the pairs of the dimensions
    #[test]
    fn test_sobol_rng_is_stratified() {
        for seed in 0..20 {
            let mut rng = SobolRng::new(seed);
            // the second block of the samples is also stratified by itself
            for i_block in 0..2 {
                let mut pairs = vec![vec![]; 9];
                for i in 0..64 {
                    rng.start_sample(i_block * 64 + i);
                    for (i_pair, points) in pairs.iter_mut().enumerate() {
                        if i_pair % 3 == 0 {
                            rng.start_vertex(i_pair / 3);
                        }
                        points.push([rng.random::<f32>(), rng.random::<f32>()]);
                    }
                }
                pairs.iter().for_each(|points| assert_is_net(points));
            }
        }
    }

    /// The estimates are unbiased, and have less variance than the independent sampling.
    /// The integrand has the product of different vertices, which is wrong if they are correlated.
    #[test]
    fn test_sobol_rng_integration() {
        use rand::SeedableRng;
        let integrand = |rng: &mut dyn FnMut(usize) -> [f64; 2]| {
            let ([a, b], [c, d]) = (rng(0), rng(1));
            (a * b + c * d) * (1. + a * c)
        };
        // E[ab + cd + a^2bc + ac^2d]
        let expected = 0.25 + 0.25 + 2. / 3. / 4.;
        let (num_trial, num_sample) = (4000, 16);
        let mut stats = [[0f64; 2]; 2];
        for i_trial in 0..num_trial {
            let mut sobol = SobolRng::new(i_trial);
            let mut chacha = rand_chacha::ChaChaRng::seed_from_u64(i_trial);
            let mut est = [0f64; 2];
            for i_sample in 0..num_sample {
                sobol.start_sample(i_sample);
                est[0] += integrand(&mut |i_vertex| {
                    sobol.start_vertex(i_vertex);
                    [sobol.random(), sobol.random()]
                });
                est[1] += integrand(&mut |_| [chacha.random(), chacha.random()]);
            }
            for (stat, est) in stats.iter_mut().zip(est) {
                let diff = est / num_sample as f64 - expected;
                stat[0] += diff / num_trial as f64;
                stat[1] += diff * diff / num_trial as f64;
            }
        }
        for [bias, mse] in stats {
            let std_err = (mse / num_trial as f64).sqrt();
            assert!(bias.abs() < 4. * std_err, "{bias} {std_err}");
        }
        assert!(stats[0][1] < 0.3 * stats[1][1], "{stats:?}");
    }
}
