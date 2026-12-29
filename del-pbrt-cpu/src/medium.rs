//! Participating media

/// Medium whose scattering properties are constant over its extent
#[derive(Debug, Clone, PartialEq)]
pub struct HomogeneousMedium {
    /// absorption coefficient (1/length)
    pub sigma_a: [f32; 3],
    /// scattering coefficient (1/length)
    pub sigma_s: [f32; 3],
    /// asymmetry parameter of the Henyey-Greenstein phase function
    pub g: f32,
}

/// Event sampled along a ray segment. `weight` is the transmittance
/// (multiplied by `sigma_s` for `Scatter`) divided by the probability of the event.
#[derive(Debug, Clone, PartialEq)]
pub enum MediumEvent {
    /// the light is scattered at the distance `t`
    Scatter { t: f32, weight: [f32; 3] },
    /// the ray passes through the segment
    Pass { weight: [f32; 3] },
}

impl HomogeneousMedium {
    /// extinction coefficient
    pub fn sigma_t(&self) -> [f32; 3] {
        std::array::from_fn(|i| self.sigma_a[i] + self.sigma_s[i])
    }

    /// Fraction of the light that is neither absorbed nor scattered over `distance` (Beer-Lambert).
    /// `distance` can be infinite.
    pub fn transmittance(&self, distance: f32) -> [f32; 3] {
        self.sigma_t().map(|s| {
            if s == 0. {
                1. // avoid 0 * infinity
            } else {
                (-s * distance).exp()
            }
        })
    }

    /// Sample the event on the ray segment with the length `t_max` (can be infinite).
    ///
    /// The distance is sampled in proportion to the transmittance of a color channel
    /// chosen uniformly, and the pdf is averaged over the channels.
    pub fn sample_event(&self, t_max: f32, rnd: &[f32; 2]) -> MediumEvent {
        let sigma_t = self.sigma_t();
        let sigma = sigma_t[((rnd[0] * 3.) as usize).min(2)];
        let t = if sigma == 0. {
            f32::INFINITY
        } else {
            -(1. - rnd[1]).ln() / sigma
        };
        if t < t_max {
            let tr = self.transmittance(t);
            let pdf = (0..3).map(|i| sigma_t[i] * tr[i]).sum::<f32>() / 3.;
            let weight = std::array::from_fn(|i| tr[i] * self.sigma_s[i] / pdf);
            MediumEvent::Scatter { t, weight }
        } else {
            let tr = self.transmittance(t_max);
            let pdf = tr.iter().sum::<f32>() / 3.;
            if pdf == 0. {
                return MediumEvent::Pass { weight: [0.; 3] };
            }
            let weight = tr.map(|v| v / pdf);
            MediumEvent::Pass { weight }
        }
    }
}

/// Henyey-Greenstein phase function, which is also the pdf (w.r.t. the solid angle)
/// of `sample_henyey_greenstein`.
/// * `cos_theta` - cosine between the light directions before and after the scattering
///   (`1` for the light going straight)
/// * `g` - mean cosine (positive for forward scattering)
pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let denom = (1. + g * g - 2. * g * cos_theta).max(f32::MIN_POSITIVE);
    std::f32::consts::FRAC_1_PI * 0.25 * (1. - g * g) / (denom * denom.sqrt())
}

/// Sample the direction after the scattering in proportion to the phase function
/// * `uvec_in` - unit direction in which the ray travels before the scattering
/// # Return
/// (direction: [f32;3], pdf: f32)
pub fn sample_henyey_greenstein(uvec_in: &[f32; 3], g: f32, rnd: &[f32; 2]) -> ([f32; 3], f32) {
    let cos_theta = if g.abs() < 1.0e-3 {
        1. - 2. * rnd[0] // the formula below is unstable around g = 0
    } else {
        let s = (1. - g * g) / (1. - g + 2. * g * rnd[0]);
        (1. + g * g - s * s) / (2. * g)
    }
    .clamp(-1., 1.);
    let sin_theta = (1. - cos_theta * cos_theta).sqrt();
    let phi = 2. * std::f32::consts::PI * rnd[1];
    let (x, y) = del_geo_core::vec3::basis_xy_from_basis_z(uvec_in);
    let (cx, cy) = (sin_theta * phi.cos(), sin_theta * phi.sin());
    let dir = std::array::from_fn(|i| cx * x[i] + cy * y[i] + cos_theta * uvec_in[i]);
    (
        del_geo_core::vec3::normalize(&dir),
        henyey_greenstein(cos_theta, g),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn test_henyey_greenstein() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for g in [-0.7f32, 0., 0.3, 0.9] {
            // the integral over the sphere is one and the mean cosine is g
            let n = 100_000;
            let (mut sum, mut mean) = (0f64, 0f64);
            for i in 0..n {
                let c = -1. + 2. * (i as f64 + 0.5) / n as f64;
                let w = 2. * std::f64::consts::PI * 2. / n as f64;
                let p = henyey_greenstein(c as f32, g) as f64;
                sum += p * w;
                mean += p * w * c;
            }
            assert!((sum - 1.).abs() < 1.0e-3, "{g} {sum}");
            assert!((mean - g as f64).abs() < 1.0e-3, "{g} {mean}");
            // sampling
            let uvec_in = del_geo_core::vec3::normalize(&[0.3f32, -0.5, 0.8]);
            let mut mean = 0f64;
            for _ in 0..n {
                let rnd = [rng.random(), rng.random()];
                let (dir, pdf) = sample_henyey_greenstein(&uvec_in, g, &rnd);
                let c = del_geo_core::vec3::dot(&dir, &uvec_in);
                let pdf1 = henyey_greenstein(c, g);
                assert!((pdf - pdf1).abs() < 1.0e-2 * pdf, "{g} {pdf} {pdf1}");
                mean += c as f64 / n as f64;
            }
            assert!((mean - g as f64).abs() < 1.0e-2, "{g} {mean}");
        }
    }

    #[test]
    fn test_sample_event() {
        // one of the channels does not interact with the medium
        let medium = HomogeneousMedium {
            sigma_a: [0.5, 0., 0.1],
            sigma_s: [1., 0., 0.3],
            g: 0.,
        };
        let t_max = 1.5;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let n = 200_000;
        let (mut scatter, mut pass) = ([0f64; 3], [0f64; 3]);
        for _ in 0..n {
            let (sum, weight) = match medium.sample_event(t_max, &[rng.random(), rng.random()]) {
                MediumEvent::Scatter { t, weight } => {
                    assert!(t < t_max);
                    (&mut scatter, weight)
                }
                MediumEvent::Pass { weight } => (&mut pass, weight),
            };
            (0..3).for_each(|i| sum[i] += weight[i] as f64 / n as f64);
        }
        let (tr, sigma_t) = (medium.transmittance(t_max), medium.sigma_t());
        for i in 0..3 {
            assert!((pass[i] - tr[i] as f64).abs() < 1.0e-2);
            let albedo = medium.sigma_s[i] / sigma_t[i].max(f32::MIN_POSITIVE);
            assert!((scatter[i] - (albedo * (1. - tr[i])) as f64).abs() < 1.0e-2);
        }
        // no interaction at all, and a ray going to infinity
        let vacuum = HomogeneousMedium {
            sigma_a: [0.; 3],
            sigma_s: [0.; 3],
            g: 0.,
        };
        let event = vacuum.sample_event(f32::INFINITY, &[0., 0.]);
        assert_eq!(event, MediumEvent::Pass { weight: [1.; 3] });
        assert_eq!(medium.transmittance(f32::INFINITY), [0., 1., 0.]);
    }
}
