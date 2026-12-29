//! Participating media

use rand::RngExt;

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

/// Procedural cloud, compatible with the "cloud" medium of pbrt-v4
#[derive(Debug, Clone)]
pub struct CloudMedium {
    /// absorption coefficient (1/length) where the density is one
    pub sigma_a: [f32; 3],
    /// scattering coefficient (1/length) where the density is one
    pub sigma_s: [f32; 3],
    /// asymmetry parameter of the Henyey-Greenstein phase function
    pub g: f32,
    /// scale of the density
    pub density: f32,
    /// amount of the perturbation of the shape
    pub wispiness: f32,
    /// frequency of the noise
    pub frequency: f32,
    /// the medium exists only in this box in the medium coordinates
    pub aabb: [f32; 6],
    pub transform_world2medium: [f32; 16],
}

impl CloudMedium {
    /// density between zero and one
    /// * `p` - position in the medium coordinates. The density decreases with the altitude `p[1]`.
    pub fn density_at(&self, p: &[f32; 3]) -> f32 {
        use crate::noise::{perlin, perlin_gradient};
        use del_geo_core::vec3;
        let mut q = vec3::scale(p, self.frequency);
        if self.wispiness > 0. {
            let (mut omega, mut lambda) = (0.05 * self.wispiness, 10.);
            for _ in 0..2 {
                q = vec3::axpy(omega, &perlin_gradient(&vec3::scale(&q, lambda)), &q);
                omega *= 0.5;
                lambda *= 1.99;
            }
        }
        let mut d = 0.;
        let (mut omega, mut lambda) = (0.5, 1.);
        for _ in 0..5 {
            d += omega * perlin(&vec3::scale(&q, lambda));
            omega *= 0.5;
            lambda *= 1.99;
        }
        let d = ((1. - p[1]) * 4.5 * self.density * d).clamp(0., 1.);
        (d + 2. * (0.5 - p[1]).max(0.)).clamp(0., 1.)
    }
}

#[derive(Debug, Clone)]
pub enum Medium {
    Homogeneous(HomogeneousMedium),
    Cloud(CloudMedium),
}

impl Medium {
    /// asymmetry parameter of the Henyey-Greenstein phase function
    pub fn g(&self) -> f32 {
        match self {
            Medium::Homogeneous(m) => m.g,
            Medium::Cloud(m) => m.g,
        }
    }

    /// Sample the event on the ray segment with the length `t_max` (can be infinite).
    /// * `ray_dir` - unit vector
    pub fn sample_event<RNG: rand::Rng>(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
        rng: &mut RNG,
    ) -> MediumEvent {
        match self {
            Medium::Homogeneous(m) => m.sample_event(t_max, &[rng.random(), rng.random()]),
            Medium::Cloud(m) => {
                let Some(tracking) = NullCollision::new(m, ray_org, ray_dir, t_max) else {
                    return MediumEvent::Pass { weight: [1.; 3] };
                };
                tracking.sample_event(rng)
            }
        }
    }

    /// Unbiased estimation of the transmittance of the ray segment with the length `t_max`
    /// (can be infinite).
    /// * `ray_dir` - unit vector
    pub fn transmittance<RNG: rand::Rng>(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
        rng: &mut RNG,
    ) -> [f32; 3] {
        match self {
            Medium::Homogeneous(m) => m.transmittance(t_max),
            Medium::Cloud(m) => match NullCollision::new(m, ray_org, ray_dir, t_max) {
                Some(tracking) => tracking.transmittance(rng),
                None => [1.; 3],
            },
        }
    }
}

/// Ray segment in a heterogeneous medium, where the null-collision is added
/// to make the collision coefficient uniform.
struct NullCollision<'a> {
    medium: &'a CloudMedium,
    /// ray in the medium coordinates. The ray parameter is the distance in the world coordinates.
    ray_org: [f32; 3],
    ray_dir: [f32; 3],
    /// range of the ray parameter where the medium exists
    range: (f32, f32),
    /// upper bound of the extinction coefficient of all the color channels
    majorant: f32,
}

impl<'a> NullCollision<'a> {
    /// `None` if the ray segment does not collide with the medium
    fn new(
        medium: &'a CloudMedium,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
    ) -> Option<Self> {
        use del_geo_core::mat4_col_major;
        let world2medium = &medium.transform_world2medium;
        let ray_org = mat4_col_major::transform_homogeneous(world2medium, ray_org)?.0;
        let ray_dir = mat4_col_major::transform_direction(world2medium, ray_dir);
        let (t0, t1) = del_geo_core::aabb::intersections_against_ray::<f32, 3, 6>(
            &medium.aabb,
            &ray_org,
            &ray_dir,
        )?;
        let range = (t0.max(0.), t1.min(t_max));
        let majorant = (0..3)
            .map(|i| medium.sigma_a[i] + medium.sigma_s[i])
            .fold(0., f32::max);
        (range.0 < range.1 && majorant > 0.).then_some(NullCollision {
            medium,
            ray_org,
            ray_dir,
            range,
            majorant,
        })
    }

    /// sample the distance to the next collision, `None` if the ray passes through the segment
    fn next_collision<RNG: rand::Rng>(&self, t: f32, rng: &mut RNG) -> Option<f32> {
        let t = t - (1. - rng.random::<f32>()).ln() / self.majorant;
        (t < self.range.1).then_some(t)
    }

    /// density at the ray parameter `t`
    fn density_at(&self, t: f32) -> f32 {
        let p = del_geo_core::vec3::axpy(t, &self.ray_dir, &self.ray_org);
        self.medium.density_at(&p)
    }

    /// Delta tracking. The absorption is not sampled but multiplied to the weight.
    fn sample_event<RNG: rand::Rng>(&self, rng: &mut RNG) -> MediumEvent {
        let CloudMedium {
            sigma_a, sigma_s, ..
        } = self.medium;
        let mut weight = [1f32; 3];
        let mut t = self.range.0;
        while let Some(t_next) = self.next_collision(t, rng) {
            t = t_next;
            let density = self.density_at(t);
            // ratio of the scattering and the null-collision to the majorant
            let scatter = sigma_s.map(|s| density * s / self.majorant);
            let null: [f32; 3] = std::array::from_fn(|i| {
                (1. - density * (sigma_a[i] + sigma_s[i]) / self.majorant).max(0.)
            });
            let sum_scatter: f32 = scatter.iter().sum();
            let sum: f32 = sum_scatter + null.iter().sum::<f32>();
            if sum == 0. {
                // everything is absorbed
                return MediumEvent::Scatter { t, weight: [0.; 3] };
            }
            let prob_scatter = sum_scatter / sum;
            if rng.random::<f32>() < prob_scatter {
                let weight = std::array::from_fn(|i| weight[i] * scatter[i] / prob_scatter);
                return MediumEvent::Scatter { t, weight };
            }
            weight = std::array::from_fn(|i| weight[i] * null[i] / (1. - prob_scatter));
        }
        MediumEvent::Pass { weight }
    }

    /// Ratio tracking
    fn transmittance<RNG: rand::Rng>(&self, rng: &mut RNG) -> [f32; 3] {
        let CloudMedium {
            sigma_a, sigma_s, ..
        } = self.medium;
        let mut transmittance = [1f32; 3];
        let mut t = self.range.0;
        while let Some(t_next) = self.next_collision(t, rng) {
            t = t_next;
            let density = self.density_at(t);
            transmittance = std::array::from_fn(|i| {
                let extinction = density * (sigma_a[i] + sigma_s[i]) / self.majorant;
                transmittance[i] * (1. - extinction).max(0.)
            });
            // russian roulette
            let max = transmittance.iter().fold(0f32, |a, &b| a.max(b));
            if max < 0.05 {
                const PROB_CONTINUE: f32 = 0.25;
                if max == 0. || rng.random::<f32>() >= PROB_CONTINUE {
                    return [0.; 3];
                }
                transmittance = transmittance.map(|v| v / PROB_CONTINUE);
            }
        }
        transmittance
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
    use rand::SeedableRng;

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

    /// The tracking is compared with the numerical integration along a ray
    #[test]
    fn test_cloud_tracking() {
        // the scale of the medium must not change the coefficients in the world coordinates
        let cloud = CloudMedium {
            sigma_a: [0.5, 0.1, 0.],
            sigma_s: [3., 2., 1.],
            g: 0.,
            density: 2.,
            wispiness: 1.,
            frequency: 5.,
            aabb: [0., 0., 0., 1., 1., 1.],
            transform_world2medium: del_geo_core::mat4_col_major::from_scale_uniform(0.5),
        };
        let (org, dir) = ([-0.5f32, 1.2, 0.3], [0.8f32, 0., 0.6]);
        // expectation
        let (n, t_max) = (20_000, 2.5f32);
        let dt = t_max / n as f32;
        let mut depth = 0.; // integral of the density
        let mut expected_scatter = [0f32; 3];
        for i in 0..n {
            let p = del_geo_core::vec3::axpy((i as f32 + 0.5) * dt, &dir, &org);
            let p = del_geo_core::vec3::scale(&p, 0.5);
            let is_in = (0..3).all(|i| p[i] >= 0. && p[i] <= 1.);
            let density = if is_in { cloud.density_at(&p) } else { 0. };
            depth += density * dt * 0.5;
            for i in 0..3 {
                let tr = (-(cloud.sigma_a[i] + cloud.sigma_s[i]) * depth).exp();
                expected_scatter[i] += tr * density * cloud.sigma_s[i] * dt;
            }
            depth += density * dt * 0.5;
        }
        assert!(depth > 0.1, "{depth}");
        let expected_pass: [f32; 3] =
            std::array::from_fn(|i| (-(cloud.sigma_a[i] + cloud.sigma_s[i]) * depth).exp());
        // estimation
        let medium = Medium::Cloud(cloud);
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let num_sample = 200_000;
        let mut sum = [[0f64; 3]; 3];
        for _ in 0..num_sample {
            let tr = medium.transmittance(&org, &dir, t_max, &mut rng);
            let (k, weight) = match medium.sample_event(&org, &dir, t_max, &mut rng) {
                MediumEvent::Scatter { weight, .. } => (1, weight),
                MediumEvent::Pass { weight } => (2, weight),
            };
            for i in 0..3 {
                sum[0][i] += tr[i] as f64 / num_sample as f64;
                sum[k][i] += weight[i] as f64 / num_sample as f64;
            }
        }
        for i in 0..3 {
            for (k, expected) in [expected_pass, expected_scatter, expected_pass]
                .iter()
                .enumerate()
            {
                let err = (sum[k][i] as f32 - expected[i]).abs();
                assert!(err < 0.01, "{k} {i} {} {}", sum[k][i], expected[i]);
            }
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
