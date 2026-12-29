//! Path tracing in a scene that consists of participating media illuminated by an environment light

use crate::accel::Accel;
use crate::light::EnvironmentLight;
use crate::medium::{self, Medium, MediumEvent};
use del_geo_core::vec3::{self, Vec3};
use rand::RngExt;

/// media (indices of [`VolumeScene::mediums`]) separated by a surface, `None` for vacuum
#[derive(Debug, Clone, Copy)]
pub struct MediumInterface {
    /// the opposite side of the surface normal
    pub inside: Option<usize>,
    /// the side of the surface normal
    pub outside: Option<usize>,
}

pub struct VolumeScene {
    /// boundaries of the media, which do not reflect or refract the light
    pub accel: Accel,
    /// media separated by each instance in `accel`
    pub interfaces: Vec<MediumInterface>,
    pub mediums: Vec<Medium>,
    /// medium around the camera
    pub camera_medium: Option<usize>,
    pub light: EnvironmentLight,
}

impl VolumeScene {
    /// Find the next boundary of the media
    /// # Return
    /// `Some((distance, position to restart the ray, next medium))`
    fn next_boundary(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
    ) -> Option<(f32, [f32; 3], Option<usize>)> {
        let hit = self.accel.first_hit(ray_org, ray_dir, f32::INFINITY)?;
        let pos = vec3::axpy(hit.t, ray_dir, ray_org);
        let interface = &self.interfaces[hit.i_instance];
        let medium = if self.accel.normal_at(&hit, &pos).dot(ray_dir) < 0. {
            interface.inside
        } else {
            interface.outside
        };
        // offset to avoid hitting the same surface again
        let eps = 1.0e-5 * pos.iter().fold(1f32, |a, b| a.max(b.abs()));
        Some((hit.t, vec3::axpy(eps, ray_dir, &pos), medium))
    }

    /// Unbiased estimation of the transmittance from a point in the medium `i_medium` to infinity
    fn transmittance<RNG: rand::Rng>(
        &self,
        pos: &[f32; 3],
        dir: &[f32; 3],
        mut i_medium: Option<usize>,
        rng: &mut RNG,
    ) -> [f32; 3] {
        let mut transmittance = [1f32; 3];
        let mut pos = *pos;
        loop {
            let boundary = self.next_boundary(&pos, dir);
            if let Some(i_medium) = i_medium {
                let distance = boundary.map_or(f32::INFINITY, |b| b.0);
                let tr = self.mediums[i_medium].transmittance(&pos, dir, distance, rng);
                transmittance = transmittance.element_wise_mult(&tr);
            }
            match boundary {
                Some((_, pos_next, i_medium_next)) if transmittance != [0.; 3] => {
                    (pos, i_medium) = (pos_next, i_medium_next);
                }
                _ => return transmittance,
            }
        }
    }

    /// Radiance arriving at `ray_org` from the direction `ray_dir`
    /// * `max_scatter` - maximum number of the scattering in a path
    /// * `is_mis` - combine the light sampling with the sampling of the phase function (`true`)
    ///   or use only the latter (`false`). The expectations are the same.
    pub fn radiance<RNG: rand::Rng>(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        max_scatter: usize,
        rng: &mut RNG,
        is_mis: bool,
    ) -> [f32; 3] {
        let mut rad_out = [0f32; 3];
        let mut throughput = [1f32; 3];
        let mut pos = *ray_org;
        let mut dir = ray_dir.normalize();
        let mut i_medium = self.camera_medium;
        let mut num_scatter = 0;
        // pdf of the last sampling of the phase function, `None` for the camera ray
        let mut last_pdf: Option<f32> = None;
        loop {
            let boundary = self.next_boundary(&pos, &dir);
            let medium = i_medium.map(|i| &self.mediums[i]);
            let event = match medium {
                Some(medium) => {
                    let distance = boundary.map_or(f32::INFINITY, |b| b.0);
                    medium.sample_event(&pos, &dir, distance, rng)
                }
                None => MediumEvent::Pass { weight: [1.; 3] },
            };
            let (medium, t) = match (medium, event) {
                (Some(medium), MediumEvent::Scatter { t, weight }) => {
                    throughput = throughput.element_wise_mult(&weight);
                    (medium, t)
                }
                (_, MediumEvent::Scatter { .. }) => unreachable!("no scattering in vacuum"),
                (_, MediumEvent::Pass { weight }) => {
                    throughput = throughput.element_wise_mult(&weight);
                    if let Some((_, pos_next, i_medium_next)) = boundary {
                        (pos, i_medium) = (pos_next, i_medium_next);
                        continue;
                    }
                    // the ray reaches the environment
                    let (radiance, pdf_light) = self.light.radiance_and_pdf(&dir);
                    let mis_weight = match last_pdf {
                        Some(pdf) if is_mis => pdf / (pdf + pdf_light),
                        _ => 1.,
                    };
                    let rad = radiance.scale(mis_weight);
                    return rad_out.add(&rad.element_wise_mult(&throughput));
                }
            };
            if num_scatter == max_scatter {
                return rad_out;
            }
            num_scatter += 1;
            // russian roulette
            let prob = throughput.iter().fold(0f32, |a, &b| a.max(b)).min(1.);
            if rng.random::<f32>() >= prob {
                return rad_out;
            }
            throughput = throughput.scale(1. / prob);
            //
            pos = vec3::axpy(t, &dir, &pos);
            if is_mis {
                let (uvec_light, radiance, pdf_light) = self.light.sample(rng);
                let phase = medium::henyey_greenstein(dir.dot(&uvec_light), medium.g());
                let tr = self.transmittance(&pos, &uvec_light, i_medium, rng);
                // MIS weight divided by `pdf_light`
                let rad = radiance.scale(phase / (pdf_light + phase));
                let rad = rad.element_wise_mult(&tr).element_wise_mult(&throughput);
                rad_out = rad_out.add(&rad);
            }
            // the phase function and its pdf cancel out
            let rnd = [rng.random(), rng.random()];
            let (dir_next, pdf) = medium::sample_henyey_greenstein(&dir, medium.g(), &rnd);
            dir = dir_next;
            last_pdf = Some(pdf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{Geometry, Instance};
    use crate::medium::{CloudMedium, HomogeneousMedium};
    use del_geo_core::mat4_col_major;
    use rand::SeedableRng;

    /// spheres with the same center, whose insides are filled with the media
    fn concentric_spheres(
        radius_and_medium: Vec<(f32, Medium)>,
        light: EnvironmentLight,
    ) -> VolumeScene {
        let geometries: Vec<_> = radius_and_medium
            .iter()
            .map(|&(radius, _)| Geometry::Sphere { radius })
            .collect();
        let num = geometries.len();
        let transform = mat4_col_major::from_identity();
        let instances = (0..num)
            .map(|i| Instance::new(&geometries, i, transform, None, None))
            .collect();
        VolumeScene {
            accel: Accel::new(geometries, instances),
            // ordered from the outer sphere to the inner sphere
            interfaces: (0..num)
                .map(|i| MediumInterface {
                    inside: Some(i),
                    outside: i.checked_sub(1),
                })
                .collect(),
            mediums: radius_and_medium.into_iter().map(|v| v.1).collect(),
            camera_medium: None,
            light,
        }
    }

    fn homogeneous(sigma_a: [f32; 3], sigma_s: [f32; 3], g: f32) -> Medium {
        Medium::Homogeneous(HomogeneousMedium {
            sigma_a,
            sigma_s,
            g,
        })
    }

    fn cloud(sigma_a: [f32; 3], sigma_s: [f32; 3], aabb: [f32; 6]) -> Medium {
        Medium::Cloud(CloudMedium {
            sigma_a,
            sigma_s,
            g: 0.3,
            density: 2.,
            wispiness: 1.,
            frequency: 5.,
            aabb,
            transform_world2medium: mat4_col_major::from_identity(),
        })
    }

    fn estimate(scene: &VolumeScene, num_sample: usize, is_mis: bool) -> [f32; 3] {
        let (org, dir) = ([0.1, 0.2, -5.], [0., 0., 1.]);
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(is_mis as u64);
        let mut sum = [0f64; 3];
        for _ in 0..num_sample {
            let rad = scene.radiance(&org, &dir, 1000, &mut rng, is_mis);
            (0..3).for_each(|i| sum[i] += rad[i] as f64);
        }
        sum.map(|v| (v / num_sample as f64) as f32)
    }

    fn assert_near(actual: &[f32; 3], expected: &[f32; 3], tol: f32) {
        for i in 0..3 {
            let err = (actual[i] - expected[i]).abs() / expected[i];
            assert!(err < tol, "{actual:?} {expected:?}");
        }
    }

    /// absorption in the nested media
    #[test]
    fn test_nested_absorption() {
        let (sigma0, sigma1) = ([0.1, 0.2, 0.3], [0.5, 0., 0.1]);
        let scene = concentric_spheres(
            vec![
                (2., homogeneous(sigma0, [0.; 3], 0.)),
                (1., homogeneous(sigma1, [0.; 3], 0.)),
            ],
            EnvironmentLight::new_uniform([1., 2., 3.]),
        );
        let half_chord = |r: f32| (r * r - 0.05).sqrt();
        let (l0, l1) = (2. * half_chord(2.), 2. * half_chord(1.));
        let expected = std::array::from_fn(|i| {
            (i + 1) as f32 * (-sigma0[i] * (l0 - l1) - sigma1[i] * l1).exp()
        });
        for is_mis in [false, true] {
            assert_near(&estimate(&scene, 100_000, is_mis), &expected, 0.02);
        }
    }

    /// media without the absorption are invisible under the uniform light
    #[test]
    fn test_white_furnace() {
        let radiance = [1., 2., 3.];
        let scene = concentric_spheres(
            vec![
                (2., homogeneous([0.; 3], [0.2, 0.4, 0.3], 0.5)),
                (1., cloud([0.; 3], [5.; 3], [-1., 0., -1., 1., 1., 1.])),
            ],
            EnvironmentLight::new_uniform(radiance),
        );
        for is_mis in [false, true] {
            assert_near(&estimate(&scene, 50_000, is_mis), &radiance, 0.02);
        }
    }

    /// the two estimators agree with each other under the non-uniform light
    #[test]
    fn test_mis() {
        let pix2rgb = (0..16).map(|i| [1., i as f32, (16 - i) as f32]).collect();
        let light = EnvironmentLight::new((4, 4), pix2rgb, mat4_col_major::from_identity());
        let medium = cloud([0.1; 3], [3., 5., 4.], [-1., 0., -1., 1., 1., 1.]);
        let scene = concentric_spheres(vec![(1.5, medium)], light);
        let rad = estimate(&scene, 100_000, false);
        assert_near(&estimate(&scene, 100_000, true), &rad, 0.02);
    }
}
